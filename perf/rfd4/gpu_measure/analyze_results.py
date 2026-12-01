#!/usr/bin/env python3
"""Analyze H100 and B200 BioIR sweep results and compute updated RFN G1/G2/G3 ratios.

Reads:
  - state/rfn/gpu-measure/h100/cells.jsonl (if present)
  - state/rfn/gpu-measure/b200/cells.jsonl (if present)
  - state/rfn/nim_table.json (NVIDIA NIM 1.1.0 published table)
  - state/rfn/denominator/g2_main_1130.json (current Blackhole main G2 cells)

Writes:
  - state/rfn/denominator/measured_bioir.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

STATE_RFN = Path("/home/moritz/.coworker/state/rfn")
G2_FACTOR = 14.054  # (32/160000) / (8/562154), Galaxy BH $160k vs DGX B200 $562,154
# Realistic Modal H100 bill parameters (state/pvo/visual5/NOTES.md):
MODAL_H100_GPU_PER_S = 0.001097  # $3.9492 / 3600
MODAL_CONTAINER_PER_S = 0.00011412  # 1 core + 8 GiB + RFD4 container basis from visual5
MODAL_COMPILE_S = 19.2  # bucket compile amortized once per 1,000 designs
JF_PROD_BILLED_S = 29.581  # prod median of 3 (11-29)
JF_RATE_PER_H = 0.26


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def nim_lookup(nim_table: dict[str, Any], card: str, tokens: int) -> dict[int, float]:
    rows = nim_table["cards"].get(card, [])
    return {r["batch"]: r["bioir_s"] for r in rows if r["tokens"] == tokens}


def summarize_gpu(
    records: list[dict[str, Any]],
    nim_table: dict[str, Any],
    nim_card_key: str,
) -> dict[str, Any]:
    bioir_ok = [r for r in records if r.get("mode") == "bioir" and r.get("status") == "OK"]
    mps_ok = [r for r in records if r.get("mode") == "bioir_mps" and r.get("status") == "OK"]
    cmp_ok = [r for r in records if r.get("mode") == "oss_torch_compile" and r.get("status") == "OK"]
    ooms = [r for r in records if r.get("status") == "OOM"]

    by_size: dict[str, Any] = {}
    sizes = sorted({r["size"] for r in bioir_ok})
    for sz in sizes:
        sz_rows = [r for r in bioir_ok if r["size"] == sz]
        sz_180 = [r for r in sz_rows if r.get("schedule") == "180"]
        sz_185 = [r for r in sz_rows if r.get("schedule") == "185"]
        sz_mps = [r for r in mps_ok if r["size"] == sz]
        sz_cmp = [r for r in cmp_ok if r["size"] == sz]

        # Best single-process 180-pass cell (across all cuda_graph_max_tokens)
        best_single_180 = max(sz_180, key=lambda r: r["fwd_dps"]) if sz_180 else None
        # Best MPS 180-pass cell
        sz_mps_180 = [r for r in sz_mps if r.get("schedule") == "180"]
        best_mps_180 = max(sz_mps_180, key=lambda r: r["agg_dps"]) if sz_mps_180 else None

        # True packed peak (best of single-process and MPS, 180 passes)
        peak_180_dps = best_single_180["fwd_dps"] if best_single_180 else 0.0
        peak_180_src = (
            f"single b{best_single_180['batch']} (graph_max={best_single_180.get('cuda_graph_max_tokens')})"
            if best_single_180
            else None
        )
        if best_mps_180 and best_mps_180["agg_dps"] > peak_180_dps:
            peak_180_dps = best_mps_180["agg_dps"]
            peak_180_src = f"mps w{best_mps_180['workers']}x b{best_mps_180['batch']}"

        # Compare 185-pass b1/b2/b4 against NVIDIA NIM 1.1.0 published table
        nim_b = nim_lookup(nim_table, nim_card_key, sz)
        nim_cmp = {}
        for b in (1, 2, 4):
            m185 = [r for r in sz_185 if r["batch"] == b and r.get("cuda_graph_max_tokens", 511) == 511]
            m180 = [r for r in sz_180 if r["batch"] == b and r.get("cuda_graph_max_tokens", 511) == 511]
            if m185 and b in nim_b:
                r185 = m185[0]
                entry = {
                    "nim_published_s": nim_b[b],
                    "measured_185_fwd_s": r185["fwd_med_s"],
                    "measured_over_nim": round(r185["fwd_med_s"] / nim_b[b], 4),
                    "measured_185_dps": r185["fwd_dps"],
                }
                if m180:
                    entry["measured_180_fwd_s"] = m180[0]["fwd_med_s"]
                    entry["measured_185_over_180"] = round(r185["fwd_med_s"] / m180[0]["fwd_med_s"], 4)
                nim_cmp[f"b{b}"] = entry

        # Collect e2e/fwd ratios
        e2e_ratios = [
            {"batch": r["batch"], "e2e_over_fwd": r["e2e_over_fwd"], "e2e_s_per_design": r["e2e_s_per_design"]}
            for r in sz_180
            if r.get("e2e_over_fwd") is not None
        ]

        by_size[str(sz)] = {
            "best_single_180": best_single_180,
            "best_mps_180": best_mps_180,
            "peak_180_dps": round(peak_180_dps, 5) if peak_180_dps else None,
            "peak_180_s_per_design": round(1.0 / peak_180_dps, 5) if peak_180_dps else None,
            "peak_180_source": peak_180_src,
            "nim_b1_b2_b4_comparison": nim_cmp,
            "e2e_factors": e2e_ratios,
            "compile_controls": sz_cmp,
            "oom_batches": sorted({r["batch"] for r in ooms if r.get("size") == sz}),
            "all_bioir_cells": sz_rows,
            "all_mps_cells": sz_mps,
        }

    versions = bioir_ok[0].get("versions") if bioir_ok else None
    return {
        "versions": versions,
        "n_bioir_ok": len(bioir_ok),
        "n_mps_ok": len(mps_ok),
        "n_compile_ok": len(cmp_ok),
        "sizes": by_size,
    }


def compute_g2(b200_summary: dict[str, Any], g2_main: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for tok in ("128", "256", "512"):
        tt = g2_main["cells"][tok]
        tt_dps = tt["tt_dps"]
        b200_sz = b200_summary["sizes"].get(tok)
        if not b200_sz or not b200_sz.get("peak_180_dps"):
            continue
        peak_dps = b200_sz["peak_180_dps"]
        ratio = tt_dps / peak_dps * G2_FACTOR
        out[tok] = {
            "tt_sha": g2_main["sha"][:10],
            "tt_dps": tt_dps,
            "b200_peak_180_dps": peak_dps,
            "b200_peak_source": b200_sz["peak_180_source"],
            "ratio_vs_b200_peak_180": round(ratio, 3),
            "tt_speedup_needed_for_3x": round(3.0 / ratio, 3),
            "old_ratio_published_b4_passnorm": round(tt["ratio_published_b4_passnorm"], 3),
            "old_ratio_packed_hi_passnorm": round(tt["ratio_packed_hi_passnorm"], 3),
        }
    return out


def compute_g3(h100_summary: dict[str, Any]) -> dict[str, Any]:
    sz = h100_summary["sizes"].get("352")
    if not sz:
        return {}
    jf_usd = JF_PROD_BILLED_S * JF_RATE_PER_H / 3600.0 * 1000.0
    rate_per_s = MODAL_H100_GPU_PER_S + MODAL_CONTAINER_PER_S

    def _modal_bill(e2e_s_per_design: float) -> dict[str, Any]:
        usd = (1000.0 * e2e_s_per_design + MODAL_COMPILE_S) * rate_per_s
        ratio = usd / jf_usd
        s_needed_3x = (usd / 3.0) / JF_RATE_PER_H * 3.6
        return {
            "e2e_s_per_design": round(e2e_s_per_design, 5),
            "modal_usd_per_1000": round(usd, 4),
            "jf_usd_per_1000": round(jf_usd, 4),
            "g3_ratio": round(ratio, 3),
            "jf_billed_s_needed_for_3x": round(s_needed_3x, 2),
        }

    out: dict[str, Any] = {"jf_prod_billed_s": JF_PROD_BILLED_S, "jf_usd_per_1000": round(jf_usd, 4)}
    b4_180 = [r for r in sz["all_bioir_cells"] if r["batch"] == 4 and r["schedule"] == "180"]
    if b4_180:
        r = b4_180[0]
        out["h100_b4_180_fwd_105x"] = {
            "fwd_s_per_design": r["fwd_s_per_design"],
            **_modal_bill(r["fwd_s_per_design"] * 1.05),
        }
        if r.get("e2e_s_per_design"):
            out["h100_b4_180_upstream_e2e"] = {
                "fwd_s_per_design": r["fwd_s_per_design"],
                "e2e_over_fwd": r.get("e2e_over_fwd"),
                **_modal_bill(r["e2e_s_per_design"]),
            }
    best = sz.get("best_single_180")
    if best:
        out["h100_best_single_180_fwd_105x"] = {
            "batch": best["batch"],
            "fwd_s_per_design": best["fwd_s_per_design"],
            **_modal_bill(best["fwd_s_per_design"] * 1.05),
        }
        if best.get("e2e_s_per_design"):
            out["h100_best_single_180_upstream_e2e"] = {
                "batch": best["batch"],
                "fwd_s_per_design": best["fwd_s_per_design"],
                "e2e_over_fwd": best.get("e2e_over_fwd"),
                **_modal_bill(best["e2e_s_per_design"]),
            }
    if sz.get("peak_180_s_per_design"):
        out["h100_peak_packed_180_fwd_105x"] = {
            "source": sz["peak_180_source"],
            "fwd_s_per_design": sz["peak_180_s_per_design"],
            **_modal_bill(sz["peak_180_s_per_design"] * 1.05),
        }
        e2e_mult = 1.05
        if b4_180 and b4_180[0].get("e2e_over_fwd"):
            e2e_mult = b4_180[0]["e2e_over_fwd"]
        elif best and best.get("e2e_over_fwd"):
            e2e_mult = best["e2e_over_fwd"]
        peak_e2e = (
            best["e2e_s_per_design"]
            if (best and sz["peak_180_dps"] == best["fwd_dps"] and best.get("e2e_s_per_design"))
            else sz["peak_180_s_per_design"] * e2e_mult
        )
        out["h100_peak_packed_180_upstream_e2e"] = {
            "source": sz["peak_180_source"],
            "fwd_s_per_design": sz["peak_180_s_per_design"],
            **_modal_bill(peak_e2e),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--h100", type=Path, default=STATE_RFN / "gpu-measure/h100/cells.jsonl")
    ap.add_argument("--b200", type=Path, default=STATE_RFN / "gpu-measure/b200/cells.jsonl")
    ap.add_argument("--out", type=Path, default=STATE_RFN / "denominator/measured_bioir.json")
    args = ap.parse_args()

    nim_table = json.loads((STATE_RFN / "nim_table.json").read_text())
    g2_main = json.loads((STATE_RFN / "denominator/g2_main_1130.json").read_text())

    h100_recs = load_jsonl(args.h100)
    b200_recs = load_jsonl(args.b200)

    result: dict[str, Any] = {
        "g2_factor": G2_FACTOR,
        "vast_cost": {
            "budget_cap_usd": 35.0,
            "row_rental_usd": 20.94,
            "instances": [
                {"name": "h100-attempt1-slownet", "id": 63420925, "dph": 1.9214, "min": 29.0, "est_usd": 0.93, "destroyed": True},
                {"name": "h100-attempt2-bioir022", "id": 63424769, "dph": 3.8686, "min": 2.4, "est_usd": 0.16, "destroyed": True},
                {"name": "h100-attempt3-collate", "id": 63425263, "dph": 3.8019, "min": 5.5, "est_usd": 0.35, "destroyed": True},
                {"name": "h100", "id": 63428631, "dph": 2.4736, "min": 51.9, "est_usd": 2.14, "destroyed": True},
                {"name": "b200", "id": 63436463, "dph": 9.6892, "min": 107.5, "est_usd": 17.36, "destroyed": True},
            ],
            "shared_account_credit_start_usd": 71.10,
            "shared_account_credit_end_usd": 26.69,
            "instances_remaining": 0,
        },
    }
    if h100_recs:
        result["h100"] = summarize_gpu(h100_recs, nim_table, "NVIDIA H100 80GB HBM3")
        result["g3_rebased"] = compute_g3(result["h100"])
    if b200_recs:
        result["b200"] = summarize_gpu(b200_recs, nim_table, "NVIDIA B200")
        result["g2_rebased"] = compute_g2(result["b200"], g2_main)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Wrote {args.out}")
    if "g3_rebased" in result:
        print("G3:", json.dumps(result["g3_rebased"], indent=2))
    if "g2_rebased" in result:
        print("G2:", json.dumps(result["g2_rebased"], indent=2))


if __name__ == "__main__":
    main()
