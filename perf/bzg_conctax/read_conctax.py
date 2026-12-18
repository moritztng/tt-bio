#!/usr/bin/env python3
"""Summarise bzg-conctax concurrent 8-chip rounds, per-chip paired deltas, and host diagnostics."""
from __future__ import annotations

import json
import pathlib
import re
import statistics
import sys


def read_tdp(jpath: pathlib.Path) -> str:
    tf = jpath.with_suffix(".tdp")
    if not tf.exists():
        return "?"
    vals = re.findall(r"tdp_limit (\d+) W", tf.read_text())
    return "/".join(vals) if vals else "?"


def main() -> int:
    out_dir = pathlib.Path(sys.argv[1])
    rows = []
    ref_digests = None
    digest_mismatch = False

    for f in sorted(out_dir.glob("*_r*_c*.json")):
        m = re.fullmatch(r"(.+)_r(\d+)_c(\d+)", f.stem)
        if not m:
            continue
        arm, rnd, chip = m.group(1), int(m.group(2)), int(m.group(3))
        d = json.loads(f.read_text())
        s = d.get("summary")
        if not s:
            print(f"MISSING SUMMARY: {f.name}")
            continue
        digs = s.get("steady_digest_sample", [])
        if ref_digests is None and digs:
            ref_digests = digs
        dig_ok = (digs == ref_digests) and s.get("all_digests_identical", False)
        if not dig_ok:
            digest_mismatch = True
        rows.append(dict(
            arm=arm, rnd=rnd, chip=chip,
            spf=s["block_median_s_per_fold"],
            ov_spf=s.get("overlapped_median_s_per_fold", s["block_median_s_per_fold"]),
            mean_spf=s["mean_s_per_fold"],
            clk=s["aiclk_median_of_blocks"],
            art=s["n_clock_artifacts"],
            n=s["n_blocks"],
            cv=s["cv_pct"],
            main_cpu=s["main_cpu_s_per_fold"],
            proc_cpu=s["proc_cpu_s_per_fold"],
            prep_b0=s.get("prep_wait_b0_s"),
            prep_ov=s.get("prep_wait_ov_mean_s"),
            nvcsw=s.get("main_nvcsw_per_block"),
            mhz=s.get("cpu_mhz_median"),
            lmin=s["loadavg_min"],
            lmax=s["loadavg_max"],
            tdp=read_tdp(f),
            dig_ok=dig_ok,
            dig0=digs[0] if digs else "-",
        ))

    if not rows:
        print("No completed legs found.")
        return 1

    print(f"Total legs: {len(rows)} | Reference dig0: {ref_digests[0] if ref_digests else '?'} | Digest mismatch: {digest_mismatch}\n")

    # Per (arm, round) table
    by_ar: dict[tuple[str, int], list[dict]] = {}
    for r in rows:
        by_ar.setdefault((r["arm"], r["rnd"]), []).append(r)

    print("arm           rnd  n   med_spf  ov_spf  mean_spf  AICLK  main_cpu  proc_cpu  prep_b0  prep_ov  nvcsw    MHz   load_max  art  dig_ok")
    for (arm, rnd), grp in sorted(by_ar.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        n = len(grp)
        print(
            f"{arm:12s}  r{rnd:<2d} {n:2d}  "
            f"{statistics.median(x['spf'] for x in grp):7.4f} "
            f"{statistics.median(x['ov_spf'] for x in grp):7.4f} "
            f"{statistics.median(x['mean_spf'] for x in grp):9.4f}  "
            f"{statistics.median(x['clk'] for x in grp):5.0f}  "
            f"{statistics.median(x['main_cpu'] for x in grp):8.3f}  "
            f"{statistics.median(x['proc_cpu'] for x in grp):8.3f}  "
            f"{statistics.median(x['prep_b0'] for x in grp if x['prep_b0'] is not None):7.3f}  "
            f"{statistics.median(x['prep_ov'] for x in grp if x['prep_ov'] is not None):7.3f}  "
            f"{statistics.median(x['nvcsw'] for x in grp if x['nvcsw'] is not None):6.0f}  "
            f"{statistics.median(x['mhz'] for x in grp if x['mhz'] is not None):5.0f}  "
            f"{statistics.median(x['lmax'] for x in grp):8.1f}  "
            f"{sum(x['art'] for x in grp):3d}  "
            f"{all(x['dig_ok'] for x in grp)}"
        )

    # Pooled per arm
    print("\n=== POOLED BY ARM (all rounds, all chips) ===")
    by_arm: dict[str, list[dict]] = {}
    for r in rows:
        by_arm.setdefault(r["arm"], []).append(r)

    print("arm           n   med_spf   mean_spf  ov_med   range                 AICLK  main_cpu  proc_cpu  nvcsw   MHz   load_max  dig_ok")
    for arm, grp in sorted(by_arm.items(), key=lambda kv: statistics.median(x["spf"] for x in kv[1])):
        spfs = [x["spf"] for x in grp]
        print(
            f"{arm:12s} {len(grp):2d}  "
            f"{statistics.median(spfs):7.4f}  "
            f"{statistics.mean(spfs):9.4f}  "
            f"{statistics.median(x['ov_spf'] for x in grp):7.4f}  "
            f"{min(spfs):.4f}..{max(spfs):.4f}  "
            f"{statistics.median(x['clk'] for x in grp):5.0f}  "
            f"{statistics.median(x['main_cpu'] for x in grp):8.3f}  "
            f"{statistics.median(x['proc_cpu'] for x in grp):8.3f}  "
            f"{statistics.median(x['nvcsw'] for x in grp if x['nvcsw'] is not None):6.0f}  "
            f"{statistics.median(x['mhz'] for x in grp if x['mhz'] is not None):5.0f}  "
            f"{statistics.median(x['lmax'] for x in grp):8.1f}  "
            f"{all(x['dig_ok'] for x in grp)}"
        )

    # Paired deltas vs corepair and vs none (same chip, same round)
    idx = {(r["arm"], r["rnd"], r["chip"]): r for r in rows}
    for base_arm in ("corepair", "none"):
        if base_arm not in by_arm:
            continue
        print(f"\n=== PAIRED DELTAS (arm - {base_arm}, same chip & round) ===")
        for arm in sorted(by_arm):
            if arm == base_arm:
                continue
            ds, ov_ds = [], []
            for r in by_arm[arm]:
                b = idx.get((base_arm, r["rnd"], r["chip"]))
                if b:
                    ds.append(r["spf"] - b["spf"])
                    ov_ds.append(r["ov_spf"] - b["ov_spf"])
            if ds:
                n_neg = sum(1 for x in ds if x < 0)
                print(
                    f"  {arm:12s} - {base_arm:8s}: med={statistics.median(ds):+.4f} "
                    f"mean={statistics.mean(ds):+.4f} (ov_med={statistics.median(ov_ds):+.4f}) "
                    f"{n_neg}/{len(ds)} neg  range={min(ds):+.4f}..{max(ds):+.4f}"
                )

    return 5 if digest_mismatch else 0


if __name__ == "__main__":
    sys.exit(main())
