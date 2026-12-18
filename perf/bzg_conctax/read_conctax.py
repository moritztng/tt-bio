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


def _med(vals: list) -> float | None:
    xs = [v for v in vals if v is not None]
    return statistics.median(xs) if xs else None


def _fmt(val: float | None, fmt: str, width: int) -> str:
    return format(val, fmt) if val is not None else "-".rjust(width)


def _fmt_cpulist(cpus: list[int] | None) -> str:
    if not cpus:
        return "-"
    xs = sorted(set(cpus))
    ranges = []
    lo = hi = xs[0]
    for c in xs[1:]:
        if c == hi + 1:
            hi = c
        else:
            ranges.append(f"{lo}-{hi}" if hi > lo else str(lo))
            lo = hi = c
    ranges.append(f"{lo}-{hi}" if hi > lo else str(lo))
    return ",".join(ranges)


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
        blks = d.get("blocks") or []
        ov_blks = [b["s_per_fold"] for b in blks[1:]]
        ov_spf = s.get("overlapped_median_s_per_fold")
        if ov_spf is None:
            ov_spf = statistics.median(ov_blks) if ov_blks else s["block_median_s_per_fold"]
        rows.append(dict(
            arm=arm, rnd=rnd, chip=chip,
            spf=s["block_median_s_per_fold"],
            ov_spf=ov_spf,
            mean_spf=s["mean_s_per_fold"],
            clk=s["aiclk_median_of_blocks"],
            art=s["n_clock_artifacts"],
            n=s["n_blocks"],
            cv=s["cv_pct"],
            main_cpu=s["main_cpu_s_per_fold"],
            proc_cpu=s["proc_cpu_s_per_fold"],
            host_cpu=s.get("host_cpu_s_per_fold"),
            lmin=s["loadavg_min"],
            lmax=s["loadavg_max"],
            tdp=read_tdp(f),
            aff=d.get("affinity"),
            dig_ok=dig_ok,
            dig0=digs[0] if digs else "-",
        ))

    if not rows:
        print("No completed legs found.")
        return 1

    tdps = sorted({r["tdp"] for r in rows})
    print(
        f"Total legs: {len(rows)} | Reference dig0: {ref_digests[0] if ref_digests else '?'} | "
        f"Digest mismatch: {digest_mismatch} | TDPs: {tdps}\n"
    )

    by_ar: dict[tuple[str, int], list[dict]] = {}
    for r in rows:
        by_ar.setdefault((r["arm"], r["rnd"]), []).append(r)

    print("arm           rnd  n   med_spf  ov_spf  mean_spf  AICLK  main_cpu  proc_cpu  host_cpu  load_max  art  dig_ok")
    for (arm, rnd), grp in sorted(by_ar.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        print(
            f"{arm:12s}  r{rnd:<2d} {len(grp):2d}  "
            f"{statistics.median(x['spf'] for x in grp):7.4f} "
            f"{statistics.median(x['ov_spf'] for x in grp):7.4f} "
            f"{statistics.median(x['mean_spf'] for x in grp):9.4f}  "
            f"{statistics.median(x['clk'] for x in grp):5.0f}  "
            f"{statistics.median(x['main_cpu'] for x in grp):8.3f}  "
            f"{statistics.median(x['proc_cpu'] for x in grp):8.3f}  "
            f"{_fmt(_med([x['host_cpu'] for x in grp]), '8.3f', 8)}  "
            f"{statistics.median(x['lmax'] for x in grp):8.1f}  "
            f"{sum(x['art'] for x in grp):3d}  "
            f"{all(x['dig_ok'] for x in grp)}"
        )

    print("\n=== POOLED BY ARM (all rounds, all chips) ===")
    by_arm: dict[str, list[dict]] = {}
    for r in rows:
        by_arm.setdefault(r["arm"], []).append(r)

    print("arm           n   med_spf   mean_spf  ov_med   range                 AICLK  main_cpu  proc_cpu  host_cpu  load_max  dig_ok")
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
            f"{_fmt(_med([x['host_cpu'] for x in grp]), '8.3f', 8)}  "
            f"{statistics.median(x['lmax'] for x in grp):8.1f}  "
            f"{all(x['dig_ok'] for x in grp)}"
        )

    idx = {(r["arm"], r["rnd"], r["chip"]): r for r in rows}
    for base_arm in ("none", "corepair"):
        if base_arm not in by_arm:
            continue
        print(f"\n=== PAIRED DELTAS (arm - {base_arm}, same chip & round) ===")
        for arm in sorted(by_arm):
            if arm == base_arm:
                continue
            ds, ov_ds, mean_ds = [], [], []
            for r in by_arm[arm]:
                b = idx.get((base_arm, r["rnd"], r["chip"]))
                if b:
                    ds.append(r["spf"] - b["spf"])
                    ov_ds.append(r["ov_spf"] - b["ov_spf"])
                    mean_ds.append(r["mean_spf"] - b["mean_spf"])
            if ds:
                n_neg = sum(1 for x in ds if x < 0)
                print(
                    f"  {arm:12s} - {base_arm:8s}: med={statistics.median(ds):+.4f} "
                    f"mean={statistics.mean(ds):+.4f} (ov_med={statistics.median(ov_ds):+.4f}, "
                    f"steady_mean={statistics.median(mean_ds):+.4f}) "
                    f"{n_neg}/{len(ds)} neg  range={min(ds):+.4f}..{max(ds):+.4f}"
                )

    print("\n=== OBSERVED AFFINITIES (round 1) ===")
    for arm in sorted(by_arm):
        r1 = sorted((x for x in by_arm[arm] if x["rnd"] == 1), key=lambda x: x["chip"])
        sample = ", ".join(f"c{x['chip']}:{_fmt_cpulist(x['aff'])}" for x in r1)
        print(f"  {arm:12s}: {sample}")

    return 5 if digest_mismatch else 0


if __name__ == "__main__":
    sys.exit(main())
