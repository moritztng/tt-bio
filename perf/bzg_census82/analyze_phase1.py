#!/usr/bin/env python3
"""Summarize Phase 1 160 W census outputs for bzg-census82."""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path


def load(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def main() -> int:
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("perf/bzg_census82/out")
    print(f"=== bzg-census82 Phase 1 summary ({out_dir}) ===\n")

    # 1. Steady cell1
    print("## 1. Steady cell1 (160 W, chip 29)")
    for name in ("cell_w16_c29", "cell_w8_c29"):
        d = load(out_dir / f"{name}.json")
        if not d or "summary" not in d:
            print(f"  {name}: MISSING/INCOMPLETE")
            continue
        s = d["summary"]
        print(
            f"  {name}: med={s['block_median_s_per_fold']:.4f} mean={s['block_mean_s_per_fold']:.4f} "
            f"cv={s['cv_pct']:.2f}% aiclk={s['aiclk_median_of_blocks']} "
            f"(min={s['aiclk_min_block_median']}) art={s['n_clock_artifacts']} "
            f"main_cpu={s['main_cpu_s_per_fold']} proc_cpu={s['proc_cpu_s_per_fold']} "
            f"dig_ok={s['all_digests_identical']} n_blk={s['n_blocks']}"
        )

    # 2. opburn82 fold stage breakdown + top burned ops
    print("\n## 2. opburn82 fold stage breakdown (160 W)")
    burn_files = {}
    for name in ("burn_b8_c0", "burn_b8_c6", "burn_b16_c1", "burn_b16_c2"):
        d = load(out_dir / f"{name}.json")
        burn_files[name] = d
        if not d or "fold" not in d:
            print(f"  {name}: MISSING/INCOMPLETE")
            continue
        f = d["fold"]
        fa = f["all"]
        print(
            f"  {name} (B={d['B']} c{d['chip']}): fold={f['s_per_fold']:.4f} s/f "
            f"aiclk={fa.get('aiclk_med')} W={fa.get('W_mean')} (>160W={fa.get('frac_above_160w')}) "
            f"J/f={fa.get('J')} idle={d.get('idle', {}).get('W_mean')}W"
        )
        for sk, sv in sorted(f["stages"].items(), key=lambda kv: -kv[1].get("s_per_fold", 0)):
            if "s_per_fold" not in sv:
                continue
            print(
                f"    {sk:32s}: {sv['s_per_fold']:.4f} s/f  "
                f"aiclk={sv.get('aiclk_med')}  W={sv.get('W_mean')}  "
                f">160W={sv.get('frac_above_160w')}  J/f={sv.get('J')}"
            )

    print("\n## 3. Top untraced burned ops (160 W, median across available chips)")
    for grp, names in (("B=8 (c0,c6)", ("burn_b8_c0", "burn_b8_c6")), ("B=16 (c1,c2)", ("burn_b16_c1", "burn_b16_c2"))):
        by_op: dict[str, list[dict]] = {}
        for nm in names:
            d = burn_files.get(nm)
            if not d or "burn" not in d:
                continue
            for row in d["burn"]:
                if "ms_per_fold_burn" in row:
                    by_op.setdefault(row["op"], []).append(row)
        rows = []
        for op, rs in by_op.items():
            rows.append(dict(
                op=op,
                n=rs[0]["n_per_fold"],
                ms_call=statistics.median(r["ms_per_call"] for r in rs),
                ms_fold=statistics.median(r["ms_per_fold_burn"] for r in rs),
                aiclk=statistics.median(r["aiclk_med"] for r in rs),
                W=statistics.median(r["W_mean"] for r in rs),
                f160=statistics.median(r.get("frac_above_160w", 0.0) for r in rs),
                tax=statistics.median(r["throttle_ms_per_fold_burn"] for r in rs),
                J=statistics.median(r["mJ_per_call"] * r["n_per_fold"] / 1e3 for r in rs),
            ))
        rows.sort(key=lambda r: -r["ms_fold"])
        tot_ms = sum(r["ms_fold"] for r in rows)
        tot_tax = sum(r["tax"] for r in rows)
        print(f"  {grp}: {len(rows)} ops, sum_burn={tot_ms:.1f} ms/f, sum_throttle_tax={tot_tax:.1f} ms/f")
        for i, r in enumerate(rows[:20], 1):
            print(
                f"    {i:2d}. {r['op']:48s} n={r['n']:5.1f} "
                f"burn={r['ms_fold']:6.1f}ms ({r['ms_call']:.4f}/c) "
                f"clk={r['aiclk']:4.0f} W={r['W']:5.1f} >160={r['f160']:.2f} "
                f"tax={r['tax']:5.1f}ms J={r['J']:5.1f}"
            )

    # 4. lanes_bubble + step_bubble
    print("\n## 4. Diffusion lanes_bubble & step_bubble (160 W)")
    for name in ("lanes_b16_c7", "lanes_b16_c13"):
        d = load(out_dir / f"{name}.json")
        if not d or "fold" not in d:
            print(f"  {name}: MISSING/INCOMPLETE")
            continue
        f = d["fold"]
        rep = d.get("replays", {})
        alt = rep.get("alt_lanes", {})
        sng = rep.get("single_lane", {})
        print(
            f"  {name}: fold={f['s_per_fold']:.4f} diff={f['sample_lanes_s_per_fold']:.4f} "
            f"prime={f['prime_s_per_fold']:.4f} cap={f['capture_s_per_fold']:.4f} "
            f"steady={f['steady_s_per_fold']:.4f} drain={f['drain_and_other_s']/16:.4f} "
            f"clk={f.get('clk_aiclk_med')} W={f.get('clk_W_mean')}"
        )
        print(
            f"    step: pair={f.get('pair_step_ms_med')}ms lane={f.get('lane_step_ms_med')}ms "
            f"h2d={f.get('launch_h2d_ms_med')}ms exec={f.get('launch_exec_ms_med')}ms "
            f"sync={f.get('collect_sync_ms_med')}ms totorch={f.get('collect_totorch_ms_med')}ms "
            f"host={f.get('host_after_collect_ms_med')}ms"
        )
        print(
            f"    replay: alt={alt.get('ms_per_step')}ms (@{alt.get('clk_aiclk_med')}MHz {alt.get('clk_W_mean')}W) "
            f"sng={sng.get('ms_per_step')}ms (@{sng.get('clk_aiclk_med')}MHz) "
            f"res_bub_alt={d.get('residual_bubble_vs_alt_ms')}ms ({d.get('residual_bubble_vs_alt_s_per_fold')}s/f)"
        )
        print(f"    xfer: {d.get('xfer')}")

    d = load(out_dir / "step_b8_c7.json")
    if d:
        print(f"  step_b8_c7: {json.dumps({k: v for k, v in d.items() if k in ('warm_s', 'step_wall_ms', 'in_call_ms', 'between_ms', 'pure_replay_ms', 'bubble_ms_per_step', 'bubble_s_per_fold', 'aiclk_med', 'd2h_ms')})}")

    # 5. Inside-trace DiT burn (chip 15)
    print("\n## 5. Inside-trace B=8 DiT burned ops (160 W, chip 15)")
    d = load(out_dir / "dit_burn_c15.json")
    if d and "burn" in d:
        plain = d.get("plain", {})
        print(f"  plain: {plain}")
        rows = []
        for r in d["burn"]:
            if "ms_per_call" not in r:
                continue
            n_step = r.get("n_per_step", r.get("n", 0))
            ms_step = r["ms_per_call"] * n_step
            clk = r.get("aiclk_med", 1350)
            tax_step = ms_step * (1.0 - clk / 1350.0)
            rows.append(dict(
                op=r.get("op", r.get("site", "?")),
                n=n_step,
                ms_call=r["ms_per_call"],
                ms_step=ms_step,
                s_fold=ms_step * 200 / 8 / 1e3,
                clk=clk,
                W=r.get("W_mean", 0.0),
                tax_step=tax_step,
                tax_fold=tax_step * 200 / 8 / 1e3,
            ))
        rows.sort(key=lambda r: -r["ms_step"])
        print(
            f"  burned={len(rows)} ops, sum_step={sum(r['ms_step'] for r in rows):.2f} ms/step "
            f"({sum(r['s_fold'] for r in rows):.4f} s/f), "
            f"sum_tax={sum(r['tax_step'] for r in rows):.2f} ms/step ({sum(r['tax_fold'] for r in rows):.4f} s/f)"
        )
        for i, r in enumerate(rows[:25], 1):
            print(
                f"    {i:2d}. {r['op']:50s} n={r['n']:4.0f} "
                f"{r['ms_step']:5.2f}ms/st ({r['s_fold']:.4f}s/f) "
                f"clk={r['clk']:4.0f} W={r['W']:5.1f} tax={r['tax_step']:4.2f}ms"
            )
    else:
        print("  dit_burn_c15: MISSING/INCOMPLETE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
