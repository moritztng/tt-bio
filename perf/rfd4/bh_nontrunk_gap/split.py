"""Exact phase-split attribution for RFD4 `design_s - trunk` gap on Blackhole.

Measures one warm design batch with `heads_on_card=True` and attributes every ms inside
`DesignEngine.design()` into disjoint buckets:
  - `prepare_s`: FlowNetwork.prepare (glue + bins + scales + initial_states)
  - `pair_build_s`: PairOnCard.__call__ (synced when --sync-stages is passed)
  - `cond_s`: FlowNetwork._conditioning
  - `trunk_launch_s`: Trunk.launch (excluding pair_build and Trunk.__call__)
  - `trunk_s`: Trunk.__call__ + Trunk.collect (synced when --sync-stages is passed)
  - `heads_s`: DeviceHeads.call_host (synced when --sync-stages is passed)
  - `decode_s`: DesignEngine.decode
  - `gap_s`: host gap between end of collect and start of next Trunk.__call__

Run twice or compare `--sync-stages` vs bare (`design_s` bare is the honest whole-design number;
`--sync-stages` adds syncs only to attribute each bucket cleanly).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tt_bio.main import ensure_p300_mesh_descriptor
from tt_bio.tenstorrent import set_fast_mode

ensure_p300_mesh_descriptor()

import clocksample  # noqa: E402


def _make_recorder(sync_device, do_sync: bool):
    events: list[tuple[str, float, float]] = []
    # Track nested calls via a stack so outer wrappers report exclusive time if needed.
    stack: list[list[float]] = []

    def sync():
        if do_sync and sync_device is not None:
            import ttnn
            ttnn.synchronize_device(sync_device)

    def wrap(owner, attr: str, label: str, *, sync_before: bool = False, sync_after: bool = False):
        orig = getattr(owner, attr)

        def fn(*args, **kwargs):
            if sync_before:
                sync()
            t0 = time.perf_counter()
            frame = [t0, 0.0]
            stack.append(frame)
            try:
                return orig(*args, **kwargs)
            finally:
                if sync_after:
                    sync()
                t1 = time.perf_counter()
                stack.pop()
                total = t1 - t0
                excl = total - frame[1]
                if stack:
                    stack[-1][1] += total
                events.append((label, t0, t1, total, excl))

        setattr(owner, attr, fn)

    return events, wrap


def summarize(events, designs: int, wall_s: float, *, lane_width: int, batch: int) -> dict:
    incl: dict[str, float] = {}
    excl: dict[str, float] = {}
    counts: dict[str, int] = {}
    for lab, _t0, _t1, tot, ex in events:
        incl[lab] = incl.get(lab, 0.0) + tot
        excl[lab] = excl.get(lab, 0.0) + ex
        counts[lab] = counts.get(lab, 0) + 1

    # Card idle gaps: end of collect -> start of next launch (sorted by start time).
    ordered = sorted(events, key=lambda e: e[1])
    gaps = []
    last_collect_end = None
    for lab, t0, t1, _tot, _ex in ordered:
        if lab == "collect":
            last_collect_end = t1
        elif lab == "trunk_call" and last_collect_end is not None:
            if t0 > last_collect_end:
                gaps.append(t0 - last_collect_end)
            last_collect_end = None

    return {
        "batch": batch,
        "lane_width": lane_width,
        "designs": designs,
        "wall_s": round(wall_s, 4),
        "s_per_design": round(wall_s / designs, 5),
        "counts": counts,
        "incl_s_per_design": {k: round(v / designs, 5) for k, v in sorted(incl.items())},
        "excl_s_per_design": {k: round(v / designs, 5) for k, v in sorted(excl.items())},
        "incl_ms_per_call": {k: round(1e3 * v / counts[k], 3) for k, v in sorted(incl.items())},
        "gap_s_per_design": round(sum(gaps) / designs, 5),
        "gap_count": len(gaps),
        "gap_ms_median": round(1e3 * sorted(gaps)[len(gaps) // 2], 3) if gaps else None,
        "unaccounted_s_per_design": round((wall_s - sum(excl.values())) / designs, 5),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, required=True)
    ap.add_argument("--lane-width", type=int, required=True)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--fast", action="store_true", default=True)
    ap.add_argument("--sync-stages", action="store_true")
    ap.add_argument("--heads-on-card", action="store_true", default=True)
    a = ap.parse_args()

    set_fast_mode(a.fast)
    from tt_bio import rfd4
    from tt_bio.rfd4 import engine as E, heads as H, network as N, pair as P, trunk as T

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    engine = E.DesignEngine(a.weights, recipe="thinking_medium")
    engine.heads_on_card = a.heads_on_card
    engine.max_parallel_samples = a.lane_width

    ex = rfd4.prepare_examples(a.spec, out / "inputs")[0]
    features, _ = rfd4.featurize(ex.cif, seed=a.seed)
    nsteps = engine.spec.nsteps

    # Warmup (compile + program cache)
    engine.design(features, num_designs=a.batch, nsteps=nsteps, seed=a.seed, rng="per_design")

    events, wrap = _make_recorder(engine._device, a.sync_stages)
    wrap(N.FlowNetwork, "prepare", "prepare")
    wrap(N.FlowNetwork, "_conditioning", "cond")
    wrap(P.PairOnCard, "__call__", "pair_build", sync_before=a.sync_stages, sync_after=a.sync_stages)
    wrap(T.Trunk, "launch", "launch")
    wrap(T.Trunk, "__call__", "trunk_call", sync_before=a.sync_stages, sync_after=a.sync_stages)
    wrap(T.Trunk, "collect", "collect", sync_after=a.sync_stages)
    wrap(H.DeviceHeads, "call_host", "heads", sync_before=a.sync_stages, sync_after=a.sync_stages)
    wrap(E.DesignEngine, "decode", "decode", sync_before=a.sync_stages, sync_after=a.sync_stages)

    # First measured run: bare (if --sync-stages is False) or synced (if True).
    events.clear()
    with clocksample.during(period=1.0) as clk:
        t0 = time.perf_counter()
        o = engine.design(features, num_designs=a.batch, nsteps=nsteps, seed=a.seed + 10, rng="per_design")
        wall_s = time.perf_counter() - t0
    cs = clk.summary().get(0) or {}
    rec = summarize(events, a.batch, wall_s, lane_width=a.lane_width, batch=a.batch)
    rec.update(
        sync_stages=a.sync_stages,
        width_achieved=engine.chunk_width,
        aiclk_mhz=cs.get("median"),
        aiclk_min_mhz=cs.get("min"),
        aiclk_samples=cs.get("n", 0),
        load1=round(os.getloadavg()[0], 2),
        digest=o.digest(),
        t=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    )
    print(json.dumps(rec, indent=2), flush=True)
    (out / "summary.json").write_text(json.dumps(rec, indent=2) + "\n")


if __name__ == "__main__":
    main()
