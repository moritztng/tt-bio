#!/usr/bin/env python3
"""Why is the same call wrong inside the fold and right after it unwinds?

Settled so far: not the math (`ztap6`: a fresh process with random `z` of the production shape is
accurate at every `LN1P`, first launch included), not the configuration (`ztap4`: the post-unwind
replay reuses the entry the in-fold call built, so the cache key is identical), not the weights, the
`gz`/`bz` tensors or the `z` buffer (`ztap3`, `ztap5`). What is left is the device state while the fold
is mid-flight. These arms run inside the tap: plain, after an explicit device sync, and on a smaller
core grid (which also turns the weight mcast off), then the same call once the fold has unwound.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


class _Stop(Exception):
    pass


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rows_path = Path(args.out).with_suffix(".rows.jsonl")
    rows_path.write_text("")

    def emit(d):
        with open(rows_path, "a") as fh:
            fh.write(json.dumps(d) + "\n")
        print(json.dumps(d), flush=True)

    repo = Path(args.repo).resolve()
    sys.path.insert(0, str(repo / "perf" / "bzg_census_main64"))
    import diag_nomsa

    run = diag_nomsa._setup(repo, 1, "ztap7")
    import torch
    import ttnn
    import tt_bio.tenstorrent as T
    from tt_bio import pair_trans_pb as PTPB

    PTPB.TRACE_CFG = 1
    held: dict = {}
    orig = T.Transition.pair_trans_pb

    def tap(self, x, pb=None, add_to_input=True, pb_l1=True):
        x_t = ttnn.to_torch(x).float()
        out = orig(self, x, pb=pb, add_to_input=add_to_input, pb_l1=pb_l1)
        if out is None:
            return out
        o = out[0] if isinstance(out, tuple) else out
        emit(dict(arm="in-fold call 0", absmax=float(ttnn.to_torch(o).float().abs().max())))
        held.update(x=x_t, mod=self, resid=bool(add_to_input))

        dev = T.get_device()
        full = tuple(T.COMPUTE_GRID_MAIN)
        w12_d, w3_d = PTPB.weights(self.weights["fc1.weight"].t(), self.weights["fc2.weight"].t(),
                                   self.weights["fc3.weight"].t(), dev,
                                   dtype=ttnn.bfloat16, half_w1=bool(PTPB.W1_HALF))
        held.update(w12=w12_d, w3=w3_d)

        def launch(label, grid, sync):
            if sync:
                ttnn.synchronize_device(dev)
            z2 = ttnn.from_torch(x_t.contiguous().to(torch.bfloat16), dtype=ttnn.bfloat16,
                                 layout=ttnn.TILE_LAYOUT, device=dev,
                                 memory_config=ttnn.DRAM_MEMORY_CONFIG)
            o2 = PTPB.pair_trans_pb(z2, w12_d, w3_d, self.norm_weight, self.norm_bias, grid,
                                    fidelity=ttnn.MathFidelity.HiFi2, resid=True, pb=None)
            if o2 is None:
                emit(dict(arm=label, declined=True, grid=list(grid), sync=sync))
                return
            t2 = o2[0] if isinstance(o2, tuple) else o2
            emit(dict(arm=label, grid=list(grid), sync=sync,
                      absmax=float(ttnn.to_torch(t2).float().abs().max()),
                      serial=PTPB.LAST.get("serial"), built=PTPB.LAST.get("built")))

        launch("T1 in the tap, full grid", full, False)
        launch("T2 in the tap, after synchronize_device", full, True)
        launch("T3 in the tap, 2x2 grid (no weight mcast)", (2, 2), True)
        launch("T4 in the tap, 1x1 grid", (1, 1), True)
        raise _Stop

    T.Transition.pair_trans_pb = tap
    try:
        run([0])
    except _Stop:
        pass
    finally:
        T.Transition.pair_trans_pb = orig

    import ttnn as _t
    dev = T.get_device()
    x_t, mod = held["x"], held["mod"]
    for label, grid in (("P1 after unwind, full grid", tuple(T.COMPUTE_GRID_MAIN)),
                        ("P2 after unwind, 2x2 grid", (2, 2))):
        z2 = _t.from_torch(x_t.contiguous().to(torch.bfloat16), dtype=_t.bfloat16,
                           layout=_t.TILE_LAYOUT, device=dev, memory_config=_t.DRAM_MEMORY_CONFIG)
        o2 = PTPB.pair_trans_pb(z2, held["w12"], held["w3"], mod.norm_weight, mod.norm_bias, grid,
                                fidelity=_t.MathFidelity.HiFi2, resid=True, pb=None)
        if o2 is None:
            emit(dict(arm=label, declined=True))
            continue
        t2 = o2[0] if isinstance(o2, tuple) else o2
        emit(dict(arm=label, grid=list(grid), absmax=float(_t.to_torch(t2).float().abs().max()),
                  serial=PTPB.LAST.get("serial"), built=PTPB.LAST.get("built")))
    Path(args.out).write_text(json.dumps({"done": True}) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
