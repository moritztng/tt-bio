#!/usr/bin/env python3
"""Which of OpenFold3's armed levers actually FIRE, and why the rest do not (bxf-of3 pass 22).

Pass 18 priced sixteen screen-2 arms as null. Thirteen of them returned a pLDDT bit-identical to base,
which for an ARITHMETIC lever (a bfp8 store, a fidelity change) is proof it never fired, not proof it
does not pay. Every name is registered in `tenstorrent.py`, so they are route- or shape-inert on this
model. This runs one fold per arm and dumps `tt_bio.tenstorrent.LATCH_STATS` (served / declined / why
per gated path) beside the fold's pLDDT, so each arm is recorded as FIRED or INERT with a reason.

No timing is quoted from this: one fold per arm, on a shared box, is a reach census, not a cell.

    TT_VISIBLE_DEVICES=22 TT_BIO_LEASE_CARDS=22 TT_BIO_LEASE_HOLDER=worker:bxf-of3 \
      python3 perf/bxf_of3/reach_screen.py --fast --arms pair_bfp8z,ws_b8_plain --out out/reach.json
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

DEFAULT_ARMS = ("pair_bfp8z", "pair_x8", "ws_b8_plain", "trimul_tail_hifi2", "pair_block_hifi2",
                "pair_bias_rms", "triatt_q10", "pair_mm")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--tree", type=Path, default=None)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--target", default="cdk2x2")
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--arms", default=",".join(DEFAULT_ARMS))
    a = ap.parse_args()

    tree = (a.tree or Path(__file__).resolve().parents[2]).resolve()
    sys.path.insert(0, str(tree))
    sys.path.insert(0, str(tree / "scripts" / "gpu_vs_tt"))
    sys.path.insert(0, str(tree / "perf"))

    from tt_bio.main import (_detect_p300_devices, _find_ttnn_mesh_graph_descriptor,
                             _resolve_sampling_steps)
    if _detect_p300_devices() and not os.environ.get("TT_MESH_GRAPH_DESC_PATH"):
        mgd = _find_ttnn_mesh_graph_descriptor("p150_mesh_graph_descriptor.textproto")
        if mgd:
            os.environ["TT_MESH_GRAPH_DESC_PATH"] = mgd

    import clocksample
    import tt_baseline as B
    import tt_bio.tenstorrent as T
    assert Path(T.__file__).resolve().is_relative_to(tree), f"tt_bio came from {T.__file__}"

    def latches():
        return copy.deepcopy({k: dict(r) for k, r in getattr(T, "LATCH_STATS", {}).items()})

    def delta(before, after):
        out = {}
        for k, r in after.items():
            b = before.get(k, {})
            d = {f: (v - b.get(f, 0)) if isinstance(v, (int, float)) else v
                 for f, v in r.items() if f != "why"}
            d = {f: v for f, v in d.items() if v}
            why = r.get("why")
            if d or why != b.get("why"):
                if why:
                    d["why"] = why
                out[k] = d
        return out

    B.SAMPLING_STEPS = _resolve_sampling_steps(None, "openfold3")
    fixdir = tree / "perf" / "size512" / "fixtures"
    tgt, a3m = fixdir / f"{a.target}_{a.size}.yaml", fixdir / f"{a.target}_{a.size}.a3m"
    msa_dir = tree / f".msa_xmodel_openfold3_{a.size}"

    arms = ["", *a.arms.split(",")]
    rec = {"fast": a.fast, "size": a.size, "tree": str(tree),
           "card": os.environ.get("TT_VISIBLE_DEVICES"), "arms": []}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    base_plddt = None

    for arm in arms:
        os.environ["TT_BIO_LEVERS"] = f"+{arm}" if arm else ""
        one_fold = B.build_fold("openfold3", msa_dir, tgt, a3m, fast=a.fast)[0]
        one_fold()                                   # cold: build the program cache
        before = latches()
        with clocksample.during(period=0.5) as clk:
            t0 = time.perf_counter()
            fold_s, out = one_fold()
            wall = time.perf_counter() - t0
        sm = clk.summary()
        plddt = out.get("plddt", out.get("complex_plddt")) if isinstance(out, dict) else None
        if not arm:
            base_plddt = plddt
        d = delta(before, latches())
        row = {"arm": arm or "base", "fold_s": round(fold_s, 3), "wall_s": round(wall, 3),
               "plddt": plddt, "moved_output": (plddt != base_plddt) if arm else None,
               "latches": d, "aiclk": (next(iter(sm.values())) if sm else {})}
        rec["arms"].append(row)
        a.out.write_text(json.dumps(rec, indent=1))
        print(f"[{row['arm']}] fold {row['fold_s']}s plddt={plddt} moved={row['moved_output']} "
              f"latches={json.dumps(d)[:400]}", flush=True)

    print(f"WROTE {a.out}")


if __name__ == "__main__":
    main()
