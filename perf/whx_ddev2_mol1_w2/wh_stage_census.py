#!/usr/bin/env python3
"""Synced stage census wrapper around perf/spd/bench.py for OpenDDE v2 and Mol-1.

Usage (on Galaxy host via run_cell.sh):
    python perf/whx_ddev2_mol1_w2/wh_stage_census.py --census-out OUT/census.json -- <bench.py args...>

Timers synchronize the device on both sides of each wrapped call (attribution only, NEVER mix
the instrumented wall time with a bare A/B wall time). Counters reset at the start of every
fold so rep 1 is cold (compile) and rep 2+ are warm.
"""
import atexit
import json
import runpy
import sys
import time
from collections import defaultdict
from pathlib import Path

WALL = defaultdict(lambda: {"n": 0, "s": 0.0})
FOLDS = []
STATE = {"dev": None, "active": False, "fold_idx": 0}


def _sync():
    dev = STATE["dev"]
    if dev is None:
        return
    import ttnn
    ttnn.synchronize_device(dev)


def _seq_of(args):
    for a in args:
        sh = getattr(a, "shape", None)
        if sh is None or len(sh) < 2:
            continue
        d = [int(x) for x in sh]
        return max(d[:-1]) if len(d) > 2 else d[-2]
    return None


def _patch(cls, name, key, *, by_seq=False, is_l1=False, track_fold=False):
    fn = getattr(cls, name, None)
    if fn is None or not callable(fn):
        return False

    # Avoid double wrapping
    if getattr(fn, "_whx_wrapped", False):
        return True

    def wrapped(self, *args, _fn=fn, _key=key, **kwargs):
        if STATE["dev"] is None:
            dev = getattr(self, "device", None)
            if dev is not None:
                STATE["dev"] = dev
        if track_fold:
            STATE["fold_idx"] += 1
            idx = STATE["fold_idx"]
            WALL.clear()
            STATE["active"] = (idx >= 2)
            _sync()
            t0 = time.perf_counter()
            try:
                return _fn(self, *args, **kwargs)
            finally:
                _sync()
                dt = time.perf_counter() - t0
                snap = {k: {"n": v["n"], "s": round(v["s"], 4)} for k, v in WALL.items()}
                FOLDS.append({"fold_idx": idx, "wall_s": round(dt, 4), "stages": snap})
                STATE["active"] = False
                _print_fold(idx, dt, snap)
        if not STATE["active"]:
            return _fn(self, *args, **kwargs)
        k = _key
        if by_seq:
            s = _seq_of(args)
            if s is not None:
                k = f"{_key}|S={s}"
        # Subtract nested timer overhead only at L1 vs L2/L3 conceptually; record inclusive wall.
        _sync()
        t0 = time.perf_counter()
        try:
            return _fn(self, *args, **kwargs)
        finally:
            _sync()
            dt = time.perf_counter() - t0
            d = WALL[k]
            d["n"] += 1
            d["s"] += dt

    wrapped._whx_wrapped = True
    setattr(cls, name, wrapped)
    return True


def _print_fold(idx, total, snap):
    print(f"\n=== CENSUS FOLD {idx} (synced wall={total:.3f} s) ===", flush=True)
    for prefix in ("L1:", "L2:", "L3:"):
        items = [(k, v) for k, v in snap.items() if k.startswith(prefix)]
        if not items:
            continue
        items.sort(key=lambda kv: -kv[1]["s"])
        print(f"  -- {prefix} --", flush=True)
        for k, v in items:
            pct = 100.0 * v["s"] / max(total, 1e-9)
            avg_ms = 1000.0 * v["s"] / max(v["n"], 1)
            print(f"    {k:40s} {v['s']:7.3f}s ({pct:5.1f}%)  n={v['n']:5d}  avg={avg_ms:7.2f}ms", flush=True)


def install_patches():
    import tt_bio.tenstorrent as T
    import tt_bio.protenix as P
    import tt_bio.opendde as OD

    # Top-level fold boundary
    _patch(P.Protenix, "fold", "FOLD:protenix", track_fold=True)
    _patch(OD.OpenDDE, "fold", "FOLD:opendde", track_fold=True)

    # L1 stages
    _patch(P.Protenix, "_trunk_cond", "L1:trunk_cond")
    _patch(OD.OpenDDE, "expand_and_refine", "L1:expand_refine")
    _patch(OD.OpenDDE, "_residue_trunk", "L1:residue_trunk")
    _patch(P.Protenix, "_diffusion_pair_cond", "L1:diff_pair_cond")
    _patch(P.DiffusionModule, "rollout_device", "L1:rollout_device")
    _patch(P.DiffusionModule, "denoise", "L1:denoise")
    _patch(P.DiffusionModule, "denoise_traced", "L1:denoise_traced")
    _patch(P.DiffusionModule, "_denoise_multiplicity", "L1:denoise_mult")
    _patch(P.ConfidenceHead, "confidence_device_samples", "L1:conf_dev_samples")
    _patch(P.ConfidenceHead, "confidence_device", "L1:conf_dev")
    _patch(P.ConfidenceHead, "confidence_samples", "L1:conf_samples")
    _patch(P.ConfidenceHead, "confidence", "L1:confidence")
    _patch(P.ConfidenceHead, "plddt", "L1:plddt")

    # L2 sub-stages
    _patch(P.Trunk, "__call__", "L2:Trunk", by_seq=True)
    _patch(P.Trunk, "_msa", "L2:trunk_msa", by_seq=True)
    _patch(P.Trunk, "_template", "L2:trunk_template", by_seq=True)
    _patch(P.TrunkInput, "__call__", "L2:TrunkInput", by_seq=True)
    _patch(OD.StructuralTokenExpander, "__call__", "L2:expander")
    _patch(P.DiffusionModule, "_atom_cond", "L2:atom_cond")
    _patch(P.DiffusionModule, "_dit_block_biases", "L2:dit_block_biases")
    _patch(P.DiffusionModule, "_token_dit_device", "L2:token_dit_device")
    _patch(P.DiffusionModule, "_denoise_device_m", "L2:denoise_device_m")
    _patch(P.DiffusionModule, "_denoise_device", "L2:denoise_device")

    # L3 op bodies (skip AttentionPairBias since n~5000 inflates sync overhead)
    _patch(T.Pairformer, "__call__", "L3:Pairformer", by_seq=True)
    for cls_name in ("TriangleMultiplication", "TriangleAttention", "OuterProductMean", "Transition"):
        cls = getattr(T, cls_name, None)
        if cls is not None:
            _patch(cls, "__call__", f"L3:{cls_name}", by_seq=True)
    # Also wrap MSAPairWeightedAveraging if present
    for cls_name in ("MSAPairWeightedAveraging", "PairWeightedAveraging"):
        cls = getattr(T, cls_name, None)
        if cls is not None:
            _patch(cls, "__call__", f"L3:{cls_name}", by_seq=True)


def main():
    import os
    argv = sys.argv[1:]
    out_path = None
    if "--census-out" in argv:
        i = argv.index("--census-out")
        out_path = Path(argv[i + 1])
        del argv[i:i + 2]
    if argv and argv[0] == "--":
        argv = argv[1:]
    spec = os.environ.get("TT_BIO_MOD_ATTRS", "")
    if spec:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from run_knob import _apply_mod_attrs
        _apply_mod_attrs(spec)
    bench_py = str(Path(__file__).resolve().parents[2] / "perf" / "spd" / "bench.py")
    sys.argv = [bench_py] + argv

    install_patches()

    dumped = [False]

    def _dump():
        if dumped[0]:
            return
        dumped[0] = True
        if out_path is not None:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps({"folds": FOLDS}, indent=2))
            print(f"[census] wrote {out_path} ({len(FOLDS)} folds)", flush=True)

    atexit.register(_dump)
    _orig_exit = os._exit

    def _exit_with_dump(code: int = 0) -> None:
        _dump()
        sys.stdout.flush()
        sys.stderr.flush()
        _orig_exit(code)

    os._exit = _exit_with_dump  # type: ignore[assignment]
    runpy.run_path(bench_py, run_name="__main__")


if __name__ == "__main__":
    main()
