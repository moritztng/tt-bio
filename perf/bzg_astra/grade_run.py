"""Run one 512-token accuracy shard through the stock Boltz-2 serving benchmark."""
import argparse
import os
from pathlib import Path
import runpy
import sys

from perf.bzg_astra import placement

ROOT = placement.ROOT
KNOBS = ("T1_ROWS", "T1_SPLIT", "T1_NB", "T1_MCAST", "T1_FG", "T1_GMASK", "T1_PSIG", "T1_PSIG_FIRST",
         "T1_WFL", "T1_ZPRE", "T1_LN_BLK", "T1_L1_OUTPUT", "T1_L1_BACK", "T2_MCAST", "T2_ZW")
CANDIDATES = ("b+xy", *placement.SCHEDULE_ARMS)


def shard_inputs(index):
    rows = (ROOT / "perf/pfm_accuracy/set512.tsv").read_text().splitlines()[1:]
    names = [row.split("\t")[0] for row in rows]
    if len(set(names)) != 11 or not all(n.endswith("_512") for n in names):
        raise ValueError("unexpected accuracy set")
    return names[index::3]


def install(engine, tt, arm):
    """Expose the actual dispatch to bench.py's cumulative latch report.

    Only this single-worker process registers the schedule. Multi-sample
    confidence batches can have B > 1 and must keep the original descriptors.
    """
    try:
        from tt_bio import bmm_res as br, pair_swiglu_ws as pws, triatt_ln as tln, triatt_sdpa_tail as tst
    except ModuleNotFoundError:
        br = pws = tln = tst = None
    lever = "astra_" + arm.replace("+", "_")
    engine.LEVERS += (lever,)
    original = engine.TriangleMultiplication.__call__
    orig_ws = getattr(engine, "ws_swiglu", None)
    orig_ta = getattr(getattr(engine, "TriangleAttention", None), "__call__", None)
    binary = arm.startswith(("fg", "gm_"))
    if binary:
        tt.T1_FG_KEYS.add((4, 8, 4))
    defaults = {k: getattr(tt, k) for k in KNOBS}
    subblock = engine._TRIMUL_SUBBLOCK

    def checked(module, x, *args, **kwargs):
        if not engine.lever(lever) or tuple(x.shape) != (1, 512, 512, 128):
            return original(module, x, *args, **kwargs)
        before = placement.counters(tt)
        mask01 = module.mask01
        try:
            placement.select(engine, tt, arm)
            # Boltz-2 makes the trunk and confidence pair masks as outer
            # products of binary token_pad_mask. These inputs have no templates.
            if binary:
                module.mask01 = True
            result = original(module, x, *args, **kwargs)
            placement.verify_dispatch(tt, before, arm, 1)
            engine._latch(lever, "served")
            return result
        finally:
            module.mask01 = mask01
            vars(tt).update(defaults)
            if br is not None:
                br.FORCE_SPLIT = 0
                br.READ_ROT = False
            engine.WS_LN_L1 = False
            engine.WS_PSILU = False
            if pws is not None:
                pws.WFL = False
            if tln is not None:
                tln.L1_OUTS = ""
            if tst is not None:
                tst.ALIGN1_PLAIN = False
                tst.QK_SEED_SRCB = 0
            engine.set_trimul_subblock(subblock)

    def checked_ws(*args, **kwargs):
        if arm in ("gm_bres_a+xy", "bres_a+xy", "bres_ta_a+xy") and engine.lever(lever):
            engine.WS_LN_L1 = True
            engine.WS_PSILU = True
            if pws is not None:
                pws.WFL = (arm in ("bres_a+xy", "bres_ta_a+xy"))
            try:
                return orig_ws(*args, **kwargs)
            finally:
                engine.WS_LN_L1 = False
                engine.WS_PSILU = False
                if pws is not None:
                    pws.WFL = False
        return orig_ws(*args, **kwargs)

    def checked_ta(module, x, *args, **kwargs):
        if arm == "bres_ta_a+xy" and engine.lever(lever) and tuple(x.shape) == (1, 512, 512, 128):
            if tln is not None:
                tln.L1_OUTS = "qgb"
            if tst is not None:
                tst.ALIGN1_PLAIN = True
                tst.QK_SEED_SRCB = 3
            try:
                return orig_ta(module, x, *args, **kwargs)
            finally:
                if tln is not None:
                    tln.L1_OUTS = ""
                if tst is not None:
                    tst.ALIGN1_PLAIN = False
                    tst.QK_SEED_SRCB = 0
        return orig_ta(module, x, *args, **kwargs)

    engine.TriangleMultiplication.__call__ = checked
    if orig_ws is not None:
        engine.ws_swiglu = checked_ws
    if orig_ta is not None:
        engine.TriangleAttention.__call__ = checked_ta
    return f"{lever}:L=+{lever}" + ("+trimul_t1_fgmask" if binary else "")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("dram", *CANDIDATES), required=True)
    parser.add_argument("--shard", type=int, choices=range(3), required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    chip = os.environ["TT_VISIBLE_DEVICES"]
    if chip not in {"0", "2", "3", "10", "13", "14", "15"} or args.out.exists():
        parser.error("need one healthy assigned chip and a fresh output directory")
    from tt_bio.main import ensure_p300_mesh_descriptor
    ensure_p300_mesh_descriptor()
    from tt_bio import tenstorrent, trimul_tail

    arm = "dram" if args.arm == "dram" else install(tenstorrent, trimul_tail, args.arm)
    bench = ROOT / "perf/spd/bench.py"
    sys.argv = [str(bench), "--model", "boltz2", "--chip", chip, "--arm", arm, "--share", "0",
                "--data", str(args.data), "--out", str(args.out), "--inputs", ",".join(shard_inputs(args.shard)),
                "--seed", "101", "--warm", "3", "--samples", "5", "--recycles", "3"]
    runpy.run_path(str(bench), run_name="__main__")


if __name__ == "__main__":
    main()
