#!/usr/bin/env python3
"""mmsweep.py: standalone config sweep of the four Wormhole RFD4 token-track matmuls (rfn-wh-tokmm).

`WH-TOKFFN.md` measured the four token matmuls at ~38 TFLOP/s against the 107.1 TFLOP/s bfp8z-HiFi2
rate of `WH-FLOOR.md`. This asks where that goes, with no model and no trunk call: build the exact
operands each matmul sees at 336-in-352 batch 4, then time `minimal_matmul` under its shipped block
table against block/grid, fidelity, accumulator and output-dtype variants, plus the 2D multicast
`ttnn.linear` plan and ttnn's own default.

Every arm is timed synced (warm 3, median of `--reps`) and checked against a host float32 reference,
so a config that is fast because it computed the wrong thing cannot read as a win. Results append to
`<out>.jsonl` as each arm finishes and a re-run skips the arms already there, so a cell cut at its
cap keeps what it measured and the next cell continues.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from tt_bio.main import ensure_p300_mesh_descriptor  # noqa: E402

ensure_p300_mesh_descriptor()

import torch  # noqa: E402
import ttnn  # noqa: E402

TILE = 32

#: The four token-track matmuls of one RFD4 depth-3 trunk call at 336 in 352, batch 4, as
#: `WH-TOKFFN.md` c5 names them. `bias` and `w_dtype` follow `tt_bio/rfd4/trunk.py` with
#: `WH_NORMAL_LEVERS` on (`tok_w8` -> bfp8 weights at HiFi2, bf16 activations and output).
#: `calls` is how many of each run per depth-3 trunk call (42 = 14 blocks x 3 depth).
SHAPES = {
    #            n_tok  k     n_out  bias   calls  measured_ms (c5_diag, AICLK 1000)
    "fc_xg":    dict(k=768,  n=6144, bias=False, calls=42, c5_ms=0.330),
    "trans_dn": dict(k=3072, n=768,  bias=False, calls=42, c5_ms=0.167),
    "qkvg":     dict(k=768,  n=3072, bias=True,  calls=42, c5_ms=0.164),
    "out":      dict(k=768,  n=768,  bias=True,  calls=42, c5_ms=0.073),
}

#: The shipped `_TOK_MIN_MM_WH` entry for each shape (M_block, K_block, N_block, sub_h, sub_w).
SHIPPED = {
    # `_TOK_MIN_MM_WH` is keyed by (kt, nt): fc_xg is (24, 192) -> (4, 4, 8), NOT the (24, 96) entry.
    "fc_xg": (4, 4, 8, 2, 2),
    "trans_dn": (8, 4, 4, 2, 2),
    "qkvg": (4, 4, 6, 2, 2),
    "out": (8, 4, 4, 2, 2),
}


def _blocks(mt: int, nt: int, mb: int, nb: int, ncores: int) -> tuple[int, int, float]:
    """(#blocks, waves, grid fill) for a `minimal_matmul` block choice."""
    blocks = -(-mt // mb) * (-(-nt // nb))
    waves = -(-blocks // ncores)
    return blocks, waves, round(blocks / (waves * ncores), 3)


def _candidates(name: str, mt: int, kt: int, nt: int, ncores: int) -> list[dict]:
    """Block/grid candidates for one shape: the shipped entry, then divisor blocks ranked by grid fill."""
    arms: list[dict] = []
    seen: set[tuple] = set()

    def add(spec, tag):
        mb, kb, nb, sh, sw = spec
        if mb > mt or kb > kt or nb > nt or sh > mb or sw > nb or sh * sw > 4:
            return
        if spec in seen:
            return
        seen.add(spec)
        blocks, waves, fill = _blocks(mt, nt, mb, nb, ncores)
        arms.append(dict(kind="min_mm", spec=spec, tag=tag, blocks=blocks, waves=waves, fill=fill))

    add(SHIPPED[name], "shipped")
    # Block candidates: mb over divisors of mt, nb over divisors of nt, kb over divisors of kt.
    # Keep the list short -- every arm is a JIT compile on a booked chip.
    for mb in (2, 4, 8, 11):
        if mt % mb:
            continue
        for nb in (2, 3, 4, 6, 8, 12, 16, 24):
            if nt % nb:
                continue
            blocks, waves, fill = _blocks(mt, nt, mb, nb, ncores)
            if fill < 0.85 or waves > 6:
                continue
            sh = 2 if mb % 2 == 0 else 1
            sw = max((d for d in (4 // sh, 2, 1) if nb % d == 0), default=1)
            add((mb, 4, nb, sh, sw), f"fill{fill}")
    arms.sort(key=lambda a: (a["tag"] != "shipped", -a["fill"], a["waves"]))
    return arms[:9]


def _traffic(mt: int, kt: int, nt: int, mb: int, nb: int, in0_tb: int, in1_tb: int) -> float:
    """DRAM bytes a `minimal_matmul` block schedule reads: each block reads its own full-K in0 rows
    and in1 columns, so traffic ~ blocks * kt * (mb * in0_tile + nb * in1_tile). Bigger `nb` cuts the
    in0 re-reads, bigger `mb` cuts the in1 re-reads; this is what ranks the wide sweep."""
    blocks = -(-mt // mb) * (-(-nt // nb))
    return blocks * kt * (mb * in0_tb + nb * in1_tb) / 1e6


def _candidates_wide(name: str, mt: int, kt: int, nt: int, ncores: int, cap: int = 30) -> list[dict]:
    """A wider block/grid sweep, ranked by predicted DRAM traffic rather than by grid fill.

    Round 1 showed fill is not what binds: `trans_dn` and `out` ship a 0.50-fill block that beat every
    0.917-fill block, while `fc_xg` and `qkvg` paid for a bigger `N_block`. Both are the traffic term.
    """
    arms: list[dict] = []
    seen: set[tuple] = set()
    for mb in (1, 2, 4, 8, 11, 22, 44):
        if mb > mt or mt % mb:
            continue
        for nb in (4, 6, 8, 12, 16, 24, 32, 48):
            if nb > nt or nt % nb:
                continue
            blocks, waves, fill = _blocks(mt, nt, mb, nb, ncores)
            if blocks < ncores // 4:
                continue
            # L1: in0 block + in1 block + output block, with a slack for double buffering.
            if (mb * 4 * 2048 + 4 * nb * 1088 + mb * nb * 2048) > 1_000_000:
                continue
            for sh, sw in ((2, 2), (1, 4), (4, 1), (1, 2), (2, 1), (1, 1)):
                if sh > mb or sw > nb or mb % sh or nb % sw:
                    continue
                spec = (mb, 4, nb, sh, sw)
                if spec in seen:
                    continue
                seen.add(spec)
                arms.append(dict(kind="min_mm", spec=spec, tag=f"w{fill}", blocks=blocks,
                                 waves=waves, fill=fill, w="bfp8", fid="hifi2", fp32=True,
                                 odt="bf16", xdt="bf16",
                                 traffic_mb=round(_traffic(mt, kt, nt, mb, nb, 2048, 1088), 1)))
                break  # one subblock per block shape; the subblock sweep rides the best block below
    arms.sort(key=lambda a: a["traffic_mb"])
    return arms[:cap]


def _ckc(fid, fp32_acc: bool):
    return ttnn.WormholeComputeKernelConfig(
        math_fidelity=fid, math_approx_mode=False, fp32_dest_acc_en=fp32_acc, packer_l1_acc=True,
    )


FIDS = {"hifi4": ttnn.MathFidelity.HiFi4, "hifi2": ttnn.MathFidelity.HiFi2, "lofi": ttnn.MathFidelity.LoFi}
DTYPES = {"bf16": ttnn.bfloat16, "bfp8": ttnn.bfloat8_b}


def _free(t):
    if t is not None and hasattr(t, "is_allocated") and t.is_allocated():
        ttnn.deallocate(t)


def _time(dev, fn, warm: int, reps: int) -> tuple[float, float]:
    """(median us, min us) of a synced call, output freed between reps."""
    for _ in range(warm):
        _free(fn())
        ttnn.synchronize_device(dev)
    ts = []
    for _ in range(reps):
        ttnn.synchronize_device(dev)
        t0 = time.perf_counter()
        out = fn()
        ttnn.synchronize_device(dev)
        ts.append(1e6 * (time.perf_counter() - t0))
        _free(out)
    return round(statistics.median(ts), 2), round(min(ts), 2)


def _rel_l2(got: torch.Tensor, ref: torch.Tensor) -> float:
    d = (got.double() - ref.double())
    den = float(ref.double().norm())
    return round(float(d.norm() / den) if den > 0 else float(d.norm()), 6)


def run_shape(dev, name: str, batch: int, n_tok: int, reps: int, warm: int, done: set, emit,
              wide: bool = False) -> None:
    cfg = SHAPES[name]
    k, n_out = cfg["k"], cfg["n"]
    m = batch * n_tok
    mt, kt, nt = m // TILE, k // TILE, n_out // TILE
    g = dev.compute_with_storage_grid_size()
    gx, gy = int(g.x), int(g.y)
    ncores = gx * gy

    torch.manual_seed(0)
    xt = (torch.randn(batch, n_tok, k, dtype=torch.float32) * 0.5)
    wt = (torch.randn(k, n_out, dtype=torch.float32) * (1.0 / math.sqrt(k)))
    bt = (torch.randn(n_out, dtype=torch.float32) * 0.1) if cfg["bias"] else None
    ref = xt.reshape(m, k) @ wt
    if bt is not None:
        ref = ref + bt
    ref = ref.reshape(batch, n_tok, n_out)
    flops = 2.0 * m * k * n_out

    def dev_t(t, dt, layout=ttnn.TILE_LAYOUT):
        return ttnn.from_torch(t.contiguous(), dtype=dt, layout=layout, device=dev)

    xs = {d: dev_t(xt, DTYPES[d]) for d in ("bf16", "bfp8")}
    ws = {d: dev_t(wt, DTYPES[d]) for d in ("bfp8", "bf16")}
    bias = dev_t(bt.reshape(1, n_out), ttnn.bfloat16) if bt is not None else None

    arms: list[dict] = []
    if wide:
        arms = _candidates_wide(name, mt, kt, nt, ncores)
        best = arms[0]["spec"] if arms else SHIPPED[name]
        mb, kb, nb = best[0], best[1], best[2]
        for sh, sw in ((1, 4), (2, 2), (4, 1), (1, 2), (2, 1), (1, 1)):
            if sh <= mb and sw <= nb and mb % sh == 0 and nb % sw == 0 and (mb, kb, nb, sh, sw) != best:
                arms.append(dict(kind="min_mm", spec=(mb, kb, nb, sh, sw), tag="sub"))
        for kb2 in (2, 8, 12, 24):
            if kb2 <= kt and kt % kb2 == 0:
                arms.append(dict(kind="min_mm", spec=(mb, kb2, nb, best[3], best[4]), tag=f"kb{kb2}"))
        for odt, xdt in (("bfp8", "bf16"), ("bf16", "bfp8"), ("bfp8", "bfp8")):
            arms.append(dict(kind="min_mm", spec=best, tag=f"x{xdt}_o{odt}", odt=odt, xdt=xdt))
        arms.append(dict(kind="min_mm", spec=SHIPPED[name], tag="shipped"))
    else:
        arms = [dict(a) for a in _candidates(name, mt, kt, nt, ncores)]
    if not wide:
        base_spec = SHIPPED[name]
        # Fidelity / accumulator / output-dtype levers on the shipped block and on the best-fill block.
        alts = [base_spec]
        for a in arms:
            if a["tag"] != "shipped":
                alts.append(a["spec"])
                break
        # A deeper K block re-reads in0/in1 fewer times per output block: the traffic lever, not the grid one.
        for spec in list(alts):
            mb, kb, nb, sh, sw = spec
            for kb2 in (8, 12, 24):
                if kb2 > kt or kt % kb2:
                    continue
                arms.append(dict(kind="min_mm", spec=(mb, kb2, nb, sh, sw), tag=f"kb{kb2}"))
        for spec in alts:
            for fid, fp32, odt in (("hifi2", False, "bf16"), ("lofi", True, "bf16"),
                                   ("lofi", False, "bf16"), ("hifi2", True, "bfp8")):
                if odt == "bfp8" and name not in ("fc_xg", "qkvg"):
                    continue
                arms.append(dict(kind="min_mm", spec=spec, tag=f"{fid}_fp32{int(fp32)}_{odt}",
                                 fid=fid, fp32=fp32, odt=odt))
        # ttnn's own default program (no config) and the 2D multicast plan `tok_mm2d` would pick.
        arms.append(dict(kind="ttnn_default", spec=None, tag="default"))
        arms.append(dict(kind="mm2d", spec=None, tag="plan"))

    for a in arms:
        a.setdefault("w", "bfp8")
        a.setdefault("fid", "hifi2")
        a.setdefault("fp32", True)
        a.setdefault("odt", "bf16")
        a.setdefault("xdt", "bf16")
        a.setdefault("traffic_mb", None)
        if "blocks" not in a:
            if a.get("spec"):
                b, wv, fl = _blocks(mt, nt, a["spec"][0], a["spec"][2], ncores)
            else:
                b, wv, fl = 0, 0, 0.0
            a["blocks"], a["waves"], a["fill"] = b, wv, fl

    for a in arms:
        key = (f"{name}|b{batch}|{a['kind']}|{a['spec']}|{a['tag']}|{a['w']}|{a['fid']}"
               f"|{int(a['fp32'])}|{a['odt']}|{a['xdt']}")
        if key in done:
            continue
        rec = dict(key=key, shape=name, batch=batch, n_tok=n_tok, m=m, k=k, n_out=n_out,
                   mt=mt, kt=kt, nt=nt, grid=[gx, gy], calls=cfg["calls"], c5_ms=cfg["c5_ms"],
                   kind=a["kind"], spec=list(a["spec"]) if a["spec"] else None, tag=a["tag"],
                   w=a["w"], fid=a["fid"], fp32_acc=a["fp32"], odt=a["odt"], xdt=a["xdt"],
                   blocks=a["blocks"], waves=a["waves"], fill=a["fill"], traffic_mb=a["traffic_mb"])
        ckc = _ckc(FIDS[a["fid"]], a["fp32"])
        w = ws[a["w"]]
        x = xs[a["xdt"]]
        odt = DTYPES[a["odt"]]
        try:
            if a["kind"] == "min_mm":
                mb, kb, nb, sh, sw = a["spec"]
                mcfg = ttnn.MinimalMatmulConfig(
                    M_block_size=mb, K_block_size=kb, N_block_size=nb,
                    subblock_h=sh, subblock_w=sw,
                    compute_with_storage_grid_size=ttnn.CoreCoord(gx, gy))
                def call(mcfg=mcfg, x=x, w=w, ckc=ckc, odt=odt):
                    return ttnn.experimental.minimal_matmul(
                        x, w, bias_tensor=bias, dtype=odt, compute_kernel_config=ckc, config=mcfg)
            elif a["kind"] == "ttnn_default":
                def call(x=x, w=w, ckc=ckc, odt=odt):
                    return ttnn.linear(x, w, bias=bias, dtype=odt, compute_kernel_config=ckc)
            else:
                from tt_bio.rfd4.trunk import _tok_mm2d_plan
                plan = _tok_mm2d_plan(mt, kt, nt, gx, gy, in0_tb=2048, in1_tb=1088, out_tb=2048,
                                      fp32_acc=a["fp32"], has_bias=bias is not None,
                                      budget=850_000 if gx <= 8 else 1_150_000)
                if plan is None:
                    rec["error"] = "no 2D plan"
                    emit(rec)
                    continue
                pgx, pgy, pm, pn, kb, sh, sw, oh, ow = plan
                rec["plan"] = list(plan)
                pc = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
                    compute_with_storage_grid_size=ttnn.CoreCoord(pgx, pgy),
                    in0_block_w=kb, out_subblock_h=sh, out_subblock_w=sw,
                    out_block_h=oh, out_block_w=ow, per_core_M=pm, per_core_N=pn,
                    transpose_mcast=False, fused_activation=None, fuse_batch=True)
                def call(pc=pc, x=x, w=w, ckc=ckc, odt=odt):
                    return ttnn.linear(x, w, bias=bias, dtype=odt, program_config=pc,
                                       compute_kernel_config=ckc)

            probe = call()
            ttnn.synchronize_device(dev)
            got = ttnn.to_torch(probe).reshape(batch, n_tok, n_out).float()
            _free(probe)
            rec["rel_l2"] = _rel_l2(got, ref)
            del got
            med, lo = _time(dev, call, warm, reps)
            rec["us"] = med
            rec["us_min"] = lo
            rec["tflops"] = round(flops / (med * 1e-6) / 1e12, 1)
            rec["ms_per_trunk_call"] = round(med * cfg["calls"] / 1000.0, 3)
        except Exception as exc:  # noqa: BLE001
            rec["error"] = repr(exc)[:300]
        emit(rec)

    _free(bias)
    for t in list(xs.values()) + list(ws.values()):
        _free(t)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, help="summary json; arms append to <out>.jsonl")
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--n", type=int, default=352)
    p.add_argument("--reps", type=int, default=15)
    p.add_argument("--warm", type=int, default=3)
    p.add_argument("--shapes", default="fc_xg,trans_dn,qkvg,out")
    p.add_argument("--wide", action="store_true",
                   help="traffic-ranked block sweep plus subblock, K-block and bfp8 activation/output arms")
    args = p.parse_args()

    out = Path(args.out)
    jsonl = Path(str(out) + ".jsonl")
    done = set()
    if jsonl.exists():
        for line in jsonl.read_text().splitlines():
            try:
                done.add(json.loads(line)["key"])
            except Exception:  # noqa: BLE001
                pass
    fh = jsonl.open("a")

    def emit(rec):
        fh.write(json.dumps(rec) + "\n")
        fh.flush()
        print(json.dumps({k: rec[k] for k in ("shape", "kind", "tag", "spec", "fid", "fp32_acc",
                                              "odt", "fill", "us", "tflops", "rel_l2", "error")
                          if k in rec}), flush=True)

    from tt_bio import tenstorrent as T
    dev = T.get_device()
    try:
        for name in args.shapes.split(","):
            name = name.strip()
            if not name:
                continue
            print(f"=== {name} b{args.batch} n{args.n}", flush=True)
            run_shape(dev, name, args.batch, args.n, args.reps, args.warm, done, emit, args.wide)
    finally:
        fh.close()
        T.cleanup()

    # Summary: best arm per shape among those whose rel_l2 is within 1.5x of the shipped arm's.
    recs = [json.loads(l) for l in jsonl.read_text().splitlines() if l.strip()]
    summary = {}
    for name in SHAPES:
        rs = [r for r in recs if r["shape"] == name and r.get("us") and r["batch"] == args.batch]
        if not rs:
            continue
        ship = next((r for r in rs if r["tag"] == "shipped"), None)
        bar = (ship or rs[0]).get("rel_l2", 1.0) * 1.5
        ok = [r for r in rs if r.get("rel_l2", 9) <= bar]
        best = min(ok or rs, key=lambda r: r["us"])
        summary[name] = {
            "shipped_us": ship and ship["us"], "shipped_tflops": ship and ship["tflops"],
            "best_us": best["us"], "best_tflops": best["tflops"], "best_rel_l2": best.get("rel_l2"),
            "best": {k: best[k] for k in ("kind", "spec", "tag", "fid", "fp32_acc", "odt", "fill")},
            "gain_ms_per_trunk_call": ship and round((ship["us"] - best["us"]) * SHAPES[name]["calls"] / 1000.0, 3),
        }
    tot = sum(v["gain_ms_per_trunk_call"] or 0 for v in summary.values())
    out.write_text(json.dumps({"batch": args.batch, "n": args.n, "reps": args.reps,
                               "per_shape": summary,
                               "total_gain_ms_per_trunk_call": round(tot, 3),
                               "total_gain_s_per_design": round(tot * 0.015, 4)}, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    print(f"total {tot:.3f} ms/trunk call = {tot * 0.015:.4f} s/design", flush=True)


if __name__ == "__main__":
    main()
