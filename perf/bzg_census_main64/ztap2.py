#!/usr/bin/env python3
"""Walk the empty-MSA `cfcb_512` fold call by call and find where `z` leaves the finite range.

`ztap.py` replayed the tensor the kernel sees at call 8 and every row came back NaN: that tensor
already holds non-finite values (`z_absmax = inf`), so the replay measured nothing. That is itself
the lead. This walks every `Transition.pair_trans_pb` call (fused and trans-only), records the
input/output magnitude trajectory, and stops at the FIRST call whose output goes non-finite while
its input is still finite. It saves that call's input and weights, then replays only that clean
tensor through every `LN1P` / `FAST_RSQRT` mode against a float64 reference.

`--arm ref` runs the same trajectory with no lever (tapping `Transition.__call__` on the C=128 pair
track), which says whether the stock path's `z` grows the same way.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


class _Stop(Exception):
    """Raised from the tap to end the fold once the first bad call is in hand."""


def _stats(t):
    import torch
    f = torch.isfinite(t)
    nf = int((~f).sum())
    vals = t[f].abs()
    return dict(
        nonfinite=nf,
        absmax=float(vals.max()) if vals.numel() else float("nan"),
        absmean=float(vals.mean()) if vals.numel() else float("nan"),
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--arm", default="kernel", choices=("kernel", "ref"))
    ap.add_argument("--max-calls", type=int, default=400)
    args = ap.parse_args()

    rows_path = Path(args.out).with_suffix(".rows.jsonl")
    rows_path.write_text("")

    repo = Path(args.repo).resolve()
    sys.path.insert(0, str(repo / "perf" / "bzg_census_main64"))
    import diag_nomsa

    run = diag_nomsa._setup(repo, 1, f"ztap2-{args.arm}")
    import torch
    import ttnn
    import tt_bio.tenstorrent as T
    from tt_bio import pair_trans_pb as PTPB

    calls: list[dict] = []
    grab: dict = {}
    worst: dict = {}

    def _keep(store, mod, x_t, add_to_input, idx):
        store.clear()
        store.update(
            idx=idx,
            x=x_t.clone(),
            w1=mod.weights["fc1.weight"].t().clone(),
            w2=mod.weights["fc2.weight"].t().clone(),
            w3=mod.weights["fc3.weight"].t().clone(),
            gz=ttnn.to_torch(mod.norm_weight).clone(),
            bz=ttnn.to_torch(mod.norm_bias).clone(),
            resid=bool(add_to_input),
        )

    def _record(mod, x_t, out, pb, add_to_input, shape):
        # `x_t` is read BEFORE the call: the kernel writes the residual back into `z` in place, so
        # reading `x` afterwards returns the output and every call would report in == out.
        idx = len(calls)
        si = _stats(x_t)
        row = dict(idx=idx, pb=pb is not None, shape=list(shape),
                   in_nonfinite=si["nonfinite"], in_absmax=si["absmax"], in_absmean=si["absmean"])
        if out is not None:
            o = out[0] if isinstance(out, tuple) else out
            so = _stats(ttnn.to_torch(o).float())
            row.update(out_nonfinite=so["nonfinite"], out_absmax=so["absmax"], out_absmean=so["absmean"])
        calls.append(row)
        # tt-metal's own progress writer shares this stdout without O_APPEND and clobbered the first
        # 40 rows of the first run from offset 0. Rows go to their own file.
        with open(rows_path, "a") as fh:
            fh.write(json.dumps(row) + "\n")

        if out is not None and mod is not None:
            blew_up = row["out_nonfinite"] or (
                row["out_absmax"] == row["out_absmax"]
                and row["out_absmax"] > 1e3 * max(row["in_absmax"], 1.0))
            if blew_up and not row["in_nonfinite"] and "x" not in grab:
                _keep(grab, mod, x_t, add_to_input, idx)
                raise _Stop
            if row["in_nonfinite"] and "x" not in grab and "x" in worst:
                # The blow-up already happened upstream of this call: replay the last clean input.
                grab.update(worst)
                raise _Stop
            if not row["in_nonfinite"] and row["in_absmax"] == row["in_absmax"]:
                _keep(worst, mod, x_t, add_to_input, idx)
        if idx + 1 >= args.max_calls:
            raise _Stop

    if args.arm == "kernel":
        orig = T.Transition.pair_trans_pb

        def tap(self, x, pb=None, add_to_input=True, pb_l1=True):
            shape = list(x.shape)
            x_t = ttnn.to_torch(x).float()
            out = orig(self, x, pb=pb, add_to_input=add_to_input, pb_l1=pb_l1)
            if out is not None:
                _record(self, x_t, out, pb, add_to_input, shape)
            return out

        T.Transition.pair_trans_pb = tap
    else:
        orig_call = T.Transition.__call__

        def tap_call(self, x, memory_config=None, add_to_input=False, mask=None):
            pair = (len(x.shape) == 4 and int(x.shape[-1]) == 128
                    and int(x.shape[1]) == int(x.shape[2]))
            shape = list(x.shape)
            x_t = ttnn.to_torch(x).float() if pair else None
            out = orig_call(self, x, memory_config=memory_config, add_to_input=add_to_input, mask=mask)
            if pair:
                _record(None, x_t, out, None, add_to_input, shape)
            return out

        T.Transition.__call__ = tap_call

    stopped = False
    try:
        run([0])
    except _Stop:
        stopped = True
    finally:
        if args.arm == "kernel":
            T.Transition.pair_trans_pb = orig
        else:
            T.Transition.__call__ = orig_call

    res = dict(arm=args.arm, stopped_early=stopped, n_calls=len(calls), calls=calls)

    cap = grab if "x" in grab else worst
    if "x" in cap:
        res["captured"] = dict(idx=cap["idx"], resid=cap["resid"],
                               reason="the call that blew up, or the last clean input before one")
        z = cap["x"].float()
        z64 = z.double()
        mu, sd = z64.mean(-1), z64.std(-1, unbiased=False)
        ratio = (mu.abs() / sd.clamp_min(1e-30)).flatten()
        res["captured"]["stats"] = dict(
            shape=list(z.shape), absmax=float(z64.abs().max()),
            std_min=float(sd.min()), std_median=float(sd.median()), std_max=float(sd.max()),
            mu_over_std={f"q{p:.2f}": float(ratio.quantile(torch.tensor(p, dtype=torch.float64)))
                         for p in (0.5, 0.9, 0.99, 1.0)},
        )

        w1, w2, w3 = cap["w1"].double(), cap["w2"].double(), cap["w3"].double()
        gz, bz = cap["gz"].double().flatten(), cap["bz"].double().flatten()
        m = z64.mean(-1, keepdim=True)
        v = ((z64 - m) ** 2).mean(-1, keepdim=True)
        zn = (z64 - m) * torch.rsqrt(v + 1e-5) * gz + bz
        h1, h2 = zn @ w1, zn @ w2
        ref = ((h1 * torch.sigmoid(h1)) * h2) @ w3
        if cap["resid"]:
            ref = ref + z64

        dev = T.get_device()
        grid = tuple(T.COMPUTE_GRID_MAIN)
        w12_d, w3_d = PTPB.weights(cap["w1"], cap["w2"], cap["w3"], dev,
                                   dtype=ttnn.bfloat16, half_w1=bool(PTPB.W1_HALF))
        C = int(z.shape[-1])
        up = lambda t: ttnn.from_torch(t.contiguous().to(torch.bfloat16), dtype=ttnn.bfloat16,
                                       layout=ttnn.TILE_LAYOUT, device=dev,
                                       memory_config=ttnn.DRAM_MEMORY_CONFIG)
        gz_d, bz_d = up(cap["gz"].reshape(1, 1, 1, C)), up(cap["bz"].reshape(1, 1, 1, C))

        def rel_rms(got):
            d = got.double() - ref
            return float(d.pow(2).mean().sqrt() / ref.pow(2).mean().sqrt().clamp_min(1e-12))

        keep = (PTPB.LN1P, PTPB.SQ_BF16, PTPB.ALL_BF16, PTPB.FAST_RSQRT)
        rows = []
        for ln1p in (0, 1, 2, 3, 4):
            for rsq in ((1, 0, 2) if ln1p in (3, 4) else (1, 0)):
                PTPB.LN1P, PTPB.FAST_RSQRT = ln1p, rsq
                PTPB.SQ_BF16, PTPB.ALL_BF16 = 1, 1
                z_d = up(z)
                try:
                    out = PTPB.pair_trans_pb(z_d, w12_d, w3_d, gz_d, bz_d, grid,
                                             fidelity=ttnn.MathFidelity.HiFi2,
                                             resid=cap["resid"], pb=None)
                    got = ttnn.to_torch(out if not isinstance(out, tuple) else out[0]).double()
                    f = torch.isfinite(got)
                    rows.append(dict(ln1p=ln1p, fast_rsqrt=rsq, rel64=rel_rms(got),
                                     nonfinite=int((~f).sum()),
                                     absmax=float(got[f].abs().max()) if int(f.sum()) else float("nan")))
                except Exception as exc:
                    rows.append(dict(ln1p=ln1p, fast_rsqrt=rsq, error=str(exc)[:200]))
                print(json.dumps(rows[-1]), flush=True)
        PTPB.LN1P, PTPB.SQ_BF16, PTPB.ALL_BF16, PTPB.FAST_RSQRT = keep
        res["replay"] = rows

    Path(args.out).write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "calls"}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
