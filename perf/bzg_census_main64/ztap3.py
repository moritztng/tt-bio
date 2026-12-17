#!/usr/bin/env python3
"""The FIRST fused call of the empty-MSA fold turns |z| 74 into 7.6e6, and the same input replayed
through the same kernel is correct (rel64 0.0032, |out| 135). So the defect is not the LayerNorm and
not the math: something about that call's tensor or its first-call state is.

This stops at that call and separates the three candidates in one process:
  A  re-run on a FRESH upload of the same host tensor with the module's OWN cached packed weights,
  B  re-run on a fresh upload with freshly packed weights,
  C  a second run of A (first-invocation state),
plus the call's tensor metadata (memory config, sharding, padded shape) and the call site, and a
host comparison of the module's cached `w12`/`w3` against the packing recomputed from its torch
weights.
"""
from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path


class _Stop(Exception):
    pass


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--blowup", type=float, default=1e3, help="out/in |max| ratio that counts as a blow-up")
    args = ap.parse_args()

    repo = Path(args.repo).resolve()
    sys.path.insert(0, str(repo / "perf" / "bzg_census_main64"))
    import diag_nomsa

    run = diag_nomsa._setup(repo, 1, "ztap3")
    import torch
    import ttnn
    import tt_bio.tenstorrent as T
    from tt_bio import pair_trans_pb as PTPB

    res: dict = {"calls": []}
    rows_path = Path(args.out).with_suffix(".rows.jsonl")
    rows_path.write_text("")

    def emit(d):
        # tt-metal's progress writer shares stdout without O_APPEND and clobbers it from offset 0.
        with open(rows_path, "a") as fh:
            fh.write(json.dumps(d) + "\n")
        print(json.dumps(d), flush=True)

    def stats(t):
        f = torch.isfinite(t)
        v = t[f].abs()
        return dict(nonfinite=int((~f).sum()),
                    absmax=float(v.max()) if v.numel() else float("nan"),
                    absmean=float(v.mean()) if v.numel() else float("nan"))

    def meta(x):
        return dict(shape=[int(d) for d in x.shape], padded=[int(d) for d in x.padded_shape],
                    dtype=str(x.dtype), layout=str(x.layout),
                    memcfg=str(x.memory_config()),
                    sharded=bool(getattr(x, "is_sharded", lambda: False)()))

    orig = T.Transition.pair_trans_pb

    def tap(self, x, pb=None, add_to_input=True, pb_l1=True):
        x_t = ttnn.to_torch(x).float()
        m = meta(x)
        site = [f"{f.filename.split('/')[-1]}:{f.lineno} {f.name}"
                for f in traceback.extract_stack()[-8:-1]]
        out = orig(self, x, pb=pb, add_to_input=add_to_input, pb_l1=pb_l1)
        if out is None:
            return out
        o = out[0] if isinstance(out, tuple) else out
        row = dict(idx=len(res["calls"]), pb=pb is not None, resid=bool(add_to_input),
                   meta=m, gz_meta=meta(self.norm_weight), bz_meta=meta(self.norm_bias),
                   site=site, inp=stats(x_t), out=stats(ttnn.to_torch(o).float()))
        res["calls"].append(row)
        emit(row)

        bad = row["out"]["nonfinite"] or (
            row["out"]["absmax"] == row["out"]["absmax"]
            and row["out"]["absmax"] > args.blowup * max(row["inp"]["absmax"], 1.0))
        if not bad or row["inp"]["nonfinite"]:
            return out

        dev = T.get_device()
        grid = tuple(T.COMPUTE_GRID_MAIN)
        up = lambda t: ttnn.from_torch(t.contiguous().to(torch.bfloat16), dtype=ttnn.bfloat16,
                                       layout=ttnn.TILE_LAYOUT, device=dev,
                                       memory_config=ttnn.DRAM_MEMORY_CONFIG)

        # float64 reference for this call (trans-only: the re-runs all pass pb=None)
        z64 = x_t.double()
        w1 = self.weights["fc1.weight"].t().double()
        w2 = self.weights["fc2.weight"].t().double()
        w3 = self.weights["fc3.weight"].t().double()
        gz = ttnn.to_torch(self.norm_weight).double().flatten()
        bz = ttnn.to_torch(self.norm_bias).double().flatten()
        ref = torch.empty_like(z64)
        for i in range(0, z64.shape[1], 64):           # chunked: h1/h2 at full height are 1 GB each
            zc = z64[:, i:i + 64]
            mu = zc.mean(-1, keepdim=True)
            var = ((zc - mu) ** 2).mean(-1, keepdim=True)
            zn = (zc - mu) * torch.rsqrt(var + 1e-5) * gz + bz
            h1, h2 = zn @ w1, zn @ w2
            r = ((h1 * torch.sigmoid(h1)) * h2) @ w3
            ref[:, i:i + 64] = (r + zc) if add_to_input else r

        def score(t):
            d = t.double() - ref
            s = stats(t)
            s["rel64"] = float(d.pow(2).mean().sqrt() / ref.pow(2).mean().sqrt().clamp_min(1e-12))
            return s

        def attempt(w12, w3d, label, gzd=None, bzd=None):
            z2 = up(x_t)
            o2 = PTPB.pair_trans_pb(z2, w12, w3d,
                                    self.norm_weight if gzd is None else gzd,
                                    self.norm_bias if bzd is None else bzd, grid,
                                    fidelity=ttnn.MathFidelity.HiFi2, resid=bool(add_to_input), pb=None)
            got = ttnn.to_torch(o2[0] if isinstance(o2, tuple) else o2).float()
            r = dict(arm=label, **score(got))
            emit(r)
            return r

        cached = self._ws_cache.get("ptpb")
        tries = []
        if cached is not None:
            tries.append(attempt(cached[0], cached[1], "A cached weights, fresh z"))
        fresh = PTPB.weights(self.weights["fc1.weight"].t(), self.weights["fc2.weight"].t(),
                             self.weights["fc3.weight"].t(), dev,
                             dtype=ttnn.bfloat16, half_w1=bool(PTPB.W1_HALF))
        tries.append(attempt(fresh[0], fresh[1], "B fresh weights, fresh z"))
        if cached is not None:
            tries.append(attempt(cached[0], cached[1], "C cached weights, fresh z, second run"))
        # D: the one thing ztap2's correct replay did differently - gz/bz re-uploaded from host
        # instead of the module's own device tensors.
        C = int(x_t.shape[-1])
        gz_d = up(ttnn.to_torch(self.norm_weight).reshape(1, 1, 1, C))
        bz_d = up(ttnn.to_torch(self.norm_bias).reshape(1, 1, 1, C))
        tries.append(attempt(fresh[0], fresh[1], "D fresh weights, fresh z, fresh gz/bz", gz_d, bz_d))
        if cached is not None:
            tries.append(attempt(cached[0], cached[1], "E cached weights, fresh z, fresh gz/bz", gz_d, bz_d))

        wcmp = {}
        if cached is not None:
            for name, dev_t, host_t in (("w12", cached[0], fresh[0]), ("w3", cached[1], fresh[1])):
                a, b = ttnn.to_torch(dev_t).float(), ttnn.to_torch(host_t).float()
                wcmp[name] = dict(shape=list(a.shape), equal=bool(torch.equal(a, b)),
                                  maxabsdiff=float((a - b).abs().max()),
                                  dev_absmax=float(a.abs().max()), host_absmax=float(b.abs().max()))
        res["weights"] = wcmp
        res["reruns"] = tries
        res["ref_absmax"] = float(ref.abs().max())
        emit(dict(weights=wcmp, ref_absmax=res["ref_absmax"]))
        raise _Stop

    T.Transition.pair_trans_pb = tap
    try:
        run([0])
        res["stopped_early"] = False
    except _Stop:
        res["stopped_early"] = True
    finally:
        T.Transition.pair_trans_pb = orig

    Path(args.out).write_text(json.dumps(res, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
