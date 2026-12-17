#!/usr/bin/env python3
"""pair_trans_pb_gfold on pair_trans_pb's own live call: float64 parity, then interleaved ms / mJ burns.

As gfold_probe.py (T1), for the Nth live pair_trans_pb call without a fused pair bias: base vs gamma folded into
w12 and beta / gamma as beta. The call adds into its input in place, so every parity call and every burn runs on its
own clone of the captured z; parity is on the transition's update (z_out - z) and the whole z_out vs float64.

    TT_VISIBLE_DEVICES=<chip> python perf/bzg_energy_fold/gfold_ptpb_probe.py --out ptgfold.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
for p in (ROOT, ROOT / "perf", ROOT / "perf" / "other512", ROOT / "scripts" / "gpu_vs_tt", ROOT / "perf" / "bzg_power",
          ROOT / "perf" / "bzg_trunk_kern"):
    sys.path.insert(0, str(p))
FIXTURE = ROOT / "perf" / "size512" / "fixtures" / "cfcb_512.yaml"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--burn-s", type=float, default=3.0)
    ap.add_argument("--call", type=int, default=3)
    ap.add_argument("--rounds", type=int, default=2, help="gfold burns; base runs rounds + 1 times around them")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import torch
    torch.set_grad_enabled(False)
    import ttnn
    from opburn import Sampler, summ
    from tt_bio import esmfold2 as _E
    import tt_bio.tenstorrent as T
    import tt_bio.pair_trans_pb as M
    from tt_bio.main import to_batch
    from tt_bio.runtime import umd_index_to_dev_node
    from tt_bio.worker import _WorkerState, _ensure_local_artifacts
    import tt_baseline
    from fold_ab_multi import patch_boltz2_cfg
    from abl_trunk import _sequence

    chip = int(os.environ["TT_VISIBLE_DEVICES"])
    S = Sampler(umd_index_to_dev_node()[chip]).start()
    tt_baseline.RECYCLING_STEPS, tt_baseline.SAMPLING_STEPS, tt_baseline.DIFFUSION_SAMPLES = 3, 200, 1
    patch_boltz2_cfg(diffusion_trace=True)
    _E.set_progress(lambda *x, **k: None)
    T.get_device(trace="diffusion")
    dev = T.get_device()
    out = dict(chip=chip, kernel="pair_trans_pb", call=a.call, burn_s=a.burn_s, limits=dict(power1_max_W=S.pmax),
               started=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), parity={}, rows=[])
    out_path = Path(a.out)

    def flush():
        out_path.write_text(json.dumps(out, indent=1) + "\n")

    def host(t):
        return ttnn.to_torch(t).double()

    def run(fn, args, kw):
        r = fn(*args, **kw)
        if r is None:
            return None
        if isinstance(r, tuple):   # fused_in_ln_pairs: (g_out, groups)
            for _ in r[1]:
                pass
            return [r[0]]
        return r

    def reference(args, kw):
        z, w12, w3, gz, bz = (host(t) for t in args[:5])
        K = int(args[0].shape[-1])
        H = w3.reshape(-1, w3.shape[-1]).shape[0]
        x = z.reshape(-1, K)
        g, b = gz.reshape(-1)[:K], bz.reshape(-1)[:K]
        mu = x.mean(-1, keepdim=True)
        xn = (x - mu) / torch.sqrt(((x - mu) ** 2).mean(-1, keepdim=True) + float(kw.get("eps", 1e-5))) * g + b
        w12 = w12.reshape(K, -1)
        w1 = w12[:, :H] * (2.0 if M.W1_HALF else 1.0)
        h = torch.nn.functional.silu(xn @ w1) * (xn @ w12[:, H:2 * H])
        o = h @ w3.reshape(H, -1)[:, :K]
        return (x + o if kw.get("resid", True) else o,)

    def rel(got, ref):
        got = got.reshape(ref.shape)
        return float(torch.sqrt(((got - ref) ** 2).mean() / (ref ** 2).mean()))

    def gfold_args(args, kw):
        z, w12, w3, gz, bz = args[:5]
        K = int(z.shape[-1])
        g, b = host(gz).reshape(-1)[:K], host(bz).reshape(-1)[:K]
        w = host(w12).reshape(K, -1) * g[:, None]
        up = lambda t, like: ttnn.from_torch(t.float().reshape(tuple(like.shape)), layout=ttnn.TILE_LAYOUT,  # noqa: E731
                                             device=dev, dtype=like.dtype, memory_config=like.memory_config())
        return (z, up(w, w12), w3, gz, up(b / g, bz)) + tuple(args[5:]), dict(kw, gfold=True)

    def call(fn, aa, kk, z0):
        """The in-place call on a fresh copy of z (resid adds into its input)."""
        z = ttnn.clone(z0)
        r = fn(z, *aa[1:], **kk)
        return z, r

    seen = {"n": 0, "done": False}

    def sweep(fn, args, kw):
        z0 = ttnn.clone(args[0])
        arms = {"base": (args, kw), "gfold": gfold_args(args, kw)}
        ref = reference(args, kw)
        for name, (aa, kk) in arms.items():
            z, r = call(fn, aa, kk, z0)
            ttnn.synchronize_device(dev)
            if r is None:
                out["parity"][name] = "declined"
                continue
            got = host(z if kk.get("resid", True) else r)
            out["parity"][name] = dict(z_out=rel(got, ref[0]),
                                       update=rel(got - host(z0).reshape(got.shape),
                                                  ref[0] - host(z0).reshape(ref[0].shape)))
            if name == "base":
                base_got = got
            else:
                z0h = host(z0).reshape(got.shape)
                out["parity"]["gfold_vs_base_update"] = rel(got - z0h, base_got - z0h)
            ttnn.deallocate(z)
            r = got = None
        print(json.dumps(out["parity"]), flush=True)
        flush()
        order = ["base"] + ["gfold", "base"] * a.rounds
        for i, name in enumerate(order):
            aa, kk = arms[name]
            aa = (ttnn.clone(z0),) + tuple(aa[1:])   # burns add into their own copy of z
            row = dict(setting=name, i=i)
            try:
                run(fn, aa, kk)
                ttnn.synchronize_device(dev)
                time.sleep(0.5)
                n, t0 = 0, time.perf_counter()
                while time.perf_counter() - t0 < a.burn_s:
                    for _ in range(16):
                        run(fn, aa, kk)
                    n += 16
                    ttnn.synchronize_device(dev)
                t1 = time.perf_counter()
                ms = 1e3 * (t1 - t0) / n
                s = summ(S.window(t0 + 0.5, t1), S.pmax)
                row.update(calls=n, ms_per_call=round(ms, 4), **s)
                if s.get("n"):
                    row["mJ_per_call"] = round(s["W_mean"] * ms, 2)
                    row["ms_at_1350"] = round(ms * s["aiclk_med"] / 1350, 4)
            except Exception as exc:
                row["error"] = f"{type(exc).__name__}: {exc}"[:300]
            print(json.dumps(row), flush=True)
            out["rows"].append(row)
            flush()

    def make(fn):
        def wrap(*args, **kw):
            seen["n"] += 1
            if seen["n"] >= a.call and not seen["done"] and kw.get("pb") is None:
                seen["done"] = True
                sweep(fn, args, kw)
            return fn(*args, **kw)
        wrap.__name__ = fn.__name__
        return wrap

    orig = {f: getattr(M, f) for f in ("pair_trans_pb",)}
    for f, fn in orig.items():
        setattr(M, f, make(fn))

    work = Path(tempfile.mkdtemp(prefix="bzg-ptgfold-"))
    p = work / "v0.yaml"
    p.write_text("version: 1\nsequences:\n  - protein:\n      id: A\n"
                 f"      sequence: {_sequence(FIXTURE)}\n      msa: empty\n")
    cfg = dict(
        model="boltz2", fast=False, output_format="cif", recycling_steps=3, sampling_steps=200,
        diffusion_samples=1, seed=0, trace=True, msa_dir=str(work / "msa"), struct_dir=str(work / "out"),
        use_msa_server=False, msa_db_path=None, use_envdb=False, msa_endpoint=None, single_sequence=True,
        msa_server_url=None, msa_pairing_strategy="greedy", msa_server_username=None,
        msa_server_password=None, api_key_value=None, max_msa_seqs=8192,
        write_pae=False, write_pde=False, write_embeddings=False, method=None,
    )
    _ensure_local_artifacts(cfg)
    state = _WorkerState("tenstorrent")
    state.load_model(cfg)
    state.bind_run("bzg-ptgfold", cfg)
    state.pfn = lambda *x, **k: None
    batch = to_batch(state.prepare(p, method=None, progress=state.pfn)[0], state.torch_device)
    torch.manual_seed(0)
    with state._maybe_ref_bf16():
        state.model.predict_many([batch])
    for f, fn in orig.items():
        setattr(M, f, fn)
    S.stop()
    out["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    out["swept"] = seen["done"]
    flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
