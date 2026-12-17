#!/usr/bin/env python3
"""trimul_t1_gfold on T1's own live call: float64 parity, then interleaved ms / mJ burns.

At the Nth live T1 call of a real B=1 cfcb_512 fold on the ship stack, run that exact call as shipped (base) and with
gamma folded into the three weights and beta / gamma as beta (gfold, trimul_tail.t1_gfold_weights). Both arms are
checked against a float64 reference built from the call's own x, gamma, beta and weights (rel RMS of a, b, g_out),
then burned alternately (base, gfold, base, gfold, base) with the 20 Hz board sampler on: ms/call, AICLK, W, mJ/call.
The folded weights are folded from the device's bf16 weights here (the engine folds from the fp32 checkpoint), so
the probe's gfold error is an upper bound of the engine's.

    TT_VISIBLE_DEVICES=<chip> python perf/bzg_energy_fold/gfold_probe.py --out gfold.json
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
    import tt_bio.trimul_tail as M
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
    out = dict(chip=chip, kernel="t1", call=a.call, burn_s=a.burn_s, limits=dict(power1_max_W=S.pmax),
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
        x, ln_w, ln_b, wpT, wgT, wgo = (host(t) for t in args[:6])
        eps = float(kw.get("eps", 1e-5))
        K = int(args[0].shape[-1])
        x = x.reshape(-1, K)
        g, b = ln_w.reshape(-1)[:K], ln_b.reshape(-1)[:K]
        mu = x.mean(-1, keepdim=True)
        xn = (x - mu) / torch.sqrt(((x - mu) ** 2).mean(-1, keepdim=True) + eps) * g + b
        wpT, wgT = wpT.reshape(-1, wpT.shape[-1])[:, :K], wgT.reshape(-1, wgT.shape[-1])[:, :K]
        ab = (xn @ wpT.t()) * torch.sigmoid(xn @ wgT.t())            # [B*S*S, 2C]
        gout = xn @ wgo.reshape(-1, wgo.shape[-1])[:K]
        shp = [int(d) for d in args[0].shape]
        B = shp[0] if len(shp) == 4 else 1
        Sn, C = shp[-2], ab.shape[-1] // 2
        ab = ab.reshape(B, Sn, Sn, 2 * C).permute(0, 3, 1, 2)
        av, bv = ab[:, :C], ab[:, C:]
        if kw.get("mask") is not None:
            av = av * host(kw["mask"]).reshape(B, 1, Sn, Sn)
        return av, bv, gout

    def rel(got, ref):
        got = got.reshape(ref.shape) if got.numel() == ref.numel() else got[..., :ref.shape[-1]].reshape(ref.shape)
        return float(torch.sqrt(((got - ref) ** 2).mean() / (ref ** 2).mean()))

    def gfold_args(args, kw):
        x, ln_w, ln_b, wpT, wgT, wgo = args[:6]
        K = int(x.shape[-1])
        f = M.t1_gfold_weights(host(wpT).reshape(-1, K).float(), host(wgT).reshape(-1, K).float(),
                               host(wgo).reshape(K, -1).float(), host(ln_w).reshape(-1)[:K].float(),
                               host(ln_b).reshape(-1)[:K].float())
        assert f is not None, "gamma too small to fold"
        up = lambda t, like: ttnn.from_torch(t.reshape(tuple(like.shape)), layout=ttnn.TILE_LAYOUT,  # noqa: E731
                                             device=dev, dtype=like.dtype, memory_config=like.memory_config())
        return (x, ln_w, up(f[3], ln_b), up(f[0], wpT), up(f[1], wgT), up(f[2], wgo)) + tuple(args[6:]), \
            dict(kw, gfold=True)

    seen = {"n": 0, "done": False}

    def sweep(fn, args, kw):
        arms = {"base": (args, kw), "gfold": gfold_args(args, kw)}
        ref = reference(args, kw)
        for name, (aa, kk) in arms.items():
            r = run(fn, aa, kk)
            ttnn.synchronize_device(dev)
            if r is None:
                out["parity"][name] = "declined"
                continue
            got = [host(t) for t in r]
            r = None
            if len(got) == 3:
                out["parity"][name] = dict(a=rel(got[0], ref[0]), b=rel(got[1], ref[1]), g_out=rel(got[2], ref[2]))
            else:
                out["parity"][name] = dict(g_out=rel(got[0], ref[2]))
            if name == "base":
                base_got = got
            else:
                out["parity"]["gfold_vs_base"] = dict(zip(("a", "b", "g_out"),
                                                          (rel(g1, g0.reshape(g1.shape) if g0.numel() == g1.numel()
                                                               else g0) for g1, g0 in zip(got, base_got))))
            got = None
        print(json.dumps(out["parity"]), flush=True)
        flush()
        order = ["base"] + ["gfold", "base"] * a.rounds
        for i, name in enumerate(order):
            aa, kk = arms[name]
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
            if seen["n"] == a.call and not seen["done"]:
                seen["done"] = True
                sweep(fn, args, kw)
            return fn(*args, **kw)
        wrap.__name__ = fn.__name__
        return wrap

    orig = {f: getattr(M, f) for f in ("fused_in_ln", "fused_in_ln_pairs")}
    for f, fn in orig.items():
        setattr(M, f, make(fn))

    work = Path(tempfile.mkdtemp(prefix="bzg-gfold-"))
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
    state.bind_run("bzg-gfold", cfg)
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
