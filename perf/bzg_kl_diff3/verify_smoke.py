#!/usr/bin/env python3
"""Quick end-to-end B=8 cfcb_512 smoke + cross-chip digest + multi-size hardware smoke for bzg-kl-diff3."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "perf", ROOT / "perf" / "other512", ROOT / "scripts" / "gpu_vs_tt"):
    sys.path.insert(0, str(p))


def _digest(tensors) -> str:
    h = hashlib.sha256()
    for t in tensors:
        h.update(t.contiguous().numpy().tobytes())
    return h.hexdigest()[:16]


def run_fold(batch: int) -> int:
    from tt_bio.main import ensure_p300_mesh_descriptor
    ensure_p300_mesh_descriptor()
    import torch
    torch.set_grad_enabled(False)
    import ttnn
    from clocksample import during
    from tt_bio import boltz2 as B2, esmfold2 as _E, dit_ew_f32, sparse_bmm
    import tt_bio.tenstorrent as T
    from tt_bio.main import to_batch
    from tt_bio.worker import _WorkerState, _ensure_local_artifacts
    import tt_baseline
    from fold_ab_multi import patch_boltz2_cfg

    tt_baseline.RECYCLING_STEPS, tt_baseline.SAMPLING_STEPS, tt_baseline.DIFFUSION_SAMPLES = 3, 200, 1
    patch_boltz2_cfg(diffusion_trace=True)
    _E.set_progress(lambda *x, **k: None)
    T.get_device(trace="diffusion")

    fixture = ROOT / "perf" / "size512" / "fixtures" / "cfcb_512.yaml"
    seq = next(l.split(":", 1)[1].strip() for l in fixture.read_text().splitlines() if l.strip().startswith("sequence:"))
    work = Path(tempfile.mkdtemp(prefix="bzg-diff3-smoke-"))
    paths = []
    for i in range(batch):
        k = (i * 37) % len(seq)
        p = work / f"v{i}.yaml"
        p.write_text("version: 1\nsequences:\n  - protein:\n      id: A\n"
                     f"      sequence: {seq[k:] + seq[:k]}\n      msa: empty\n")
        paths.append(p)
    cfg = dict(model="boltz2", fast=False, output_format="cif", recycling_steps=3, sampling_steps=200,
               diffusion_samples=1, seed=0, trace=True, msa_dir=str(work / "msa"), struct_dir=str(work / "out"),
               use_msa_server=False, msa_db_path=None, use_envdb=False, msa_endpoint=None, single_sequence=True,
               msa_server_url=None, msa_pairing_strategy="greedy", msa_server_username=None,
               msa_server_password=None, api_key_value=None, max_msa_seqs=8192,
               write_pae=False, write_pde=False, write_embeddings=False, method=None)
    _ensure_local_artifacts(cfg)
    state = _WorkerState("tenstorrent")
    state.load_model(cfg)
    state.bind_run("bzg-diff3-smoke", cfg)
    state.pfn = lambda *x, **k: None
    model = state.model
    batches = [to_batch(state.prepare(p, method=None, progress=state.pfn)[0], state.torch_device) for p in paths]

    diff_times: list[float] = []
    step_ms: list[float] = []
    orig_sample = B2.AtomDiffusion.sample
    orig_ft = T.DiffusionModule.forward_traced

    def timed_sample(self, *a, **kw):
        ttnn.synchronize_device(T.get_device())
        t0 = time.perf_counter()
        out = orig_sample(self, *a, **kw)
        ttnn.synchronize_device(T.get_device())
        diff_times.append(time.perf_counter() - t0)
        return out

    def timed_ft(self, *a, **kw):
        t0 = time.perf_counter()
        out = orig_ft(self, *a, **kw)
        step_ms.append((time.perf_counter() - t0) * 1000.0)
        return out

    B2.AtomDiffusion.sample = timed_sample
    T.DiffusionModule.forward_traced = timed_ft

    def run_once():
        torch.manual_seed(0)
        with state._maybe_ref_bf16():
            preds = model.predict_many(batches)
        ttnn.synchronize_device(T.get_device())
        return [t.detach().cpu().float().clone() for p in preds for t in (p.get("coords"), p.get("z")) if t is not None]

    # Cold + warm
    run_once()
    diff_times.clear()
    step_ms.clear()
    dit_ew_f32.STATS[:] = [0, 0]
    sparse_bmm.STATS[:] = [0, 0]

    with during(period=0.5) as clk:
        t0 = time.perf_counter()
        outs = run_once()
        wall = time.perf_counter() - t0

    finite = all(bool(torch.isfinite(t).all()) for t in outs)
    assert finite, "Non-finite output!"
    res = dict(
        B=batch,
        chip=os.environ.get("TT_VISIBLE_DEVICES"),
        wall_s=round(wall, 4),
        s_fold=round(wall / batch, 4),
        diff_s_fold=round(diff_times[-1] / batch, 4) if diff_times else None,
        step_ms_med=round(statistics.median(step_ms[1:]), 3) if len(step_ms) > 1 else None,
        step_ms_min=round(min(step_ms[1:]), 3) if len(step_ms) > 1 else None,
        digest=_digest(outs),
        finite=finite,
        dit_ew_stats=list(dit_ew_f32.STATS),
        sparse_bmm_stats=list(sparse_bmm.STATS),
        aiclk=clk.summary(),
        loadavg=round(os.getloadavg()[0], 2),
    )
    print("SMOKE_FOLD", json.dumps(res), flush=True)
    return 0


def run_sizes() -> int:
    import torch
    torch.set_grad_enabled(False)
    import ttnn
    import tt_bio.tenstorrent as T
    from tt_bio import dit_ew_f32, sparse_bmm

    dev = T.get_device()
    ckc = ttnn.types.BlackholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
        fp32_dest_acc_en=True, packer_l1_acc=True,
    )
    for B in (1, 8):
        for S in (256, 384, 512, 768, 1024):
            g = torch.Generator().manual_seed(B * 10000 + S)
            # 1) dit_ew_f32 all 4 modes at token & atom dimensions
            mc = ttnn.L1_MEMORY_CONFIG if (B * S <= 4096) else ttnn.DRAM_MEMORY_CONFIG
            a = torch.randn(B, S, 1536, generator=g, dtype=torch.bfloat16)
            b = torch.randn(B, S, 1536, generator=g, dtype=torch.bfloat16)
            gt = torch.randn(B, S, 1536, generator=g, dtype=torch.bfloat16)
            ta = ttnn.from_torch(a, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev, memory_config=mc)
            tb = ttnn.from_torch(b, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev, memory_config=mc)
            tg = ttnn.from_torch(gt, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev, memory_config=mc)
            out = dit_ew_f32.swiglu3_inplace(ta, tb, tg)
            assert out is not None
            pt = ttnn.to_torch(ta)
            ref = (a.double() * b.double() * gt.double() * torch.sigmoid(gt.double())).float().bfloat16()
            pct = round(100.0 * float((pt == ref).float().mean()), 3)
            assert pct > 99.5, f"swiglu3 pct={pct} at B={B} S={S}"
            for t in (ta, tb, tg): ttnn.deallocate(t)

            # 2) sparse_bmm a2t + t2a (both W_B=B and W_B=1 broadcast when B>1)
            N = S * 8  # realistic 8 atoms/token, multiple of 32
            w_pt = torch.zeros(B, N, S, dtype=torch.bfloat16)
            for bi in range(B):
                for ti in range(S):
                    w_pt[bi, ti * 8:(ti + 1) * 8, ti] = 1.0
            wn_t = (w_pt.float() / (w_pt.float().sum(dim=1, keepdim=True) + 1e-6)).transpose(1, 2).contiguous().bfloat16()
            x_a = torch.randn(B, N, 768, generator=g, dtype=torch.bfloat16)
            x_t = torch.randn(B, S, 128, generator=g, dtype=torch.bfloat16)

            st_a, ks_a = sparse_bmm.build_window_meta(wn_t, dev)
            st_t, ks_t = sparse_bmm.build_window_meta(w_pt, dev)
            wnt_tt = ttnn.from_torch(wn_t, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev)
            w_tt = ttnn.from_torch(w_pt, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev)
            xa_tt = ttnn.from_torch(x_a, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev)
            xt_tt = ttnn.from_torch(x_t, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev)

            oa = sparse_bmm.sparse_bmm(wnt_tt, xa_tt, st_a, ks_a, ckc)
            ot = sparse_bmm.sparse_bmm(w_tt, xt_tt, st_t, ks_t, ckc)
            assert oa is not None and ot is not None
            oa_pt, ot_pt = ttnn.to_torch(oa), ttnn.to_torch(ot)
            ra64 = torch.bmm(wn_t.double(), x_a.double())
            rt64 = torch.bmm(w_pt.double(), x_t.double())
            rel_a = round(float((oa_pt.double() - ra64).norm() / (ra64.norm() + 1e-12)), 6)
            rel_t = round(float((ot_pt.double() - rt64).norm() / (rt64.norm() + 1e-12)), 6)
            assert rel_a < 0.005 and rel_t < 0.001, f"sparse_bmm err at B={B} S={S}: {rel_a} {rel_t}"
            for t in (st_a, st_t, wnt_tt, w_tt, xa_tt, xt_tt, oa, ot): ttnn.deallocate(t)

            # Test W_B=1 broadcast at B=8
            if B > 1 and S == 512:
                st_b1, ks_b1 = sparse_bmm.build_window_meta(w_pt[:1], dev)
                w1_tt = ttnn.from_torch(w_pt[:1], layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev)
                xt_tt = ttnn.from_torch(x_t, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev)
                ot1 = sparse_bmm.sparse_bmm(w1_tt, xt_tt, st_b1, ks_b1, ckc)
                ot1_pt = ttnn.to_torch(ot1)
                assert torch.equal(ot1_pt, torch.bmm(w_pt[:1].expand(B, -1, -1).float(), x_t.float()).bfloat16())
                for t in (st_b1, w1_tt, xt_tt, ot1): ttnn.deallocate(t)

            print(json.dumps(dict(B=B, S=S, N=N, sw3_pct=pct, ks_a=ks_a, ks_t=ks_t, rel_a=rel_a, rel_t=rel_t)), flush=True)
    print("ALL_SIZES_PASS", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["fold", "sizes"])
    ap.add_argument("--batch", type=int, default=8)
    args = ap.parse_args()
    if args.mode == "fold":
        return run_fold(args.batch)
    return run_sizes()


if __name__ == "__main__":
    raise SystemExit(main())
