#!/usr/bin/env python3
"""Pinpoint the exact op inside token_transformer where B=16 diverges from B=8 and B=12."""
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
for p in (ROOT, ROOT / "perf", ROOT / "perf" / "other512", ROOT / "scripts" / "gpu_vs_tt"):
    sys.path.insert(0, str(p))

FIXTURE = ROOT / "perf" / "size512" / "fixtures" / "cfcb_512.yaml"


def _sequence(path: Path) -> str:
    for line in path.read_text().splitlines():
        if line.strip().startswith("sequence:"):
            return line.split(":", 1)[1].strip()
    raise ValueError(f"no sequence in {path}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    import torch
    torch.set_grad_enabled(False)
    torch.set_num_threads(2)
    import ttnn
    from tt_bio import esmfold2 as _E
    import tt_bio.tenstorrent as T
    from tt_bio.main import to_batch
    from tt_bio.worker import _WorkerState, _ensure_local_artifacts
    import tt_baseline
    from fold_ab_multi import patch_boltz2_cfg

    tt_baseline.RECYCLING_STEPS = 3
    tt_baseline.SAMPLING_STEPS = 200
    tt_baseline.DIFFUSION_SAMPLES = 1
    patch_boltz2_cfg(diffusion_trace=False)
    _E.set_progress(lambda *x, **k: None)
    dev = T.get_device(trace=None)

    work = Path(tempfile.mkdtemp(prefix="bzg-b16-l0-"))
    seq = _sequence(FIXTURE)
    paths = []
    for i in range(16):
        k = (i * 37) % len(seq)
        p = work / f"v{i}.yaml"
        p.write_text(
            "version: 1\nsequences:\n  - protein:\n      id: A\n"
            f"      sequence: {seq[k:] + seq[:k]}\n      msa: empty\n"
        )
        paths.append(p)

    cfg = dict(
        model="boltz2", fast=False, output_format="cif", recycling_steps=3, sampling_steps=200,
        diffusion_samples=1, seed=0, trace=False, msa_dir=str(work / "msa"), struct_dir=str(work / "out"),
        use_msa_server=False, msa_db_path=None, use_envdb=False, msa_endpoint=None, single_sequence=True,
        msa_server_url=None, msa_pairing_strategy="greedy", msa_server_username=None,
        msa_server_password=None, api_key_value=None, max_msa_seqs=8192,
        write_pae=False, write_pde=False, write_embeddings=False, method=None,
    )
    _ensure_local_artifacts(cfg)
    state = _WorkerState("tenstorrent")
    state.load_model(cfg)
    state.bind_run("bzg-b16-l0", cfg)
    state.pfn = lambda *x, **k: None
    model = state.model
    batches = [to_batch(state.prepare(p, method=None, progress=state.pfn)[0], state.torch_device) for p in paths]

    kws = []
    with T.levers(model._levers), state._maybe_ref_bf16():
        for i in range(16):
            gen = model._fold_steps(batches[i], 3, 200, 1, None, False)
            kws.append(next(gen))
            gen.close()

    def _stack_keep(parts):
        if not isinstance(parts[0], ttnn.Tensor):
            return torch.cat(parts, dim=0)
        return ttnn.concat(parts, dim=0)

    keys = kws[0]["diffusion_conditioning"]["to_keys"]
    n_atoms = int(kws[0]["atom_mask"].shape[1])
    g_cpu = torch.Generator(device="cpu").manual_seed(1234)
    r_full = torch.randn((16, n_atoms, 3), generator=g_cpu, dtype=torch.float32) * 10.0

    dm = model.structure_module.score_model.module
    tt = dm.token_transformer
    l0 = tt.layers[0]
    taps: dict[int, dict[str, torch.Tensor]] = {}
    cur_B = [None]

    def grab(name, t):
        b = cur_B[0]
        if b is None or name in taps[b]:
            return
        taps[b][name] = ttnn.to_torch(t).detach().float().cpu()[:8].clone()

    orig_tt_call = T.DiffusionTransformer.__call__
    orig_l0_call = T.DiffusionTransformerLayer.__call__
    orig_adaln = T.AdaLN.__call__
    orig_apb = T.AttentionPairBias.__call__
    orig_qkvf = l0.attn_pair_bias._qkvf
    orig_gate_out = l0.attn_pair_bias._gate_out
    orig_trans = T.ConditionedTransitionBlock.__call__

    def w_tt_call(self, a, s, z, *args, **kwargs):
        if self is tt:
            grab("tt_in_a", a)
            grab("tt_in_s", s)
            z0 = z[0] if isinstance(z, (list, tuple)) else z
            if isinstance(z0, ttnn.Tensor):
                grab("tt_in_z0", z0)
        out = orig_tt_call(self, a, s, z, *args, **kwargs)
        if self is tt:
            grab("tt_out", out)
        return out

    def w_l0_call(self, a, s, z, keys_indexing=None, large_seq_len=False, cond=None):
        if self is l0:
            grab("l0_in_a", a)
            if cond is not None:
                t_attn = cond[0]
                if t_attn is not None and isinstance(t_attn[0], T._ColWin):
                    sc_t = t_attn[0].cut()
                    sh_t = t_attn[1].cut()
                    grab("l0_cond_sc", sc_t)
                    grab("l0_cond_sh", sh_t)
                    ttnn.deallocate(sc_t)
                    ttnn.deallocate(sh_t)
                s_o_pre = cond[1]
                if isinstance(s_o_pre, T._ColWin):
                    so_t = s_o_pre.cut()
                    grab("l0_cond_so", so_t)
                    ttnn.deallocate(so_t)
        out = orig_l0_call(self, a, s, z, keys_indexing=keys_indexing, large_seq_len=large_seq_len, cond=cond)
        if self is l0:
            grab("l0_out", out)
        return out

    def w_adaln(self, a, s, large_seq_len=False, s_terms=None, dtype=None):
        out = orig_adaln(self, a, s, large_seq_len=large_seq_len, s_terms=s_terms, dtype=dtype)
        if self is l0.adaln:
            grab("l0_adaln_out", out)
        elif self is l0.transition.adaln:
            grab("l0_trans_adaln_out", out)
        return out

    def w_qkvf(qkv, z, seq, bias_precomputed, seq_mask, gate=None, qkvg=False):
        grab("l0_qkv_in", qkv)
        res = orig_qkvf(qkv, z, seq, bias_precomputed, seq_mask, gate=gate, qkvg=qkvg)
        if res is not None:
            grab("l0_qkvf_out", res[0])
        return res

    def w_gate_out(s, o, cat_w, gres=None, g=None, gated=False):
        out = orig_gate_out(s, o, cat_w, gres=gres, g=g, gated=gated)
        grab("l0_gate_out", out)
        return out

    def w_apb(self, *args, **kwargs):
        out = orig_apb(self, *args, **kwargs)
        if self is l0.attn_pair_bias:
            grab("l0_apb_out", out)
        return out

    def w_trans(self, *args, **kwargs):
        out = orig_trans(self, *args, **kwargs)
        if self is l0.transition:
            grab("l0_trans_out", out)
        return out

    T.DiffusionTransformer.__call__ = w_tt_call
    T.DiffusionTransformerLayer.__call__ = w_l0_call
    T.AdaLN.__call__ = w_adaln
    l0.attn_pair_bias._qkvf = w_qkvf
    l0.attn_pair_bias._gate_out = w_gate_out
    T.AttentionPairBias.__call__ = w_apb
    T.ConditionedTransitionBlock.__call__ = w_trans

    try:
        with T.levers(model._levers), state._maybe_ref_bf16():
            for B in (8, 12, 16):
                taps[B] = {}
                cur_B[0] = B
                sub_kws = kws[:B]
                conds = [k["diffusion_conditioning"] for k in sub_kws]
                dc = dict(
                    to_keys=keys,
                    **{n: _stack_keep([c[n] for c in conds])
                       for n in ("q", "c", "atom_enc_bias", "atom_dec_bias", "token_trans_bias")},
                )
                feats_b = {n: _stack_keep([k["feats"][n] for k in sub_kws]) for n in ("atom_pad_mask", "atom_to_token")}
                s_trunk = _stack_keep([k["s_trunk"] for k in sub_kws])
                s_inputs = _stack_keep([k["s_inputs"] for k in sub_kws])
                for m in model.modules():
                    if hasattr(m, "reset_static_cache"):
                        m.reset_static_cache()
                model.structure_module._diffusion_trace = False
                model.structure_module.preconditioned_network_forward(
                    r_full[:B].clone(),
                    120.0,
                    network_condition_kwargs=dict(
                        multiplicity=B,
                        s_trunk=s_trunk,
                        s_inputs=s_inputs,
                        feats=feats_b,
                        diffusion_conditioning=dc,
                    ),
                )
                ttnn.synchronize_device(dev)
                for m in model.modules():
                    if hasattr(m, "reset_static_cache"):
                        m.reset_static_cache()
                for t in (*dc.values(), *feats_b.values(), s_trunk, s_inputs):
                    if isinstance(t, ttnn.Tensor):
                        try:
                            ttnn.deallocate(t)
                        except Exception:
                            pass
    finally:
        T.DiffusionTransformer.__call__ = orig_tt_call
        T.DiffusionTransformerLayer.__call__ = orig_l0_call
        T.AdaLN.__call__ = orig_adaln
        T.AttentionPairBias.__call__ = orig_apb
        T.ConditionedTransitionBlock.__call__ = orig_trans

    report = {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "ops": {}}
    for name in list(taps[8].keys()):
        t8 = taps[8][name]
        entry = {"shape8": list(t8.shape)}
        for B in (12, 16):
            if name not in taps[B]:
                continue
            tb = taps[B][name]
            d = (tb - t8).abs()
            entry[f"B{B}_vs_B8"] = {
                "equal": bool(torch.equal(tb, t8)),
                "max_abs": round(float(d.max().item()), 6),
                "mean_abs": round(float(d.mean().item()), 6),
                "frac_nonzero": round(int((d > 0).sum().item()) / int(d.numel()), 6),
            }
        report["ops"][name] = entry
        print(f"  [{name}] {entry}", flush=True)

    out_path.write_text(json.dumps(report, indent=1) + "\n")
    print("DONE", out_path, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
