#!/usr/bin/env python3
"""Price remaining B=8 token-DiT levers inside the REAL captured trace at 160 W.

Measures pure 200-step trace replay (clocked by SubprocessSampler at 20 Hz) for:
  1. base:            shipped main + PR #82
  2. gran4:           dit_ew_f32.DEFAULT_GRAN = 4 (bit-exact check too)
  3. no_cond_sig:     timing-only skip of the 48 dit_ew_f32.sigmoid_inplace calls in cond_l1
                      -> EXACT trace ceiling of consumer-side sigmoid in addcmul_at + mm_gres
  4. cond_w8:         _cond_weights_cat uploaded as bfloat8_b instead of bfloat16
  5. cond_w8_nosig:   cond_w8 + no_cond_sig
  6. cond_w8_lofi:    cond_w8 + _cond_ckc at LoFi
  7. no_addcmul:      timing-only skip of addcmul_at -> ceiling of fused LN + addcmul_at
  8. no_sig_no_add:   no_cond_sig + no_addcmul
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "gpu_vs_tt"))
sys.path.insert(0, str(REPO / "perf"))
sys.path.insert(0, str(REPO / "perf" / "other512"))
sys.path.insert(0, str(REPO / "perf" / "bzg_census82"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    torch.set_grad_enabled(False)
    torch.set_num_threads(2)

    import ttnn
    from lanes_bubble import SubprocessSampler
    import tt_baseline as B
    import tt_bio.tenstorrent as T
    import tt_bio.dit_ew_f32 as ew
    import tt_bio.addcmul_at as addcmul_mod
    from fold_ab_multi import patch_boltz2_cfg
    from tt_bio.main import _resolve_recycling_steps, _resolve_sampling_steps, to_batch
    from tt_bio.runtime import seed_everything, umd_index_to_dev_node

    chip = int(os.environ["TT_VISIBLE_DEVICES"])
    dev_node = umd_index_to_dev_node()[chip]
    B.SAMPLING_STEPS = _resolve_sampling_steps(None, "boltz2")
    B.RECYCLING_STEPS = _resolve_recycling_steps(None, "boltz2")
    B.DIFFUSION_SAMPLES = 1
    patch_boltz2_cfg(diffusion_trace=True)

    fixdir = REPO / "perf" / "size512" / "fixtures"
    tgt, a3m = fixdir / "cfcb_512.yaml", fixdir / "cfcb_512.a3m"
    work = Path(a.out).parent / f"_work_dit82_c{chip}"
    work.mkdir(parents=True, exist_ok=True)
    _one, meta, state = B.build_fold("boltz2", work / "msa", tgt, a3m)[:3]
    cfg = meta["job_cfg"]
    feats, _ = state.prepare(tgt, method=cfg.get("method"), progress=state.pfn)
    batch = to_batch(feats, state.torch_device)
    batches = [batch] * a.batch

    # Run one real B=8 fold up to diffusion conditioning to capture real inputs
    sm = state.model.structure_module
    dm = sm.score_model
    dt_mod = dm.module.token_transformer  # DiffusionTransformer (token level)

    class _GotCond(Exception):
        pass

    # Intercept sample() to grab real conditioning args WITHOUT deallocating device bias_token!
    captured = {}
    orig_sample = sm.sample

    def grab_sample(*args, **kw):
        captured["kw"] = kw
        captured["cond"] = sm._device_conditioning(kw)
        raise _GotCond()

    sm.sample = grab_sample
    seed_everything(cfg["seed"])
    try:
        with torch.no_grad(), state._maybe_ref_bf16():
            _ = state.model.predict_many(batches)
    except _GotCond:
        pass
    finally:
        sm.sample = orig_sample

    kw = captured["kw"]
    cond = captured["cond"]
    am = kw["atom_mask"]
    shape = (*am.shape, 3)
    torch.manual_seed(42)
    r0 = torch.randn(shape) * 10.0
    t0_val = torch.full((a.batch,), 1.5)
    # Keep a CPU backup of bias_token if it's a ttnn.Tensor because _stage_token_bias
    # calls bias_token.deallocate(force=True) inside _populate_diffusion_cache!
    bt_raw = cond.get("bias_token")
    bt_cpu = torch.Tensor(ttnn.to_torch(bt_raw)).to(torch.bfloat16).clone() if isinstance(bt_raw, ttnn.Tensor) else None
    bt_shape = tuple(bt_raw.shape) if isinstance(bt_raw, ttnn.Tensor) else None
    bt_layout = bt_raw.layout if isinstance(bt_raw, ttnn.Tensor) else None
    bt_dtype = bt_raw.dtype if isinstance(bt_raw, ttnn.Tensor) else None
    if bt_raw is not None and isinstance(bt_raw, ttnn.Tensor):
        bt_raw.deallocate(force=True)

    # Helper to time one arm's captured trace replay + check output tensor
    orig_sig_inplace = ew.sigmoid_inplace
    orig_addcmul = T._addcmul_at
    orig_cond_wcat = T.DiffusionTransformer._cond_weights_cat
    orig_cond_ckc = T.DiffusionTransformer._cond_ckc

    def run_arm(name: str, skip_sig=False, gran=1, cond_w8=False, cond_lofi=False, skip_addcmul=False):
        dm.reset_static_cache()
        dt_mod._cond_cache.clear()
        ew.DEFAULT_GRAN = gran
        if skip_sig:
            ew.sigmoid_inplace = lambda x, **k: x
        else:
            ew.sigmoid_inplace = orig_sig_inplace

        if skip_addcmul:
            # Return y (LN output) directly in same memory config
            def fake_addcmul(x, y, z, width, **k):
                return ttnn.clone(y, memory_config=k.get("memory_config", y.memory_config()))
            T._addcmul_at = fake_addcmul
        else:
            T._addcmul_at = orig_addcmul

        if cond_w8:
            def wcat_b8(self):
                if "wc" not in self._cond_cache:
                    up = lambda t, dt: ttnn.from_torch(t, layout=ttnn.TILE_LAYOUT, device=self.device, dtype=dt)
                    parts = []
                    for layer in self.layers:
                        (sw0, sb0, bw0), (sw1, sb1, bw1) = (ad.folded_weights()
                                                            for ad in (layer.adaln, layer.transition.adaln))
                        ow, ob = zip(*((ws[f"{k}.weight"].t(), ws[f"{k}.bias"]) for ws, k in (
                            (layer.weights, "output_projection_linear"), (layer.transition.weights, "output_projection.0"))))
                        parts.append((
                            up(torch.cat((sw0, sw1), -1), ttnn.bfloat8_b),
                            up(torch.cat((sb0, sb1), -1), ttnn.bfloat16),
                            up(torch.cat((bw0, bw1), -1), ttnn.bfloat8_b),
                            up(torch.cat(ow, -1), ttnn.bfloat8_b),
                            up(torch.cat(ob, -1), ttnn.bfloat16),
                        ))
                    self._cond_cache["wc"] = parts
                return self._cond_cache["wc"]
            T.DiffusionTransformer._cond_weights_cat = wcat_b8
        else:
            T.DiffusionTransformer._cond_weights_cat = orig_cond_wcat

        if cond_lofi:
            def ckc_lofi(self):
                ckc = self.compute_kernel_config
                return type(ckc)(math_fidelity=ttnn.MathFidelity.LoFi, math_approx_mode=ckc.math_approx_mode,
                                 fp32_dest_acc_en=ckc.fp32_dest_acc_en, packer_l1_acc=ckc.packer_l1_acc)
            T.DiffusionTransformer._cond_ckc = ckc_lofi
        else:
            T.DiffusionTransformer._cond_ckc = orig_cond_ckc

        try:
            with T.lever_scope(state.model._levers):
                arm_cond = dict(cond)
                if bt_cpu is not None:
                    arm_cond["bias_token"] = ttnn.from_torch(
                        bt_cpu, dtype=bt_dtype, layout=bt_layout, device=dm.tt_device,
                    )
                # Capture and run one step to verify output
                out_t = dm.forward_traced(r0, t0_val, **arm_cond)
                tr = dm._diff_trace
                tid = tr["tid"]
                dev = dm.tt_device
                # Warmup 10 replays
                for _ in range(10):
                    ttnn.execute_trace(dev, tid, cq_id=0, blocking=False)
                ttnn.synchronize_device(dev)
                with SubprocessSampler(dev_node, hz=20.0) as smp:
                    t_a = time.perf_counter()
                    for _ in range(a.steps):
                        ttnn.execute_trace(dev, tid, cq_id=0, blocking=False)
                    ttnn.synchronize_device(dev)
                    t_b = time.perf_counter()
                st = smp.summary()
                ms_step = (t_b - t_a) * 1e3 / a.steps
                s_fold = ms_step * 200.0 / a.batch / 1e3
                return dict(
                    arm=name, ms_step=round(ms_step, 3), s_fold=round(s_fold, 4),
                    aiclk=st.get("aiclk_med"), W=st.get("W_mean"),
                    T_max=st.get("T_max"),
                ), out_t.clone()
        finally:
            ew.DEFAULT_GRAN = 1
            ew.sigmoid_inplace = orig_sig_inplace
            T._addcmul_at = orig_addcmul
            T.DiffusionTransformer._cond_weights_cat = orig_cond_wcat
            T.DiffusionTransformer._cond_ckc = orig_cond_ckc

    arm_specs = [
        ("base", dict()),
        ("gran4", dict(gran=4)),
        ("no_cond_sig", dict(skip_sig=True)),
        ("cond_w8", dict(cond_w8=True)),
        ("cond_w8_nosig", dict(cond_w8=True, skip_sig=True)),
        ("cond_w8_lofi", dict(cond_w8=True, cond_lofi=True)),
        ("no_addcmul", dict(skip_addcmul=True)),
        ("no_sig_no_add", dict(skip_sig=True, skip_addcmul=True)),
    ]

    ref_out = None
    parity = {}
    rows = []
    for r in range(a.rounds):
        order = arm_specs if r % 2 == 0 else list(reversed(arm_specs))
        for nm, kw_arm in order:
            res, out_t = run_arm(nm, **kw_arm)
            res["round"] = r
            rows.append(res)
            if nm == "base" and ref_out is None:
                ref_out = out_t
            if r == 0 and ref_out is not None and nm in ("gran4", "cond_w8", "cond_w8_lofi"):
                diff = (out_t - ref_out).float()
                parity[nm] = dict(
                    bit_exact=bool(torch.equal(out_t, ref_out)),
                    max_abs=float(diff.abs().max()),
                    rel_l2=float(diff.norm() / (ref_out.float().norm() + 1e-12)),
                )
            print(f"[r{r} {nm:16s}] {res['ms_step']:6.3f} ms/st ({res['s_fold']:.4f} s/f) "
                  f"clk={res['aiclk']} W={res['W']}", flush=True)

    summary = {}
    base_ms = statistics.median(x["ms_step"] for x in rows if x["arm"] == "base")
    for nm, _ in arm_specs:
        sub = [x for x in rows if x["arm"] == nm]
        med_ms = statistics.median(x["ms_step"] for x in sub)
        summary[nm] = dict(
            ms_step=round(med_ms, 3),
            delta_ms=round(med_ms - base_ms, 3),
            delta_s_fold=round((med_ms - base_ms) * 200.0 / a.batch / 1e3, 4),
            aiclk=round(statistics.median(x["aiclk"] for x in sub if x["aiclk"]), 1),
            W=round(statistics.median(x["W"] for x in sub if x["W"]), 1),
        )
    out = dict(chip=chip, batch=a.batch, steps=a.steps, summary=summary, parity=parity, rows=rows)
    Path(a.out).write_text(json.dumps(out, indent=2) + "\n")
    print("SUMMARY", json.dumps(summary, indent=2), flush=True)
    print("PARITY", json.dumps(parity, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
