#!/usr/bin/env python3
"""Fresh B=8 Boltz-2 diffusion per-op census on origin/wk/bzg-diff2-conf (PR #63) for bzg-kl-diff3.

Measures:
  1. Served traced B=8 rollout (`AtomDiffusion.sample`, per-step `forward_traced`, host-between-steps, AICLK).
  2. Untraced per-op synced timings across 4 steps (steps 3..6), with:
     - fine-grained regions (`atom_enc_wrap`, `atom_enc_dit`, `sampler_cond`, `sampler_s_to_a`,
       `token_dit_cond`, `token_dit_layer`, `atom_dec_wrap`, `atom_dec_dit`, `step_other`),
     - two-level tt_bio call site (kernel module + caller in tenstorrent.py),
     - exact DRAM bytes (padded tile shapes of DRAM inputs + DRAM outputs) and FLOPs,
     - Blackhole p150a roof (`435.2 GB/s` DRAM, `100.6 TFLOP/s` HiFi4 BF16) and gap-to-roof ranking.
"""
from __future__ import annotations

import argparse
import collections
import inspect
import json
import math
import os
import socket
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
for p in (ROOT, ROOT / "perf", ROOT / "perf" / "other512", ROOT / "scripts" / "gpu_vs_tt"):
    sys.path.insert(0, str(p))

FIXTURE = ROOT / "perf" / "size512" / "fixtures" / "cfcb_512.yaml"
SKIP = {
    "synchronize_device", "deallocate", "to_torch", "from_torch", "get_device_tensors",
    "begin_trace_capture", "end_trace_capture", "execute_trace", "release_trace",
    "copy_host_to_device_tensor", "is_tensor_storage_on_device", "allocate_tensor_on_device",
}
DT_BYTES = {
    "BFLOAT16": 2.0, "FLOAT32": 4.0, "BFLOAT8_B": 1.0625, "BFLOAT4_B": 0.5625,
    "UINT32": 4.0, "INT32": 4.0, "UINT16": 2.0, "UINT8": 1.0,
}
BH_DRAM_GBPS = 435.2
BH_HIFI4_TFLOPS = 100.6


def _sequence(path: Path) -> str:
    for line in path.read_text().splitlines():
        if line.strip().startswith("sequence:"):
            return line.split(":", 1)[1].strip()
    raise ValueError(f"no sequence in {path}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--op-steps", default="3,4,5,6")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    op_steps = {int(x) for x in a.op_steps.split(",")}
    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    from tt_bio.main import ensure_p300_mesh_descriptor
    ensure_p300_mesh_descriptor()
    import torch
    torch.set_grad_enabled(False)
    import ttnn
    from clocksample import during
    from tt_bio import boltz2 as B2, esmfold2 as _E
    import tt_bio.tenstorrent as T
    from tt_bio.main import to_batch
    from tt_bio.worker import _WorkerState, _ensure_local_artifacts
    import tt_baseline
    from fold_ab_multi import patch_boltz2_cfg

    tt_baseline.RECYCLING_STEPS, tt_baseline.SAMPLING_STEPS, tt_baseline.DIFFUSION_SAMPLES = 3, 200, 1
    patch_boltz2_cfg(diffusion_trace=True)
    _E.set_progress(lambda *x, **k: None)
    dev = T.get_device(trace="diffusion")
    _sync = ttnn.synchronize_device

    def sync():
        _sync(dev)

    work = Path(tempfile.mkdtemp(prefix="bzg-diff3-census-"))
    seq = _sequence(FIXTURE)
    paths = []
    for i in range(a.batch):
        k = (i * 37) % len(seq)
        p = work / f"v{i}.yaml"
        p.write_text(
            "version: 1\nsequences:\n  - protein:\n      id: A\n"
            f"      sequence: {seq[k:] + seq[:k]}\n      msa: empty\n"
        )
        paths.append(p)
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
    state.bind_run("bzg-diff3-census", cfg)
    state.pfn = lambda *x, **k: None
    model = state.model
    batches = [to_batch(state.prepare(p, method=None, progress=state.pfn)[0], state.torch_device) for p in paths]
    ad = next(m for m in model.modules() if isinstance(m, B2.AtomDiffusion))

    def run():
        torch.manual_seed(0)
        with state._maybe_ref_bf16():
            return model.predict_many(batches)

    out = dict(
        machine=socket.gethostname(),
        visible=os.environ.get("TT_VISIBLE_DEVICES"),
        B=a.batch,
        git=subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                           capture_output=True, text=True).stdout.strip(),
        omp=os.environ.get("OMP_NUM_THREADS"),
        tokens=int(batches[0]["token_pad_mask"].shape[-1]),
        atoms=int(batches[0]["atom_pad_mask"].shape[-1]),
        started=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    )
    flush = lambda: out_path.write_text(json.dumps(out, indent=1) + "\n")

    # 1 cold + 1 warm
    t0 = time.perf_counter(); run(); out["cold_s"] = round(time.perf_counter() - t0, 3)
    t0 = time.perf_counter(); run(); out["warm_s"] = round(time.perf_counter() - t0, 3)
    flush()

    # ---- Arm 1: traced rollout steps at B=8
    _sample, _ft = B2.AtomDiffusion.sample, T.DiffusionModule.forward_traced
    _pop = T.DiffusionModule._populate_diffusion_cache
    rec = {"sample": [], "step": [], "pop": []}

    def sample_w(self, *args, **kw):
        sync(); t0 = time.perf_counter()
        try:
            return _sample(self, *args, **kw)
        finally:
            sync(); rec["sample"].append(time.perf_counter() - t0)

    def ft_w(self, *args, **kw):
        t0 = time.perf_counter()
        try:
            return _ft(self, *args, **kw)
        finally:
            rec["step"].append(time.perf_counter() - t0)

    def pop_w(self, *args, **kw):
        t0 = time.perf_counter()
        try:
            return _pop(self, *args, **kw)
        finally:
            rec["pop"].append(time.perf_counter() - t0)

    B2.AtomDiffusion.sample = sample_w
    T.DiffusionModule.forward_traced = ft_w
    T.DiffusionModule._populate_diffusion_cache = pop_w
    try:
        with during(period=0.5) as clk:
            t0 = time.perf_counter(); run(); wall = time.perf_counter() - t0
        st = rec["step"][1:]
        out["traced_B8"] = dict(
            wall_s=round(wall, 3),
            s_per_fold=round(wall / a.batch, 4),
            sample_s=round(sum(rec["sample"]), 4),
            diff_s_per_fold=round(sum(rec["sample"]) / a.batch, 4),
            n_steps=len(rec["step"]),
            step0_ms=round(1e3 * rec["step"][0], 3),
            pop_step0_ms=round(1e3 * rec["pop"][0], 3) if rec["pop"] else None,
            pop_rest_ms_sum=round(1e3 * sum(rec["pop"][1:]), 3) if len(rec["pop"]) > 1 else 0.0,
            step_ms_median=round(1e3 * statistics.median(st), 3),
            step_ms_min=round(1e3 * min(st), 3),
            step_ms_sum=round(1e3 * sum(rec["step"]), 1),
            host_between_steps_s=round(sum(rec["sample"]) - sum(rec["step"]), 4),
            aiclk=clk.summary(),
            clock_line=clk.line(),
            loadavg=round(os.getloadavg()[0], 2),
        )
        print("TRACED_B8", json.dumps(out["traced_B8"]), flush=True)
        flush()
    finally:
        B2.AtomDiffusion.sample = _sample
        T.DiffusionModule.forward_traced = _ft
        T.DiffusionModule._populate_diffusion_cache = _pop

    # ---- Arm 2: untraced per-op synced census at B=8
    reg = {"step": 0, "on": False, "inner": False, "atom_phase": "enc"}
    regstack: list[str] = []

    def wrap_region(name, owner, meth):
        orig = getattr(owner, meth)

        def w(self, *args, **kw):
            nm = name(self) if callable(name) else name
            regstack.append(nm)
            try:
                return orig(self, *args, **kw)
            finally:
                regstack.pop()
        setattr(owner, meth, w)
        return owner, meth, orig

    # Distinguish encoder vs decoder DiffusionTransformer instances on the Diffusion module
    diff_mod = next(m for m in model.modules() if isinstance(m, T.DiffusionModule)).module
    enc_tf = diff_mod.encoder
    dec_tf = diff_mod.decoder

    def _tf_region(self):
        if self is enc_tf:
            return "atom_enc_dit"
        if self is dec_tf:
            return "atom_dec_dit"
        return "token_dit_cond"

    def _layer_region(self):
        if self.atom_level:
            return "atom_enc_dit" if regstack and regstack[-1] == "atom_enc_dit" else "atom_dec_dit"
        return "token_dit_layer"

    regions = [
        wrap_region(_tf_region, T.DiffusionTransformer, "__call__"),
        wrap_region(_layer_region, T.DiffusionTransformerLayer, "__call__"),
        wrap_region("sampler_cond", T.Diffusion, "_conditioning"),
        wrap_region("sampler_s_to_a", T.Diffusion, "_s_to_a"),
    ]

    _step_orig = T.Diffusion.__call__

    def _step_gated(self, *args, **kw):
        reg["step"] += 1
        reg["on"] = reg["step"] in op_steps
        regstack.append("step_wrap")
        try:
            return _step_orig(self, *args, **kw)
        finally:
            regstack.pop()
            reg["on"] = False

    def tinfo(v):
        try:
            shp = tuple(int(x) for x in v.shape)
            pshp = tuple(int(x) for x in v.padded_shape)
            dt = str(v.dtype).split(".")[-1]
            buf = str(v.memory_config().buffer_type).split(".")[-1]
            lay = str(v.layout).split(".")[-1]
            return shp, pshp, dt, buf, lay
        except Exception:
            return None

    def tensors(x):
        if isinstance(x, ttnn.Tensor):
            yield x
        elif isinstance(x, (list, tuple)):
            for y in x:
                yield from tensors(y)

    def dram_bytes(info):
        shp, pshp, dt, buf, lay = info
        if buf != "DRAM":
            return 0
        return int(math.prod(pshp) * DT_BYTES.get(dt, 2.0))

    def est_flops(name, site, ins, outs):
        try:
            if name in ("matmul", "linear") and len(ins) >= 2:
                sa, sb = ins[0][0], ins[1][0]
                return 2 * math.prod(sa[:-1]) * sa[-1] * sb[-1]
            if "mm_gres" in site and len(ins) >= 2:
                sa, sb = ins[0][0], ins[1][0]
                return 2 * math.prod(sa[:-1]) * sa[-1] * sb[-1]
            if "sdpa_generic" in site and len(ins) >= 2:
                # fused qkv: ins[0] = qkv [B, S, 3*H*D], ins[1] = mask [B, H, Q, K]
                # or separate q, k, v, mask
                mask_s = None
                for info in ins:
                    if len(info[0]) == 4 and info[0][-1] >= 128 and info[0][-2] in (32, 512, 256, 384, 768, 1024):
                        mask_s = info[0]
                if mask_s is not None:
                    # approximate head_dim = 64 for token (16 heads), 32 for atom (4 heads)
                    H_or_BH = mask_s[0] * mask_s[1]
                    Q, K = mask_s[2], mask_s[3]
                    D = 64 if Q >= 128 else 32
                    # Wait: for atom_kvw mask is [B*K, H, 32, 160]
                    return 4 * H_or_BH * Q * K * D
            if "scaled_dot_product_attention" in name and len(ins) >= 3:
                sq, sk = ins[0][0], ins[1][0]
                return 4 * math.prod(sq[:-1]) * sk[-2] * sq[-1]
        except Exception:
            pass
        return 0

    ops = {}

    def owrap(name, fn):
        def w(*args, **kw):
            if not reg["on"] or reg["inner"]:
                return fn(*args, **kw)
            rg = regstack[-1] if regstack else "other"
            f = inspect.currentframe().f_back
            frames = []
            while f is not None:
                fnm = f.f_code.co_filename
                if "/tt_bio/" in fnm:
                    stem = Path(fnm).stem
                    frames.append(f"{stem}.{f.f_code.co_name}:{f.f_lineno}")
                    if stem == "tenstorrent" and len(frames) >= 1:
                        break
                    if len(frames) >= 2:
                        break
                f = f.f_back
            site = " <- ".join(frames) if frames else "?"
            # Tag get_so inside token_dit_layer as token_dit_cond
            if "get_so" in site:
                rg = "token_dit_cond"
            # Capture input info BEFORE op (in-place ops or deallocs)
            sync()
            t0 = time.perf_counter()
            reg["inner"] = True
            try:
                r = fn(*args, **kw)
            finally:
                reg["inner"] = False
            sync()
            dt = time.perf_counter() - t0
            key = f"{rg}|{site}|{name}"
            row = ops.get(key)
            if row is None:
                ins = [i for i in (tinfo(t) for t in tensors(list(args) + list(kw.values()))) if i]
                outs = [i for i in (tinfo(t) for t in tensors(r)) if i]
                db = sum(dram_bytes(i) for i in ins + outs)
                fl = est_flops(name, site, ins, outs)
                row = ops[key] = dict(
                    region=rg, site=site, op=name, s=0.0, n=0,
                    dram_bytes_per_call=db, flops_per_call=fl,
                    ins=[[list(i[0]), i[2], i[3], i[4]] for i in ins],
                    outs=[[list(i[0]), i[2], i[3], i[4]] for i in outs],
                )
            row["s"] += dt
            row["n"] += 1
            return r
        return w

    saved = []

    def wrap_all():
        for mod, pre in ((ttnn, ""), (ttnn.experimental, "experimental."), (ttnn.transformer, "transformer.")):
            for name in dir(mod):
                fn = getattr(mod, name, None)
                if name.startswith("_") or not callable(fn) or isinstance(fn, type) or name in SKIP:
                    continue
                if not (type(fn).__name__ in ("FastOperation", "Operation")
                        or str(getattr(fn, "__module__", "")).startswith("ttnn")):
                    continue
                try:
                    setattr(mod, name, owrap(pre + name, fn))
                    saved.append((mod, name, fn))
                except Exception:
                    pass

    def unwrap_all():
        for mod, name, fn in saved:
            setattr(mod, name, fn)
        saved.clear()

    ad._diffusion_trace = False
    run()  # warm untraced
    wrap_all()
    T.Diffusion.__call__ = _step_gated
    try:
        # Measure op sync floor
        x = ttnn.from_torch(torch.zeros(32, 32, dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=dev)
        fl_t = []
        for _ in range(200):
            sync(); t0 = time.perf_counter(); y = ttnn.add(x, x); sync(); fl_t.append(time.perf_counter() - t0)
            ttnn.deallocate(y)
        ttnn.deallocate(x)
        op_floor_ms = 1e3 * statistics.median(fl_t)

        ops.clear()
        reg["step"] = 0
        with during(period=0.5) as clk:
            t0 = time.perf_counter(); run(); wall = time.perf_counter() - t0

        ns = len(op_steps)
        rows = []
        for r in ops.values():
            calls_step = r["n"] / ns
            synced_ms_step = 1e3 * r["s"] / ns
            dev_ms_step = max(0.0, synced_ms_step - calls_step * op_floor_ms)
            dram_roof_ms_call = (r["dram_bytes_per_call"] / (BH_DRAM_GBPS * 1e9)) * 1e3
            flop_roof_ms_call = (r["flops_per_call"] / (BH_HIFI4_TFLOPS * 1e12)) * 1e3
            roof_ms_call = max(dram_roof_ms_call, flop_roof_ms_call)
            roof_ms_step = roof_ms_call * calls_step
            gap_ms_step = dev_ms_step - roof_ms_step
            limiter = "FLOP" if flop_roof_ms_call > dram_roof_ms_call else ("DRAM" if dram_roof_ms_call > 0 else "L1/LAT")
            r.update(
                calls_per_step=calls_step,
                synced_ms_per_step=round(synced_ms_step, 4),
                device_ms_per_step=round(dev_ms_step, 4),
                device_ms_per_call=round(dev_ms_step / calls_step, 4) if calls_step else 0.0,
                dram_roof_ms_per_step=round(dram_roof_ms_call * calls_step, 4),
                flop_roof_ms_per_step=round(flop_roof_ms_call * calls_step, 4),
                roof_ms_per_step=round(roof_ms_step, 4),
                gap_ms_per_step=round(gap_ms_step, 4),
                gap_s_per_fold=round(gap_ms_step * 200.0 / a.batch / 1000.0, 4),
                limiter=limiter,
                s=round(r["s"], 5),
            )
            rows.append(r)

        rows_by_gap = sorted(rows, key=lambda r: -r["gap_ms_per_step"])
        rows_by_dev = sorted(rows, key=lambda r: -r["device_ms_per_step"])

        by_region = {}
        for rg in sorted({r["region"] for r in rows}):
            sub = [r for r in rows if r["region"] == rg]
            by_region[rg] = dict(
                calls=round(sum(r["calls_per_step"] for r in sub), 1),
                synced_ms=round(sum(r["synced_ms_per_step"] for r in sub), 3),
                device_ms=round(sum(r["device_ms_per_step"] for r in sub), 3),
                roof_ms=round(sum(r["roof_ms_per_step"] for r in sub), 3),
                gap_ms=round(sum(r["gap_ms_per_step"] for r in sub), 3),
                device_s_per_fold=round(sum(r["device_ms_per_step"] for r in sub) * 0.025, 4),
                gap_s_per_fold=round(sum(r["gap_ms_per_step"] for r in sub) * 0.025, 4),
            )

        out["ops_B8"] = dict(
            op_floor_ms=round(op_floor_ms, 4),
            steps=sorted(op_steps),
            wall_s=round(wall, 3),
            total_calls_per_step=round(sum(r["calls_per_step"] for r in rows), 1),
            synced_ms_per_step=round(sum(r["synced_ms_per_step"] for r in rows), 3),
            device_ms_per_step=round(sum(r["device_ms_per_step"] for r in rows), 3),
            roof_ms_per_step=round(sum(r["roof_ms_per_step"] for r in rows), 3),
            gap_ms_per_step=round(sum(r["gap_ms_per_step"] for r in rows), 3),
            by_region=by_region,
            aiclk=clk.summary(),
            clock_line=clk.line(),
            loadavg=round(os.getloadavg()[0], 2),
            top_by_gap=rows_by_gap[:60],
            top_by_device=rows_by_dev[:40],
        )
        print("OPS_SUMMARY", json.dumps({k: v for k, v in out["ops_B8"].items() if not k.startswith("top_")}), flush=True)
        print("\n=== TOP 25 OPS BY GAP-TO-ROOF (ms/step, s/fold = ms/step * 0.025) ===", flush=True)
        for i, r in enumerate(rows_by_gap[:25], 1):
            print(
                f"{i:2d}. gap={r['gap_ms_per_step']:6.3f}ms ({r['gap_s_per_fold']:6.4f}s/f) "
                f"dev={r['device_ms_per_step']:6.3f}ms roof={r['roof_ms_per_step']:6.3f}ms [{r['limiter']:6s}] "
                f"n={r['calls_per_step']:5.1f} {r['region']:15s} {r['op']:22s} {r['site']}",
                flush=True,
            )
        flush()
    finally:
        unwrap_all()
        T.Diffusion.__call__ = _step_orig
        for owner, meth, orig in regions:
            setattr(owner, meth, orig)
        ad._diffusion_trace = True

    out["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
