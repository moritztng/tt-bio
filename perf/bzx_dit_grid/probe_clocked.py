#!/usr/bin/env python3
"""Clocked microbench of ln_split HiFi4->HiFi2 and LoFi/bfp4 on 96-core dit_mcast kernels."""
import json, os, statistics as st, sys, time
from pathlib import Path
import torch, ttnn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "perf"))
import clocksample
from tt_bio import dit_mcast, ln_split
from tt_bio.main import _detect_p300_devices, _find_ttnn_mesh_graph_descriptor
import tt_bio.tenstorrent as T

if _detect_p300_devices() and not os.environ.get("TT_MESH_GRAPH_DESC_PATH"):
    mgd = _find_ttnn_mesh_graph_descriptor("p150_mesh_graph_descriptor.textproto")
    if mgd:
        os.environ["TT_MESH_GRAPH_DESC_PATH"] = mgd

dev = T.get_device(trace="diffusion")
torch.manual_seed(42)

def mk(t, dt=ttnn.bfloat16, mc=ttnn.DRAM_MEMORY_CONFIG):
    return ttnn.from_torch(t, layout=ttnn.TILE_LAYOUT, device=dev, dtype=dt, memory_config=mc)

def ckc(fid):
    return ttnn.WormholeComputeKernelConfig(
        math_fidelity=fid, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True
    )

def bench_traced(fn, reps=400, batches=5):
    o0 = fn()
    ttnn.synchronize_device(dev)
    ttnn.deallocate(o0)
    tid = ttnn.begin_trace_capture(dev, cq_id=0)
    out = fn()
    ttnn.end_trace_capture(dev, tid, cq_id=0)
    ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
    times = []
    with clocksample.during(period=0.1) as clk:
        for _ in range(batches):
            t0 = time.perf_counter()
            for _ in range(reps):
                ttnn.execute_trace(dev, tid, cq_id=0, blocking=False)
            ttnn.synchronize_device(dev)
            times.append((time.perf_counter() - t0) * 1e6 / reps)
    out_t = ttnn.to_torch(out).float()
    ttnn.release_trace(dev, tid)
    ttnn.deallocate(out)
    return round(st.median(times), 3), clk.summary().get(0), out_t

def rel_rms(a, ref):
    return round(float(torch.sqrt(((a.double() - ref.double()) ** 2).mean()) / torch.sqrt((ref.double() ** 2).mean())), 6)

res = {}

# 1. ln_split AdaLN HiFi4 vs HiFi2 vs HiFi2/bf16-im
x_h = torch.randn(1, 512, 768, dtype=torch.bfloat16)
sc_h = torch.randn(1, 512, 12288, dtype=torch.bfloat16) * 0.5
sh_h = torch.randn(1, 512, 12288, dtype=torch.bfloat16) * 0.5
x64 = x_h.double()
mu = x64.mean(-1, keepdim=True)
var = ((x64 - mu) ** 2).mean(-1, keepdim=True)
ln64 = (x64 - mu) * torch.rsqrt(var + 1e-5)
ref_ln = torch.sigmoid(sc_h[:, :, :768].double()) * ln64 + sh_h[:, :, :768].double()

x_d = mk(x_h, ttnn.bfloat16, ttnn.L1_MEMORY_CONFIG)
sc_d = mk(sc_h, ttnn.bfloat16, ttnn.L1_MEMORY_CONFIG)
sh_d = mk(sh_h, ttnn.bfloat16, ttnn.L1_MEMORY_CONFIG)
w_sc, w_sh = (sc_d, 0, 768, None), (sh_d, 0, 768, None)

def run_adaln(fid, im_dt):
    ws, wb = ln_split._win(w_sc, 512, 768), ln_split._win(w_sh, 512, 768)
    old_im = ln_split.IM_DTYPE
    ln_split.IM_DTYPE = im_dt
    out = ttnn.allocate_tensor_on_device(x_d.shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.L1_MEMORY_CONFIG)
    entry = ln_split._build(x_d, out, sc_d, sh_d, 6, 1e-5, (ws[0], ws[1], wb[0], wb[1]), sig_w=True, fast=True)
    ln_split.IM_DTYPE = old_im
    entry["kernels"][2].config = ttnn.ComputeConfigDescriptor(
        math_fidelity=fid, math_approx_mode=False, fp32_dest_acc_en=True
    )
    entry["kernels"][0].common_runtime_args = [x_d.buffer_address(), sc_d.buffer_address(), sh_d.buffer_address(), ws[2], wb[2]]
    entry["kernels"][1].common_runtime_args = [out.buffer_address()]
    pd = ttnn.ProgramDescriptor(kernels=entry["kernels"], semaphores=entry["sems"], cbs=entry["cbs"])
    ttnn.generic_op([x_d, sc_d, sh_d, out], pd)
    return out

for name, fid, im_dt in [
    ("ln_hifi4_f32im", ttnn.MathFidelity.HiFi4, ttnn.float32),
    ("ln_hifi2_f32im", ttnn.MathFidelity.HiFi2, ttnn.float32),
    ("ln_hifi2_bf16im", ttnn.MathFidelity.HiFi2, ttnn.bfloat16),
]:
    us, clk, out = bench_traced(lambda fid=fid, im_dt=im_dt: run_adaln(fid, im_dt), reps=4000, batches=5)
    res[name] = {"us": us, "clk": clk, "f64_rms": rel_rms(out, ref_ln)}
    print(name, res[name], flush=True)

# 2. o_proj_8x12v3 (sig_gate=True): HiFi2 b8 (bit-exact) vs LoFi b8 vs LoFi b4
xo_h = torch.randn(1, 512, 1024, dtype=torch.bfloat16) * 0.3
wo_h = torch.randn(1024, 768, dtype=torch.bfloat16) * 0.05
go_h = torch.randn(1, 512, 768, dtype=torch.bfloat16) * 0.5
ro_h = torch.randn(1, 512, 768, dtype=torch.bfloat16) * 0.3
ref_o = ro_h.double() + torch.sigmoid(go_h.double()) * (xo_h.double() @ wo_h.double())

xo_d = mk(xo_h, ttnn.bfloat16, ttnn.L1_MEMORY_CONFIG)
go_d = mk(go_h, ttnn.bfloat16, ttnn.L1_MEMORY_CONFIG)
ro_d = mk(ro_h, ttnn.bfloat16, ttnn.L1_MEMORY_CONFIG)
for name, fid, wdt in [
    ("o_proj_96_h2_b8", ttnn.MathFidelity.HiFi2, ttnn.bfloat8_b),
    ("o_proj_96_lo_b8", ttnn.MathFidelity.LoFi, ttnn.bfloat8_b),
    ("o_proj_96_lo_b4", ttnn.MathFidelity.LoFi, ttnn.bfloat4_b),
]:
    wd = mk(wo_h, wdt, ttnn.DRAM_MEMORY_CONFIG)
    us, clk, out = bench_traced(
        lambda wd=wd, fid=fid: dit_mcast.matmul_gate_add_8x12v3(
            xo_d, wd, go_d, ro_d, ckc(fid), memory_config=ttnn.L1_MEMORY_CONFIG, kb=4, sig_gate=True
        ),
        reps=4000, batches=5,
    )
    res[name] = {"us": us, "clk": clk, "f64_rms": rel_rms(out, ref_o)}
    ttnn.deallocate(wd)
    print(name, res[name], flush=True)

# 3. fc12g_b2a_8x12 (sig_gate=True): exact HiFi2 b8 vs f32 vs fpu vs fpu+LoFi vs fpu+LoFi+b4
a_h = torch.randn(1, 512, 768, dtype=torch.bfloat16) * 0.3
wgt_h = torch.randn(768, 1536, dtype=torch.bfloat16) * 0.05
wsw_h = torch.randn(768, 1536, dtype=torch.bfloat16) * 0.05
wab_h = torch.randn(768, 1536, dtype=torch.bfloat16) * 0.05
wba_h = torch.randn(1536, 768, dtype=torch.bfloat16) * 0.05
g2_h = torch.randn(1, 512, 768, dtype=torch.bfloat16) * 0.5
r2_h = torch.randn(1, 512, 768, dtype=torch.bfloat16) * 0.3
h64 = torch.nn.functional.silu(a_h.double() @ wgt_h.double()) * (a_h.double() @ wsw_h.double()) * (a_h.double() @ wab_h.double())
ref_f = r2_h.double() + torch.sigmoid(g2_h.double()) * (h64 @ wba_h.double())

w3_h = dit_mcast.interleave_w3_8x12(wgt_h, wsw_h, wab_h)
a_d = mk(a_h, ttnn.bfloat16, ttnn.L1_MEMORY_CONFIG)
g2_d = mk(g2_h, ttnn.bfloat16, ttnn.L1_MEMORY_CONFIG)
r2_d = mk(r2_h, ttnn.bfloat16, ttnn.L1_MEMORY_CONFIG)

for name, fid, wdt, ep, mf in [
    ("fused_96_exact_h2_b8", ttnn.MathFidelity.HiFi2, ttnn.bfloat8_b, True, False),
    ("fused_96_f32_h2_b8",   ttnn.MathFidelity.HiFi2, ttnn.bfloat8_b, False, False),
    ("fused_96_fpu_h2_b8",   ttnn.MathFidelity.HiFi2, ttnn.bfloat8_b, False, True),
    ("fused_96_fpu_lo_b8",   ttnn.MathFidelity.LoFi,  ttnn.bfloat8_b, False, True),
    ("fused_96_fpu_lo_b4",   ttnn.MathFidelity.LoFi,  ttnn.bfloat4_b, False, True),
]:
    w3_d = mk(w3_h, wdt, ttnn.DRAM_MEMORY_CONFIG)
    wba_d = mk(wba_h, wdt, ttnn.DRAM_MEMORY_CONFIG)
    us, clk, out = bench_traced(
        lambda w3_d=w3_d, wba_d=wba_d, fid=fid, ep=ep, mf=mf: dit_mcast.fc12g_b2a_8x12(
            a_d, w3_d, wba_d, g2_d, r2_d, ckc(fid),
            memory_config=ttnn.L1_MEMORY_CONFIG, exact_partials=ep, sig_gate=True, mul_fpu=mf
        ),
        reps=2500, batches=5,
    )
    res[name] = {"us": us, "clk": clk, "f64_rms": rel_rms(out, ref_f)}
    ttnn.deallocate(w3_d)
    ttnn.deallocate(wba_d)
    print(name, res[name], flush=True)

Path("perf/bzx_dit_grid/out/probe_clocked.json").write_text(json.dumps(res, indent=2))
print("SAVED probe_clocked.json")
