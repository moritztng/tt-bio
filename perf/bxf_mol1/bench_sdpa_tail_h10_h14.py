"""Float64 parity + latency microbench for triatt_sdpa_tail at Mol-1 shapes (H=10 c_z=320, H=14 c_z=448, S=512)."""
import os, sys, time
from pathlib import Path
import torch

tree = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(tree))
sys.path.insert(0, str(tree / "perf"))

from tt_bio.main import _detect_p300_devices, _find_ttnn_mesh_graph_descriptor
if _detect_p300_devices() and not os.environ.get("TT_MESH_GRAPH_DESC_PATH"):
    mgd = _find_ttnn_mesh_graph_descriptor("p150_mesh_graph_descriptor.textproto")
    if mgd:
        os.environ["TT_MESH_GRAPH_DESC_PATH"] = mgd

import ttnn
import clocksample
from tt_bio import tenstorrent as TT, triatt_sdpa_tail as ST, triatt_sdpa as TS, triatt_qkv as TQ

dev = TT.get_device()
torch.manual_seed(0)

def ref_f64(q, k, v, bias, g, wo, z_in, scale, out_t):
    qf, kf, vf = q.double(), k.double(), v.double()
    scores = torch.matmul(qf, kf.transpose(-2, -1)) * scale + bias.double()
    attn = torch.softmax(scores, dim=-1)
    y = torch.matmul(attn, vf)                        # [B, H, S, DH]
    y = y * torch.sigmoid(g.double())                 # gated
    y = y.permute(0, 2, 1, 3).reshape(q.shape[0], q.shape[2], -1)  # [B, S, C]
    out = z_in.double() + torch.matmul(y, wo.double())
    if out_t:
        out = out.transpose(0, 1).contiguous()
    return out

def metrics(got, ref):
    d = (got.double() - ref).reshape(-1)
    rel_rms = float(d.pow(2).mean().sqrt() / ref.reshape(-1).pow(2).mean().sqrt())
    max_abs = float(d.abs().max())
    return rel_rms, max_abs

S = 512
DH = 32
scale = DH ** -0.5

for H in (10, 14):
    C = H * DH
    B = S
    q = torch.randn(B, H, S, DH, dtype=torch.bfloat16) * 0.5
    k = torch.randn(B, H, S, DH, dtype=torch.bfloat16) * 0.5
    v = torch.randn(B, H, S, DH, dtype=torch.bfloat16) * 0.5
    bias = torch.randn(1, H, S, S, dtype=torch.bfloat16) * 0.3
    g = torch.randn(B, H, S, DH, dtype=torch.bfloat16) * 0.5
    wo = torch.randn(C, C, dtype=torch.bfloat16) * (C ** -0.5)
    z_in = torch.randn(B, S, C, dtype=torch.bfloat16) * 0.5

    def to_tt(t, dt=ttnn.bfloat16):
        return ttnn.from_torch(t, dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    wo_t = to_tt(wo)
    for out_t in (False, True):
        ref = ref_f64(q, k, v, bias, g, wo, z_in, scale, out_t)
        for mode_name, qdt, gdt, fid in [
            ("bf16_hifi2", ttnn.bfloat16, ttnn.bfloat16, ttnn.MathFidelity.HiFi2),
            ("b8qkv_hifi2", ttnn.bfloat8_b, ttnn.bfloat8_b, ttnn.MathFidelity.HiFi2),
            ("bf16_lofi", ttnn.bfloat16, ttnn.bfloat16, ttnn.MathFidelity.LoFi),
        ]:
            qt, kt, vt = to_tt(q, qdt), to_tt(k, qdt), to_tt(v, qdt)
            bt = to_tt(bias, qdt)
            gt = to_tt(g, gdt)
            zin_t = to_tt(z_in.unsqueeze(0)) if out_t else to_tt(z_in.unsqueeze(0))
            zout_t = ttnn.clone(zin_t) if out_t else zin_t
            ckc = (fid, True, False, False)
            # Warmup + parity check (re-upload fresh z_in since out_t=False is in-place)
            zin_chk = to_tt(z_in.unsqueeze(0))
            zout_chk = to_tt(torch.zeros_like(z_in).unsqueeze(0)) if out_t else zin_chk
            out = ST.sdpa_tail(qt, kt, vt, bt, gt, wo_t, zin_chk, zout_chk, scale, out_t=out_t, ckc=ckc)
            assert out is not None, f"sdpa_tail declined H={H} out_t={out_t} {mode_name}"
            ttnn.synchronize_device(dev)
            got = ttnn.to_torch(out).squeeze(0)
            rel_rms, max_abs = metrics(got, ref)
            ttnn.deallocate(zin_chk)
            if zout_chk is not zin_chk:
                ttnn.deallocate(zout_chk)

            # Time 10 warm calls with AICLK sampling
            with clocksample.during(period=0.1) as clk:
                ttnn.synchronize_device(dev)
                t0 = time.perf_counter()
                for _ in range(10):
                    ST.sdpa_tail(qt, kt, vt, bt, gt, wo_t, zin_t, zout_t, scale, out_t=out_t, ckc=ckc)
                ttnn.synchronize_device(dev)
                ms = 1000.0 * (time.perf_counter() - t0) / 10.0
            sm = next(iter(clk.summary().values())) if clk.summary() else {}
            print(f"H={H:2d} C={C:3d} out_t={str(out_t):5s} {mode_name:12s}  ms={ms:6.3f}  rel_rms={rel_rms:.5f}  max_abs={max_abs:.4f}  aiclk={sm}", flush=True)
            for t in (qt, kt, vt, bt, gt, zin_t):
                ttnn.deallocate(t)
            if zout_t is not zin_t:
                ttnn.deallocate(zout_t)
    ttnn.deallocate(wo_t)

print("ST.STATS =", ST.STATS)
TT.cleanup()
