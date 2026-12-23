#!/usr/bin/env python3
"""Parity + microbenchmark probe for tt_bio.gca_attn vs GatedCrossAttention's unfused path.

Tests both RFD3 GatedCrossAttention shapes (BT=685, H=4, D=32):
  - upcast:   Q=32, K=3   (6x/step in decoder)
  - downcast: Q=1,  K=32  (2x/step in decoder, 1x in token_encoder)
"""
import os, statistics, sys, time
import torch
import ttnn

sys.path.insert(0, os.getcwd())
from tt_bio import gca_attn as GA
from tt_bio.tenstorrent import get_device

def ref_torch(qq, kvh, mask, scale, n_head=4, hd=32):
    bt, _, nq, _ = qq.shape
    nk = kvh.shape[2]
    q = qq.reshape(bt, nq, n_head, hd).permute(0, 2, 1, 3).float()
    k = kvh[:, :, :, :n_head * hd].reshape(bt, nk, n_head, hd).permute(0, 2, 1, 3).float()
    v = kvh[:, :, :, n_head * hd:].reshape(bt, nk, n_head, hd).permute(0, 2, 1, 3).float()
    sc = torch.matmul(q, k.transpose(-1, -2)) * scale + mask.float()
    att = torch.softmax(sc, dim=-1)
    out = torch.matmul(att, v).permute(0, 2, 1, 3).reshape(bt, 1, nq, n_head * hd)
    return out

def bench_case(dev, name, bt, nq, nk, n_head=4, hd=32, reps=25):
    g = torch.Generator().manual_seed(0)
    scale = hd ** -0.5
    hp = n_head * hd
    qq_t = torch.randn(bt, 1, nq, hp, generator=g).bfloat16()
    kvh_t = torch.randn(bt, 1, nk, 2 * hp, generator=g).bfloat16()
    valid = torch.zeros(bt, 1, nq, nk, dtype=torch.bool)
    if nk == 3:
        valid[:, :, :20, :] = True
    else:
        valid[:, :, :, :16] = True
    mask_t = torch.where(valid, 0.0, -1e4).bfloat16()
    ref = ref_torch(qq_t, kvh_t, mask_t, scale, n_head, hd)

    qq = ttnn.from_torch(qq_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    kvh = ttnn.from_torch(kvh_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    mask = ttnn.from_torch(mask_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    ckc = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=True,
    )

    def run_unfused():
        q_h, k_t, v_h = ttnn.experimental.nlp_create_qkv_heads(
            qq, kvh, num_heads=n_head, num_kv_heads=n_head, transpose_k_heads=True,
            memory_config=ttnn.DRAM_MEMORY_CONFIG)
        k_t = ttnn.reshape(k_t, ttnn.Shape([bt, n_head, hd, nk]), ttnn.Shape([bt, n_head, hd, 32]))
        v_h = ttnn.reshape(v_h, ttnn.Shape([bt, n_head, nk, hd]), ttnn.Shape([bt, n_head, 32, hd]))
        sc = ttnn.matmul(q_h, k_t, compute_kernel_config=ckc, core_grid=ttnn.CoreGrid(y=10, x=11))
        sc = ttnn.multiply(sc, scale)
        sc = ttnn.add(sc, mask)
        att = ttnn.softmax(sc, dim=-1)
        out = ttnn.matmul(att, v_h, compute_kernel_config=ckc, dtype=ttnn.bfloat16, core_grid=ttnn.CoreGrid(y=10, x=11))
        out = ttnn.experimental.nlp_concat_heads(out, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        out = ttnn.reshape(out, (bt, 1, nq, hp))
        return out

    def run_fused():
        assert GA.eligible(qq, kvh, mask, n_head, hd), "not eligible"
        return GA.attn(qq, kvh, mask, scale, n_head=n_head, fidelity=ttnn.MathFidelity.HiFi4)

    for label, fn in (("unfused", run_unfused), ("fused", run_fused)):
        o = fn()
        ttnn.synchronize_device(dev)
        ot = ttnn.to_torch(o).float()
        diff = (ot - ref).abs()
        pcc = torch.corrcoef(torch.stack([ot.flatten(), ref.flatten()]))[0, 1].item()
        maxabs = diff.max().item()
        meanabs = diff.mean().item()
        extra = ""
        if nk == 3:
            ov = ot[:, :, :20, :]
            rv = ref[:, :, :20, :]
            dv = (ov - rv).abs()
            pv = torch.corrcoef(torch.stack([ov.flatten(), rv.flatten()]))[0, 1].item()
            extra = f" | valid pcc={pv:.6f} max={dv.max().item():.5f}"
        ttnn.deallocate(o)
        ts = []
        for _ in range(reps):
            t0 = time.perf_counter()
            o = fn()
            ttnn.synchronize_device(dev)
            ts.append((time.perf_counter() - t0) * 1e6)
            ttnn.deallocate(o)
        print(f"{name:12s} {label:8s}: {statistics.median(ts):7.1f} us/call  (pcc={pcc:.6f} max={maxabs:.5f} mean={meanabs:.6f}{extra})", flush=True)

def main():
    dev = get_device()
    print("grid:", dev.compute_with_storage_grid_size(), flush=True)
    bench_case(dev, "upcast", 685, 32, 3)
    bench_case(dev, "downcast", 685, 1, 32)
    ttnn.close_device(dev)

if __name__ == "__main__":
    main()
