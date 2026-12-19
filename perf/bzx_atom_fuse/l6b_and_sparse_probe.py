import time, subprocess
import torch, ttnn
from tt_bio import tenstorrent as T
from tt_bio import pair_trans_pb as PTPB
from tt_bio import sparse_bmm as SBMM

def read_aiclk(card=3):
    out = subprocess.check_output(["/home/ttuser/.local/bin/tt-smi", "-s"], text=True)
    import json
    d = json.loads(out)
    return int(d["device_info"][0]["telemetry"]["aiclk"])

def trace_us(dev, fn, n_loop=20, reps=3, keep_out=False):
    o = fn()
    ttnn.synchronize_device(dev)
    if not keep_out and o is not None:
        ttnn.deallocate(o)
    tid = ttnn.begin_trace_capture(dev, cq_id=0)
    try:
        outs = [fn() for _ in range(n_loop)]
        if not keep_out:
            for x in outs:
                if x is not None:
                    ttnn.deallocate(x)
    finally:
        ttnn.end_trace_capture(dev, tid, cq_id=0)
    ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
    clk = read_aiclk(3)
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
        ts.append((time.perf_counter() - t0) * 1e6 / n_loop)
    ttnn.release_trace(dev, tid)
    ts.sort()
    return ts[len(ts)//2], ts[-1]-ts[0], clk

def main():
    dev = T.get_device()
    up = lambda x, dt=ttnn.bfloat16: ttnn.from_torch(x, dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    ckc_h4 = ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True)

    # 1. sparse_bmm vs dense a2t & t2a on realistic 512-token / 4480-atom map (banded ~9 atoms/token)
    print("=== L4a-ext: sparse_bmm vs dense a2t + t2a (N_atom=4480, N_tok=512) ===")
    a2t_pt = torch.zeros(1, 4480, 512)
    for i in range(4480):
        tok = min(511, i * 512 // 4480)
        a2t_pt[0, i, tok] = 1.0
    a2t_norm_pt = a2t_pt / (a2t_pt.sum(dim=1, keepdim=True) + 1e-6)
    a2t_tt = up(a2t_pt)
    a2t_norm_tt = up(a2t_norm_pt)
    a2t_norm_t_tt = up(a2t_norm_pt.transpose(1, 2).contiguous())
    st_a2t, ks_a2t = SBMM.build_window_meta(a2t_pt.transpose(1, 2).contiguous(), dev)
    st_t2a, ks_t2a = SBMM.build_window_meta(a2t_pt, dev)
    print(f"  k_span: a2t={ks_a2t}, t2a={ks_t2a}")

    a_in = up(torch.randn(1, 4480, 768) * 0.1)
    atq_in = up(torch.randn(1, 512, 128) * 0.1)

    # Dense a2t (shipped): matmul(a, a2t_norm, transpose_a=True) + permute(0,2,1)
    def dense_a2t():
        x = ttnn.matmul(a_in, a2t_norm_tt, transpose_a=True, compute_kernel_config=ckc_h4)
        y = ttnn.permute(x, (0, 2, 1))
        ttnn.deallocate(x)
        return y
    # Sparse a2t:
    def sp_a2t():
        return SBMM.sparse_bmm(a2t_norm_t_tt, a_in, st_a2t, ks_a2t, ckc_h4)
    # Dense t2a (shipped): permute + matmul(transpose_b=True) + permute
    def dense_t2a():
        x = ttnn.permute(atq_in, (0, 2, 1))
        y = ttnn.matmul(x, a2t_tt, transpose_b=True, compute_kernel_config=ckc_h4)
        ttnn.deallocate(x)
        z = ttnn.permute(y, (0, 2, 1))
        ttnn.deallocate(y)
        return z
    # Sparse t2a:
    def sp_t2a():
        return SBMM.sparse_bmm(a2t_tt, atq_in, st_t2a, ks_t2a, ckc_h4)

    for name, fn, ref_fn in [
        ("dense_a2t (mm+perm)", dense_a2t, None),
        ("sparse_a2t", sp_a2t, dense_a2t),
        ("dense_t2a (p+mm+p)", dense_t2a, None),
        ("sparse_t2a", sp_t2a, dense_t2a),
    ]:
        o = ttnn.to_torch(fn())
        msg = ""
        if ref_fn is not None:
            r = ttnn.to_torch(ref_fn())
            diff = (o.float() - r.float()).abs().max().item()
            exact = bool(torch.equal(o, r))
            msg = f" exact={exact} maxdiff={diff:.6f}"
        us, sp, clk = trace_us(dev, fn, n_loop=30, reps=5)
        print(f"  {name:22s}: {us:7.2f} us (sp {sp:4.2f}, clk {clk}) -> x200={us*200/1e6:.4f} s{msg}")

    # 2. L6b: pair_trans_pb STAGE_MASK ablation
    print("\n=== L6b: pair_trans_pb S=512, C=128, H=512 (STAGE_MASK ablation) ===")
    z = up(torch.randn(1, 512, 512, 128) * 0.1)
    w12 = up(torch.randn(1, 1, 128, 1024) * 0.05, ttnn.bfloat8_b)
    w3 = up(torch.randn(1, 1, 512, 128) * 0.05, ttnn.bfloat8_b)
    gz = up(torch.ones(1, 1, 32, 128))
    bz = up(torch.zeros(1, 1, 32, 128))
    pb_g = up(torch.ones(1, 1, 32, 128))
    pb_b = up(torch.zeros(1, 1, 32, 128))
    pb_w = up(torch.randn(1, 1, 128, 32) * 0.05, ttnn.bfloat8_b)
    pb_out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 512, 512, 32]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)

    for label, mask, with_pb in [
        ("full (w/ pb, mask=0)", 0, True),
        ("no-silu (mask=1)", 1, True),
        ("no-fc3 (mask=2)", 2, True),
        ("no-fc12 (mask=4)", 4, True),
        ("no-ln (mask=8)", 8, True),
        ("no-pb (mask=0, pb=None)", 0, False),
    ]:
        PTPB.STAGE_MASK = mask
        pb_arg = (pb_w, pb_g, pb_b) if with_pb else None
        us, sp, clk = trace_us(dev, lambda pb_arg=pb_arg: PTPB.pair_trans_pb(
            z, w12, w3, gz, bz, (11, 10), fidelity=ttnn.MathFidelity.HiFi2, pb=pb_arg, resid=True)[0], n_loop=6, reps=3, keep_out=True)
        print(f"  {label:24s}: {us/1e3:6.3f} ms/call (sp {sp/1e3:.3f}, clk {clk}) -> x64={us*64/1e6:.4f} s")
    PTPB.STAGE_MASK = 0

if __name__ == "__main__":
    main()
