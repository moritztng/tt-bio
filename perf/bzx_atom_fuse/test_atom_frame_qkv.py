import time, subprocess, json
import torch, ttnn
from tt_bio import tenstorrent as T
from tt_bio import sdpa_generic as SG

def read_aiclk():
    out = subprocess.check_output(["/home/ttuser/.local/bin/tt-smi", "-s"], text=True)
    return int(json.loads(out)["device_info"][0]["telemetry"]["aiclk"])

def trace_us(dev, fn, n_loop=40, reps=5):
    o = fn()
    ttnn.synchronize_device(dev)
    ttnn.deallocate(o)
    tid = ttnn.begin_trace_capture(dev, cq_id=0)
    try:
        for _ in range(n_loop):
            r = fn()
            ttnn.deallocate(r)
    finally:
        ttnn.end_trace_capture(dev, tid, cq_id=0)
    ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
    clk = read_aiclk()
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
    g = dev.compute_with_storage_grid_size()
    grid = (int(g.x), int(g.y))
    ckc = T._ATOM_KVW_CKC
    for B, K, H, dh in [(1, 140, 4, 32), (1, 13, 4, 32), (2, 48, 4, 32)]:
        L, W, Wk = 64, 32, 160
        F = 2 * L + K * W
        C = H * dh
        mc = ttnn.L1_MEMORY_CONFIG if (B == 1 and K <= 140) else ttnn.DRAM_MEMORY_CONFIG
        qkv_pt = torch.randn(B, 1, F, 3 * C) * 0.1
        bias_pt = torch.randn(1, B * H * K, W, Wk) * 0.1
        qkv = ttnn.from_torch(qkv_pt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mc)
        bias = ttnn.from_torch(bias_pt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)

        def old_path():
            q, k, v = ttnn.experimental.nlp_create_qkv_heads(qkv, num_heads=H, num_kv_heads=H, transpose_k_heads=False, memory_config=mc)
            q, k, v = (ttnn.reshape(t, (1, B * H, F, dh)) for t in (q, k, v))
            o = ttnn.allocate_tensor_on_device(ttnn.Shape([1, B * H * K, W, dh]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, mc)
            SG.sdpa(dev, q, k, v, bias, o, W, Wk, grid, ckc, dh ** -0.5, kv_window=(K, Wk, L, W))
            for t in (q, k, v):
                ttnn.deallocate(t)
            o2 = ttnn.experimental.nlp_concat_heads(ttnn.reshape(o, (B, H, K * W, dh)), memory_config=mc)
            ttnn.deallocate(o)
            return o2

        def new_path():
            o = ttnn.allocate_tensor_on_device(ttnn.Shape([B, 1, K * W, C]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, mc)
            b_af = ttnn.reshape(bias, (B, H * K, W, Wk))
            SG.sdpa(dev, qkv, qkv, qkv, b_af, o, W, Wk, grid, ckc, dh ** -0.5, atom_frame=(K, Wk, L, H))
            return o

        r_old = ttnn.to_torch(old_path()).reshape(B, K * W, C)
        r_new = ttnn.to_torch(new_path()).reshape(B, K * W, C)
        exact = bool(torch.equal(r_old, r_new))
        maxd = (r_old.float() - r_new.float()).abs().max().item()
        assert exact, f"NOT BIT-EXACT for B={B}, K={K}: maxdiff={maxd}"
        if B == 1 and K == 140:
            u_old, sp_old, clk1 = trace_us(dev, old_path)
            u_new, sp_new, clk2 = trace_us(dev, new_path)
            print(f"B={B} K={K}: BIT-EXACT={exact} | old={u_old:.2f} us (clk {clk1}) -> new={u_new:.2f} us (clk {clk2}) | delta={u_new-u_old:+.2f} us -> x6x200={(u_new-u_old)*1200/1e6:+.4f} s/fold")
        else:
            print(f"B={B} K={K}: BIT-EXACT={exact}")
        ttnn.deallocate(qkv)
        ttnn.deallocate(bias)

if __name__ == "__main__":
    main()
