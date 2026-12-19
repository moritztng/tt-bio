import json, subprocess, time
import torch, ttnn
import torch.nn.functional as F
from tt_bio import tenstorrent as T
from tt_bio import sdpa_generic as SG
from tt_bio import atom_dit_fuse as ADF
from tt_bio import dit_ew_f32 as DEW

def read_aiclk():
    out = subprocess.check_output(["/home/ttuser/.local/bin/tt-smi", "-s"], text=True)
    return int(json.loads(out)["device_info"][0]["telemetry"]["aiclk"])

def trace_us(dev, fn, n_loop=30, reps=5):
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
    up = lambda x, mc=ttnn.DRAM_MEMORY_CONFIG: ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mc)
    ckc_h4 = ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True)

    for B, K in [(1, 140), (1, 13), (2, 48)]:
        W, D, H, dh, L, Wk = 32, 128, 4, 32, 64, 160
        F_rows = 2 * L + K * W
        torch.manual_seed(42)
        a_pt = (torch.randn(B, K, W, D) * 0.2).to(torch.bfloat16)
        sc1_pt = torch.sigmoid(torch.randn(1, K, W, D) * 0.5).to(torch.bfloat16)
        sh1_pt = (torch.randn(1, K, W, D) * 0.1).to(torch.bfloat16)
        aso_pt = torch.sigmoid(torch.randn(1, K, W, D) * 0.5).to(torch.bfloat16)
        sc2_pt = torch.sigmoid(torch.randn(1, K, W, D) * 0.5).to(torch.bfloat16)
        sh2_pt = (torch.randn(1, K, W, D) * 0.1).to(torch.bfloat16)
        tso_pt = torch.sigmoid(torch.randn(1, K, W, D) * 0.5).to(torch.bfloat16)
        if B > 1:
            sc1_b, sh1_b, aso_b = sc1_pt.expand(B, -1, -1, -1).contiguous(), sh1_pt.expand(B, -1, -1, -1).contiguous(), aso_pt.expand(B, -1, -1, -1).contiguous()
            sc2_b, sh2_b, tso_b = sc2_pt.expand(B, -1, -1, -1).contiguous(), sh2_pt.expand(B, -1, -1, -1).contiguous(), tso_pt.expand(B, -1, -1, -1).contiguous()
        else:
            sc1_b, sh1_b, aso_b, sc2_b, sh2_b, tso_b = sc1_pt, sh1_pt, aso_pt, sc2_pt, sh2_pt, tso_pt

        kvw_w_pt = (torch.randn(D, 3 * D) * 0.05).to(torch.bfloat16)
        q_bias_pt = (torch.randn(D) * 0.02).to(torch.bfloat16)
        kvw_b_pt = torch.cat([q_bias_pt, torch.zeros(2 * D, dtype=torch.bfloat16)])
        g_w_pt = (torch.randn(D, D) * 0.05).to(torch.bfloat16)
        o_w_pt = (torch.randn(D, D) * 0.05).to(torch.bfloat16)
        sw_w_pt = (torch.randn(D, 2 * D) * 0.05).to(torch.bfloat16)
        gt_w_pt = (torch.randn(D, 2 * D) * 0.05).to(torch.bfloat16)
        a2b_w_pt = (torch.randn(D, 2 * D) * 0.05).to(torch.bfloat16)
        b2a_w_pt = (torch.randn(2 * D, D) * 0.05).to(torch.bfloat16)
        bias_pt = (torch.randn(1, B * H * K, W, Wk) * 0.1).to(torch.bfloat16)

        mc_act = ttnn.L1_MEMORY_CONFIG if (B == 1 and K <= 140) else ttnn.DRAM_MEMORY_CONFIG
        a_tt = up(a_pt)
        sc1_tt, sh1_tt, aso_tt = up(sc1_b), up(sh1_b), up(aso_b)
        sc2_tt, sh2_tt, tso_tt = up(sc2_b), up(sh2_b), up(tso_b)
        kvw_w_tt, kvw_b_tt = up(kvw_w_pt), up(kvw_b_pt)
        g_w_tt, o_w_tt = up(g_w_pt), up(o_w_pt)
        sw_w_tt, gt_w_tt, a2b_w_tt, b2a_w_tt = up(sw_w_pt), up(gt_w_pt), up(a2b_w_pt), up(b2a_w_pt)
        bias_tt = up(bias_pt)
        zeros_tt = ttnn.zeros((B, L, D), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)

        w_qkvg_tt = up(torch.cat([kvw_w_pt, g_w_pt], dim=1))
        qb_rep_tt = up(q_bias_pt.reshape(1, D).repeat(32, 1))
        w123_tt = up(torch.cat([sw_w_pt, gt_w_pt, a2b_w_pt], dim=1))

        def old_layer():
            an = ttnn.layer_norm(a_tt, epsilon=1e-5, compute_kernel_config=ckc_h4, memory_config=mc_act)
            b_in = ttnn.addcmul(sh1_tt, an, sc1_tt, value=1.0, memory_config=mc_act)
            ttnn.deallocate(an)
            xs = ttnn.concat([zeros_tt, ttnn.reshape(b_in, (B, K * W, D)), zeros_tt], dim=1, memory_config=mc_act)
            qkv = ttnn.linear(xs, kvw_w_tt, bias=kvw_b_tt, compute_kernel_config=ckc_h4, core_grid=T.CORE_GRID_MAIN, memory_config=mc_act)
            ttnn.deallocate(xs)
            q, k, v = ttnn.experimental.nlp_create_qkv_heads(ttnn.reshape(qkv, (B, 1, F_rows, 3 * D)), num_heads=H, num_kv_heads=H, transpose_k_heads=False, memory_config=mc_act)
            ttnn.deallocate(qkv)
            q, k, v = (ttnn.reshape(t, (1, B * H, F_rows, dh)) for t in (q, k, v))
            o = ttnn.allocate_tensor_on_device(ttnn.Shape([1, B * H * K, W, dh]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, mc_act)
            SG.sdpa(dev, q, k, v, bias_tt, o, W, Wk, grid, T._ATOM_KVW_CKC, dh ** -0.5, kv_window=(K, Wk, L, W))
            for t in (q, k, v): ttnn.deallocate(t)
            o2 = ttnn.experimental.nlp_concat_heads(ttnn.reshape(o, (B, H, K * W, dh)), memory_config=mc_act)
            ttnn.deallocate(o)
            o3 = ttnn.reshape(o2, (B, K, W, D))
            gg = ttnn.linear(b_in, g_w_tt, compute_kernel_config=ckc_h4, core_grid=T.CORE_GRID_MAIN, memory_config=mc_act)
            ttnn.deallocate(b_in)
            if mc_act == ttnn.L1_MEMORY_CONFIG:
                o3 = DEW.mul_sigmoid_inplace(o3, gg)
            else:
                o_m = ttnn.multiply(o3, gg, input_tensor_b_activations=[ttnn.UnaryOpType.SIGMOID])
                ttnn.deallocate(o3)
                o3 = o_m
            ttnn.deallocate(gg)
            b = ttnn.linear(o3, o_w_tt, compute_kernel_config=ckc_h4, core_grid=T.CORE_GRID_MAIN, memory_config=mc_act)
            ttnn.deallocate(o3)
            a_mid = ttnn.addcmul(a_tt, aso_tt, b, value=1.0)
            ttnn.deallocate(b)
            an2 = ttnn.layer_norm(a_mid, epsilon=1e-5, compute_kernel_config=ckc_h4, memory_config=mc_act)
            t_in = ttnn.addcmul(sh2_tt, an2, sc2_tt, value=1.0, memory_config=mc_act)
            ttnn.deallocate(an2)
            a_sw = ttnn.linear(t_in, sw_w_tt, compute_kernel_config=ckc_h4, core_grid=T.CORE_GRID_MAIN, memory_config=mc_act)
            gt = ttnn.linear(t_in, gt_w_tt, compute_kernel_config=ckc_h4, core_grid=T.CORE_GRID_MAIN, memory_config=mc_act)
            a_b = ttnn.linear(t_in, a2b_w_tt, compute_kernel_config=ckc_h4, core_grid=T.CORE_GRID_MAIN, memory_config=mc_act)
            ttnn.deallocate(t_in)
            h = DEW.swiglu3_inplace(a_sw, a_b, gt)
            ttnn.deallocate(gt)
            ttnn.deallocate(a_b)
            b_a = ttnn.linear(h, b2a_w_tt, compute_kernel_config=ckc_h4, core_grid=T.CORE_GRID_MAIN, memory_config=mc_act)
            ttnn.deallocate(h)
            out = ttnn.addcmul(a_mid, tso_tt, b_a, value=1.0)
            ttnn.deallocate(b_a)
            ttnn.deallocate(a_mid)
            return out

        def new_layer():
            qkv_f, g_out = ADF.adaln_qkvg(a_tt, sc1_tt, sh1_tt, w_qkvg_tt, qb_rep_tt, B, K, D, L, mc_act, ckc_h4)
            o = ttnn.allocate_tensor_on_device(ttnn.Shape([B, 1, K * W, D]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, mc_act)
            SG.sdpa(dev, qkv_f, qkv_f, qkv_f, ttnn.reshape(bias_tt, (B, H * K, W, Wk)), o, W, Wk, grid, T._ATOM_KVW_CKC, dh ** -0.5, atom_frame=(K, Wk, L, H))
            ttnn.deallocate(qkv_f)
            out = ADF.post_sdpa_trans(o, g_out, a_tt, aso_tt, sc2_tt, sh2_tt, tso_tt, o_w_tt, w123_tt, b2a_w_tt, B, K, D, ttnn.DRAM_MEMORY_CONFIG, ckc_h4)
            ttnn.deallocate(o)
            ttnn.deallocate(g_out)
            return out

        # Float64 reference for the whole Atom DiT layer!
        def f64_layer():
            x = a_pt.double()
            an = F.layer_norm(x, (D,), eps=1e-5)
            b_in = sh1_b.double() + an * sc1_b.double()
            xs = torch.cat([torch.zeros(B, L, D, dtype=torch.float64), b_in.reshape(B, K * W, D), torch.zeros(B, L, D, dtype=torch.float64)], dim=1)
            qkv = xs @ kvw_w_pt.double() + kvw_b_pt.double()
            q, k, v = qkv.chunk(3, dim=-1)
            q = q.view(B, F_rows, H, dh).permute(0, 2, 1, 3)
            k = k.view(B, F_rows, H, dh).permute(0, 2, 1, 3)
            v = v.view(B, F_rows, H, dh).permute(0, 2, 1, 3)
            b_f = bias_pt.double().view(B, H, K, W, Wk)
            outs = []
            for ki in range(K):
                qi = q[:, :, L + ki * W : L + (ki + 1) * W, :]
                ki_t = k[:, :, ki * W : ki * W + Wk, :]
                vi_t = v[:, :, ki * W : ki * W + Wk, :]
                att = torch.softmax(torch.matmul(qi, ki_t.transpose(-2, -1)) * (dh ** -0.5) + b_f[:, :, ki], dim=-1)
                outs.append(torch.matmul(att, vi_t))
            o = torch.stack(outs, dim=2).permute(0, 2, 3, 1, 4).reshape(B, K, W, D)
            og = o * torch.sigmoid(b_in @ g_w_pt.double())
            a_mid = x + aso_b.double() * (og @ o_w_pt.double())
            t_in = sh2_b.double() + F.layer_norm(a_mid, (D,), eps=1e-5) * sc2_b.double()
            h = (t_in @ sw_w_pt.double()) * (t_in @ a2b_w_pt.double()) * F.silu(t_in @ gt_w_pt.double())
            return a_mid + tso_b.double() * (h @ b2a_w_pt.double())

        ref = f64_layer()
        o_old = ttnn.to_torch(old_layer()).double()
        o_new = ttnn.to_torch(new_layer()).double()
        rms = ref.pow(2).mean().sqrt().item()
        e_old = (o_old - ref).pow(2).mean().sqrt().item() / rms
        e_new = (o_new - ref).pow(2).mean().sqrt().item() / rms
        maxd = (o_old - o_new).abs().max().item()
        print(f"B={B} K={K}: rel_rms_f64 old={e_old:.6f} new={e_new:.6f} | maxdiff={maxd:.6f} exact={torch.equal(o_old.to(torch.bfloat16), o_new.to(torch.bfloat16))}")
        if B == 1 and K == 140:
            u_old, sp_old, c1 = trace_us(dev, old_layer)
            u_new, sp_new, c2 = trace_us(dev, new_layer)
            print(f"  PERF B=1 K=140: old={u_old:.2f} us (sp {sp_old:.2f}, clk {c1}) -> new={u_new:.2f} us (sp {sp_new:.2f}, clk {c2}) | delta={u_new-u_old:+.2f} us -> x6x200={(u_new-u_old)*1200/1e6:+.4f} s/fold")
        for t in (a_tt, sc1_tt, sh1_tt, aso_tt, sc2_tt, sh2_tt, tso_tt, kvw_w_tt, kvw_b_tt, g_w_tt, o_w_tt, sw_w_tt, gt_w_tt, a2b_w_tt, b2a_w_tt, bias_tt, zeros_tt, w_qkvg_tt, qb_rep_tt, w123_tt):
            ttnn.deallocate(t)

if __name__ == "__main__":
    main()
