import json, subprocess, time
import torch, ttnn
from tt_bio import tenstorrent as T
from tt_bio import opm_fused as OF
from tt_bio import opm_relayout as ORL

def read_aiclk():
    out = subprocess.check_output(["/home/ttuser/.local/bin/tt-smi", "-s"], text=True)
    return int(json.loads(out)["device_info"][0]["telemetry"]["aiclk"])

def trace_ms(dev, fn, n_loop=6, reps=5):
    o = fn()
    ttnn.synchronize_device(dev)
    ttnn.deallocate(o)
    tid = ttnn.begin_trace_capture(dev, cq_id=0)
    try:
        outs = [fn() for _ in range(n_loop)]
        for x in outs:
            ttnn.deallocate(x)
    finally:
        ttnn.end_trace_capture(dev, tid, cq_id=0)
    ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
    clk = read_aiclk()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
        ts.append((time.perf_counter() - t0) * 1e3 / n_loop)
    ttnn.release_trace(dev, tid)
    ts.sort()
    return ts[len(ts)//2], ts[-1]-ts[0], clk

def main():
    dev = T.get_device()
    up = lambda x: ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    for S, I, J, c_z in [(35, 512, 512, 128), (35, 256, 256, 128), (64, 512, 512, 128)]:
        torch.manual_seed(0)
        a_pt = (torch.randn(I, 32, S, dtype=torch.float32) * 0.1 / S).to(torch.bfloat16)
        b_pt = (torch.randn(J, 32, S, dtype=torch.float32) * 0.1).to(torch.bfloat16)
        w_pt = (torch.randn(1024, c_z, dtype=torch.float32) * 0.05).to(torch.bfloat16)
        bias_pt = (torch.randn(c_z, dtype=torch.float32) * 0.02).to(torch.bfloat16)
        z_pt = (torch.randn(1, I, J, c_z, dtype=torch.float32) * 0.1).to(torch.bfloat16)

        O_f64 = torch.einsum("ics,jds->ijcd", a_pt.double(), b_pt.double()).reshape(I, J, 1024)
        ref_f64 = z_pt.double() + bias_pt.double() + (O_f64 @ w_pt.double()).unsqueeze(0)

        a_tt = up(a_pt)
        b_tt = up(b_pt.reshape(J * 32, S))
        w_tt = up(w_pt)
        bias_tt = up(bias_pt)
        bias_rep_tt = up(bias_pt.reshape(1, c_z).repeat(32, 1))
        z_tt = up(z_pt)
        ckc = ttnn.WormholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi3, math_approx_mode=False,
            fp32_dest_acc_en=True, packer_l1_acc=True,
        )

        def old_path():
            z = ttnn.matmul(ttnn.reshape(a_tt, (I * 32, S)), b_tt, transpose_b=True, compute_kernel_config=ckc)
            y = ORL.opm_relayout(z, I, J)
            ttnn.deallocate(z)
            o = ttnn.linear(ttnn.reshape(y, (I * J, 1024)), w_tt, bias=bias_tt, compute_kernel_config=ckc)
            ttnn.deallocate(y)
            o = ttnn.reshape(o, (1, I, J, c_z))
            r = ttnn.add(z_tt, o)
            ttnn.deallocate(o)
            return r

        def new_path():
            return OF.run(a_tt, b_tt, w_tt, bias_rep_tt, z_tt, I, J, c_z, compute_kernel_config=ckc, in_place=False)

        o_old = ttnn.to_torch(old_path()).double()
        o_new = ttnn.to_torch(new_path()).double()
        z_ip = up(z_pt)
        o_ip = ttnn.to_torch(OF.run(a_tt, b_tt, w_tt, bias_rep_tt, z_ip, I, J, c_z, compute_kernel_config=ckc, in_place=True)).double()
        assert torch.equal(o_new, o_ip), "in_place mismatch!"
        ttnn.deallocate(z_ip)

        ref_rms = ref_f64.pow(2).mean().sqrt().item()
        err_old = (o_old - ref_f64).pow(2).mean().sqrt().item() / ref_rms
        err_new = (o_new - ref_f64).pow(2).mean().sqrt().item() / ref_rms
        diff_old_new = (o_old - o_new).abs().max().item()
        exact = bool(torch.equal(o_old.to(torch.bfloat16), o_new.to(torch.bfloat16)))
        print(f"S={S} I={I} J={J} cz={c_z}: rel_rms_f64 old={err_old:.6f} new={err_new:.6f} | maxdiff={diff_old_new:.6f} exact={exact}")
        if S == 35 and I == 512:
            ms_old, sp_old, clk1 = trace_ms(dev, old_path)
            ms_new, sp_new, clk2 = trace_ms(dev, new_path)
            print(f"  PERF S=35 I=512: old={ms_old:.3f} ms (sp {sp_old:.3f}, clk {clk1}) -> new={ms_new:.3f} ms (sp {sp_new:.3f}, clk {clk2}) | delta={ms_new-ms_old:+.3f} ms -> x16={(ms_new-ms_old)*16/1e3:+.4f} s/fold")
        for t in (a_tt, b_tt, w_tt, bias_tt, bias_rep_tt, z_tt):
            ttnn.deallocate(t)

if __name__ == "__main__":
    main()
