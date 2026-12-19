"""Focused TriAtt stage + ablation probe for Boltz-2 512 / c_z 128 / H=4."""
import json, os, statistics, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "perf")]

from tt_bio.main import ensure_p300_mesh_descriptor
ensure_p300_mesh_descriptor()

import torch, ttnn
from tt_bio import tenstorrent as T
from tt_bio import boltz2, triatt_ln, triatt_sdpa_tail, triatt_qkv

N, C, H, DH = 512, 128, 4, 32

def clk_path():
    from tt_bio.runtime import umd_index_to_dev_node, visible_device_indices
    nodes = umd_index_to_dev_node()
    idx = visible_device_indices(os.environ.get("TT_VISIBLE_DEVICES", "0"))[0]
    return f"/sys/class/tenstorrent/tenstorrent!{nodes[idx]}/tt_aiclk"

CLK_P = clk_path()
def clk():
    with open(CLK_P) as f:
        return int(f.read())

def bench(dev, fn, warm=2, reps=10, inner=4):
    for _ in range(warm):
        r = fn()
        assert r is not None
    ttnn.synchronize_device(dev)
    ts, cs = [], []
    for _ in range(reps):
        t0 = time.perf_counter()
        for _ in range(inner):
            fn()
        ttnn.synchronize_device(dev)
        t1 = time.perf_counter()
        cs.append(clk())
        ts.append((t1 - t0) * 1e6 / inner)
    return dict(med_us=round(statistics.median(ts), 1), min_us=round(min(ts), 1),
                max_us=round(max(ts), 1), clk_med=int(statistics.median(cs)), clk_min=min(cs))

def main():
    dev = T.get_device()
    grid = tuple(T.COMPUTE_GRID_MAIN)
    gen = torch.Generator().manual_seed(1234)
    rand = lambda *s: torch.randn(*s, generator=gen)
    z_t = rand(1, N, N, C).bfloat16().float()
    x = ttnn.from_torch(z_t, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16,
                        device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    def mk_ta_w():
        w = {
            "layer_norm.weight": (1 + rand(C) / 10).bfloat16().float(),
            "layer_norm.bias": (rand(C) / 10).bfloat16().float(),
            "linear.weight": (rand(H, C) / C**0.5).bfloat16().float(),
            "linear_o.weight": (rand(C, C) / C**0.5).bfloat16().float(),
            "linear_g.weight": (rand(C, C) / C**0.5).bfloat16().float(),
        }
        for k in ("linear_q.weight", "linear_k.weight", "linear_v.weight"):
            w[k] = (rand(C, C) / C**0.5).bfloat16().float()
        return w

    with T.lever_scope(set(boltz2.BH_LEVERS_NORMAL)):
        cfg = T.trunk_compute_kernel_config(ttnn.init_device_compute_kernel_config(
            dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, packer_l1_acc=True))
        ta_st = T.TriangleAttention(DH, H, False, mk_ta_w(), cfg)
        ta_en = T.TriangleAttention(DH, H, True,  mk_ta_w(), cfg)

        orig_ln = triatt_ln.ln_qkvgb_heads
        orig_sdpa = triatt_sdpa_tail.sdpa_tail
        results = {}

        # Intercept inside the REAL call so all tensor shapes/layouts are 100% authentic!
        for tag, ending in [("start", False), ("end", True)]:
            call_idx = [0]
            def cap_sdpa(q, k, v, mask, g, wo, z_in, z_out, scale, **kw):
                idx = call_idx[0]
                call_idx[0] += 1
                if (tag == "start" and idx == 0) or (tag == "end" and idx == 1):
                    info = dict(q=list(q.shape), k=list(k.shape), v=list(v.shape), mask=list(mask.shape),
                                g=list(g.shape), wo=list(wo.shape), zin=list(z_in.shape), zout=list(z_out.shape),
                                q_buf=str(q.memory_config().buffer_type), k_buf=str(k.memory_config().buffer_type),
                                free_l1=triatt_qkv._free_l1(dev), kw={kk: str(vv) for kk, vv in kw.items()})
                    r_def = bench(dev, lambda: orig_sdpa(q, k, v, mask, g, wo, z_in, z_out, scale, **kw),
                                  warm=2, reps=10, inner=4)
                    kw_h2 = dict(kw, ckc=(ttnn.MathFidelity.HiFi2, True, False, False))
                    r_h2  = bench(dev, lambda: orig_sdpa(q, k, v, mask, g, wo, z_in, z_out, scale, **kw_h2),
                                  warm=2, reps=10, inner=4)
                    kw_lo = dict(kw, ckc=(ttnn.MathFidelity.LoFi, True, False, False))
                    r_lo  = bench(dev, lambda: orig_sdpa(q, k, v, mask, g, wo, z_in, z_out, scale, **kw_lo),
                                  warm=2, reps=10, inner=4)
                    abls = {}
                    for abl_name, abl_val in [("no_gate", 4), ("no_wo", 1), ("no_ag", 2), ("no_z", 8), ("no_zt_pkt", 64), ("no_zt_cpy", 128)]:
                        triatt_sdpa_tail.TAIL_ABL = abl_val
                        abls[abl_name] = bench(dev, lambda: orig_sdpa(q, k, v, mask, g, wo, z_in, z_out, scale, **kw),
                                               warm=1, reps=8, inner=2)["med_us"]
                    triatt_sdpa_tail.TAIL_ABL = 0
                    # Also test Q_CHUNK_OVERRIDE (128, 256, 512)
                    qcs = {}
                    for qc in (128, 256, 512):
                        triatt_sdpa_tail.Q_CHUNK_OVERRIDE = qc
                        try:
                            res_qc = orig_sdpa(q, k, v, mask, g, wo, z_in, z_out, scale, **kw)
                            if res_qc is not None:
                                qcs[str(qc)] = bench(dev, lambda: orig_sdpa(q, k, v, mask, g, wo, z_in, z_out, scale, **kw),
                                                     warm=1, reps=8, inner=2)["med_us"]
                            else:
                                qcs[str(qc)] = "declined"
                        except Exception as e:
                            qcs[str(qc)] = f"err:{e}"
                    triatt_sdpa_tail.Q_CHUNK_OVERRIDE = 0
                    results[tag] = dict(info=info, sdpa_def=r_def, sdpa_h2=r_h2, sdpa_lofi=r_lo, abls=abls, qcs=qcs)
                return orig_sdpa(q, k, v, mask, g, wo, z_in, z_out, scale, **kw)

            triatt_sdpa_tail.sdpa_tail = cap_sdpa
            zt = []
            try:
                y = ta_st(x, None, add_to_input=True, zt=zt)
                y = ta_en(y, None, add_to_input=True, zt=zt)
            finally:
                for t in zt:
                    if isinstance(t, ttnn.Tensor) and t.is_allocated():
                        ttnn.deallocate(t)
            triatt_sdpa_tail.sdpa_tail = orig_sdpa
            print(json.dumps(dict(op=f"triatt_{tag}", **results[tag])), flush=True)

if __name__ == "__main__":
    main()
