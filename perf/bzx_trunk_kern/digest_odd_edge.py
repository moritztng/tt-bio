"""Bit-exact check for triatt_sdpa_tail.PACK_ODD_EDGE: TriAtt start+end, packing on vs off, same inputs."""
import hashlib, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "perf")]

from tt_bio.main import ensure_p300_mesh_descriptor
ensure_p300_mesh_descriptor()

import torch, ttnn
from tt_bio import tenstorrent as T
from tt_bio import boltz2, triatt_sdpa_tail

N = int(sys.argv[1]) if len(sys.argv) > 1 else 512
C, H, DH = 128, 4, 32


def main():
    dev = T.get_device()
    gen = torch.Generator().manual_seed(1234)
    rand = lambda *s: torch.randn(*s, generator=gen)
    z_t = rand(1, N, N, C).bfloat16().float()

    def mk_w():
        w = {"layer_norm.weight": (1 + rand(C) / 10).bfloat16().float(),
             "layer_norm.bias": (rand(C) / 10).bfloat16().float(),
             "linear.weight": (rand(H, C) / C**0.5).bfloat16().float(),
             "linear_o.weight": (rand(C, C) / C**0.5).bfloat16().float(),
             "linear_g.weight": (rand(C, C) / C**0.5).bfloat16().float()}
        for k in ("linear_q.weight", "linear_k.weight", "linear_v.weight"):
            w[k] = (rand(C, C) / C**0.5).bfloat16().float()
        return w

    out = {"N": N, "grid": list(T.COMPUTE_GRID_MAIN), "groups": {}}
    with T.lever_scope(set(boltz2.BH_LEVERS_NORMAL)):
        cfg = T.trunk_compute_kernel_config(ttnn.init_device_compute_kernel_config(
            dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, packer_l1_acc=True))
        ta_st = T.TriangleAttention(DH, H, False, mk_w(), cfg)
        ta_en = T.TriangleAttention(DH, H, True, mk_w(), cfg)
        res = {}
        for flag in (True, False):
            triatt_sdpa_tail.PACK_ODD_EDGE = flag
            gx, gy = T.COMPUTE_GRID_MAIN
            out["groups"][str(flag)] = len(triatt_sdpa_tail.core_groups((gx, gy), H)) if hasattr(
                triatt_sdpa_tail, "core_groups") else None
            x = ttnn.from_torch(z_t, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16,
                                device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            zt = []
            y = ta_st(x, None, add_to_input=True, zt=zt)
            y = ta_en(y, None, add_to_input=True, zt=zt)
            r = ttnn.to_torch(y).float()
            res[flag] = r
            out[f"sha_{flag}"] = hashlib.sha256(r.bfloat16().view(torch.int16).numpy().tobytes()).hexdigest()[:16]
            for t in zt + [x, y]:
                if isinstance(t, ttnn.Tensor) and t.is_allocated():
                    ttnn.deallocate(t)
        triatt_sdpa_tail.PACK_ODD_EDGE = True
    d = (res[True] - res[False]).abs()
    out["max_diff"] = float(d.max())
    out["finite"] = bool(torch.isfinite(res[True]).all())
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
