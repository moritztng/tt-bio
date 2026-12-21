"""Fast diagnostic reproducer for T1OR (`trimul_t1_or`) on Wormhole.

Runs progressively larger cases (1x1 no-mcast -> 4x4 with mcast & (b,yt) transitions -> 8x9 352 b4)
so the smallest failing case identifies the hang without wasting time.
"""
import argparse, json, sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[3]))

ap = argparse.ArgumentParser()
ap.add_argument("--case", default="s32_g1x1",
                choices=["s32_g1x1", "s64_g1x1", "s64_g2x2", "s352_g8x9_p4f", "s352_g8x9_p4t"])
A = ap.parse_args()

from tt_bio.main import ensure_p300_mesh_descriptor
ensure_p300_mesh_descriptor()
import torch, ttnn
from tt_bio import tenstorrent as T, trimul_tail as TT, mm_generic as MG
from tt_bio.rfd4.trunk import compute_kernel_config

dev = T.get_device()
ckc_base = MG.ckc_args(T.trunk_compute_kernel_config(compute_kernel_config()))
ckc_lo = (ttnn.MathFidelity.LoFi,) + ckc_base[1:]
C, H, EPS = 384, 256, 1e-5

CFGS = {
    "s32_g1x1": (1, 32, (1, 1), False),
    "s64_g1x1": (1, 64, (1, 1), False),
    "s64_g2x2": (1, 64, (2, 2), False),
    "s352_g8x9_p4f": (4, 352, tuple(T.COMPUTE_GRID_MAIN), False),
    "s352_g8x9_p4t": (4, 352, tuple(T.COMPUTE_GRID_MAIN), True),
}
B, S, grid, p4 = CFGS[A.case]


def up(t, dtype=ttnn.bfloat16):
    return ttnn.from_torch(t.contiguous(), dtype=dtype, layout=ttnn.TILE_LAYOUT,
                           device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)


gen = torch.Generator().manual_seed(7)
g_in = (torch.randn(C, 2 * H, generator=gen) * (C ** -0.5)).to(torch.bfloat16)
p_in = (torch.randn(C, 2 * H, generator=gen) * (C ** -0.5)).to(torch.bfloat16)
g_out = (torch.randn(C, C, generator=gen) * (C ** -0.5)).to(torch.bfloat16)
gamma = (1.0 + 0.25 * torch.randn(C, generator=gen)).to(torch.bfloat16)
ln_b = torch.zeros(C, dtype=torch.bfloat16)
wpT, wgT, wgo = TT.t1_host_weights(g_in, p_in, g_out, ln_w=gamma)

d_wp, d_wg, d_wgo = up(wpT, ttnn.bfloat8_b), up(wgT, ttnn.bfloat8_b), up(wgo, ttnn.bfloat8_b)
d_lnw, d_lnb = up(gamma.view(1, 1, 1, C)), up(ln_b.view(1, 1, 1, C))
valid = torch.ones(B, S, S, dtype=torch.bfloat16)
d_mask = up(valid)
z_t = (0.5 * torch.randn(B, S, S, C, generator=gen)).to(torch.bfloat16)
pi_t = (0.3 * torch.randn(B, S, C, generator=gen)).to(torch.bfloat16)
pj_t = (0.3 * torch.randn(B, S, C, generator=gen)).to(torch.bfloat16)
d_z, d_pi, d_pj = up(z_t, ttnn.bfloat8_b), up(pi_t), up(pj_t)

levers = frozenset({
    "pair_bf16z", "pair_bfp8z", "pair_batch", "trimul_t1", "trimul_t1w8",
    "trimul_t1b8", "trimul_t1b8_near", "trimul_t1g8", "trimul_t1_fgate",
    "trimul_t1_fgmask", "trimul_t1_psig", "trimul_sig6", "trimul_ln_fused",
    "trimul_t1_lofi", "t1_ln_nogb", "trimul_t1_xn8", "trimul_t1_wpair",
    "trimul_t1split", "trimul_t1_stats",
})
print(json.dumps({"start": A.case, "B": B, "S": S, "grid": list(grid), "gwrp4": p4}), flush=True)
TT.T1_OR_STATS[:] = [0, 0]
with T.levers(levers):
    outs = TT.fused_in_ln_or(
        d_z, d_lnw, d_lnb, d_wp, d_wg, d_wgo, ckc_lo, grid, d_pi, d_pj,
        mask=d_mask, eps=EPS, b8=True, g8=True, fg=True, sp=True,
        mask01=True, b8_near=True, no_gb=1, xn8=True, wpair=True, gwrp4=p4,
    )
    assert outs is not None, f"declined {TT.T1_OR_STATS}"
    ttnn.synchronize_device(dev)

# Quick fp64 check on z_out and a
z_or_ref = z_t.double() + pj_t.double().unsqueeze(2) * pi_t.double().unsqueeze(1)
mu = z_or_ref.mean(dim=-1, keepdim=True)
xc = z_or_ref - mu
xn_ref = xc * torch.rsqrt(xc.pow(2).mean(dim=-1, keepdim=True) + EPS)
xn_g = xn_ref * gamma.double().view(1, 1, 1, C)
p_ref, g_ref = xn_g @ p_in.double(), xn_g @ g_in.double()
ab_ref = p_ref * torch.sigmoid(g_ref)
a_ref = ab_ref[..., :H].permute(0, 3, 1, 2)
b_ref = ab_ref[..., H:].permute(0, 3, 1, 2)
go_ref = xn_g @ g_out.double()


def rel_rms(t, ref64):
    a = ttnn.to_torch(t).double()
    d = a - ref64
    return round(float(torch.sqrt((d * d).mean()) / torch.sqrt((ref64 * ref64).mean()).clamp(min=1e-12)), 6)


res = {
    "case": A.case,
    "ok": True,
    "t1_or_stats": list(TT.T1_OR_STATS),
    "rel_rms_fp64": {
        "a": rel_rms(outs[0], a_ref),
        "b": rel_rms(outs[1], b_ref),
        "g_out": rel_rms(outs[2], go_ref),
        "z_out": rel_rms(outs[3], z_or_ref),
    },
}
print(json.dumps(res), flush=True)
