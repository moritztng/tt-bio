"""Wormhole 352 b4 bfp8 T2PK focused screen v3 for rfn-wh-t2.

Verifies the exact winning stack (`t2_ln_nogb + t2_retile_batch + t2_sbw4`, HiFi4) vs `base`,
compares `t2_lofi` on top at `sbw=4`, checks shifted-mean parity and T2STATS compatibility,
and measures `T2_ABL` on `z8_nogb_retile_sbw4`.
"""
import argparse, json, statistics, sys, time
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[3]))
sys.path.append(str(Path(__file__).resolve().parents[2]))

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=352)
ap.add_argument("--b", type=int, default=4)
ap.add_argument("--reps", type=int, default=12)
ap.add_argument("--rounds", type=int, default=3)
ap.add_argument("--out")
A = ap.parse_args()

from tt_bio.main import ensure_p300_mesh_descriptor
ensure_p300_mesh_descriptor()
import torch, ttnn
from tt_bio import tenstorrent as T, trimul_tail as TT, mm_generic as MG
from tt_bio.rfd4.trunk import WH_NORMAL_LEVERS, compute_kernel_config

dev = T.get_device()
ckc = MG.ckc_args(T.trunk_compute_kernel_config(compute_kernel_config()))
grid = tuple(T.COMPUTE_GRID_MAIN)
B, n, K, N = A.b, A.n, 256, 384


def up(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT):
    return ttnn.from_torch(t.contiguous(), dtype=dtype, layout=layout, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)


def emit(rec):
    line = json.dumps(rec)
    print(line, flush=True)
    if A.out:
        with open(A.out, "a") as f:
            f.write(line + "\n")


def timed(f):
    f()
    ttnn.synchronize_device(dev)
    ms = []
    for _ in range(A.reps):
        t0 = time.perf_counter()
        f()
        ttnn.synchronize_device(dev)
        ms.append((time.perf_counter() - t0) * 1e3)
    return round(statistics.median(ms), 4)


gen = torch.Generator().manual_seed(n * 31 + B)
x = (torch.randn(B, n, n, K, generator=gen) * 2.0 + torch.randn(B, n, n, 1, generator=gen)).to(torch.bfloat16)
zh = torch.randn(B, n, n, N, generator=gen).to(torch.bfloat16)
gh = torch.randn(B, n, n, N, generator=gen).to(torch.bfloat16)
wh = (torch.randn(K, N, generator=gen) / (K ** 0.5)).to(torch.bfloat16)
gamh = (1.1 + 0.35 * torch.randn(1, K, generator=gen)).clamp(0.31, 2.14).to(torch.bfloat16)
beth = torch.zeros(1, K, dtype=torch.bfloat16)


def make_ref(xt):
    x64 = xt.to(torch.float64)
    mu64 = x64.mean(dim=-1, keepdim=True)
    var64 = ((x64 - mu64) ** 2).mean(dim=-1, keepdim=True)
    xn64 = (x64 - mu64) * torch.rsqrt(var64 + 1e-5) * gamh.to(torch.float64)
    return zh.to(torch.float64) + (xn64 @ wh.to(torch.float64)) * torch.sigmoid(gh.to(torch.float64))


ref64 = make_ref(x)
xdt = ttnn.bfloat8_b
xcm = up(x.permute(0, 3, 1, 2), xdt)
xo = ttnn.allocate_tensor_on_device(ttnn.Shape([B, n, n, K]), xdt, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
g = up(gh, ttnn.bfloat8_b)
w_base = up(wh)
w_nogb = up(TT.t2_host_weights(wh, gamh), w_base.dtype)
gamma, beta = up(gamh), up(beth)

KNOBS = ("T2_SBW", "T2_LOFI_WH", "T2_RETILE_BATCH", "T2_ABL", "T2_LN_NO_GB")
DEFS = {k: getattr(TT, k) for k in KNOBS}

ARMS = [
    ("z8_base",              {"T2_SBW": None, "T2_LOFI_WH": False, "T2_RETILE_BATCH": 0}, False),
    ("z8_base_sbw4",         {"T2_SBW": 4,    "T2_LOFI_WH": False, "T2_RETILE_BATCH": 0}, False),
    ("z8_nogb_sbw4",         {"T2_SBW": 4,    "T2_LOFI_WH": False, "T2_RETILE_BATCH": 0}, True),
    ("z8_nogb_retile_sbw4",  {"T2_SBW": 4,    "T2_LOFI_WH": False, "T2_RETILE_BATCH": 1}, True),
    ("z8_all3_sbw4",         {"T2_SBW": 4,    "T2_LOFI_WH": True,  "T2_RETILE_BATCH": 1}, True),
    ("z8_nogb_retile_sbw1",  {"T2_SBW": 1,    "T2_LOFI_WH": False, "T2_RETILE_BATCH": 1}, True),
]

ABL_ARMS = [
    ("abl_none",       0),
    ("abl_no_ln",      1),
    ("abl_no_mm",      2),
    ("abl_no_epi",     8),
    ("abl_no_sig",     16),
    ("abl_no_ln_mm",   3),
    ("abl_no_ln_mm_e", 11),
    ("abl_nowrite",    32),
    ("abl_noread",     64),
]


def run_arm(z, xcm_t, cfg, no_gb, stats=None):
    for k, v in DEFS.items():
        setattr(TT, k, cfg.get(k, v))
    try:
        r = TT.fused_tail_ln(xo, gamma, beta, w_nogb if no_gb else w_base, g, z, ckc, grid,
                             stream16=True, stats=stats, xcm=xcm_t, no_gb=no_gb)
        assert r is not None, f"T2 declined ({cfg}, no_gb={no_gb}): {dict(TT.T2PK_WHY)} {dict(TT.REJECTS)}"
        return r
    finally:
        for k, v in DEFS.items():
            setattr(TT, k, v)


def check_parity(name, z, xcm_t, cfg, no_gb, ref_fp64, ref_ht=None):
    run_arm(z, xcm_t, cfg, no_gb)
    ttnn.synchronize_device(dev)
    ht = ttnn.to_torch(z).float()
    assert torch.isfinite(ht).all(), f"non-finite output in {name}"
    err64 = (ht.double() - ref_fp64).pow(2).mean().sqrt().item() / ref_fp64.pow(2).mean().sqrt().item()
    upd_ref = ref_fp64 - zh.to(torch.float64)
    upd_got = ht.double() - zh.to(torch.float64)
    upd_err64 = (upd_got - upd_ref).pow(2).mean().sqrt().item() / upd_ref.pow(2).mean().sqrt().item()
    out = {
        "bit_equal": None if ref_ht is None else bool(torch.equal(ref_ht, ht)),
        "max_abs": None if ref_ht is None else round(float((ref_ht - ht).abs().max()), 6),
        "rel_rms_fp64": round(err64, 6),
        "upd_rel_rms_fp64": round(upd_err64, 6),
    }
    return ht, out


emit({"start": True, "n": n, "b": B, "grid": grid, "arch": T.arch_name(), "ckc": [str(c) for c in ckc]})

with T.lever_scope(WH_NORMAL_LEVERS):
    TT.set_t2(True)
    # 1. Parity
    parity = {}
    ref_ht = None
    for name, cfg, no_gb in ARMS:
        z = up(zh, ttnn.bfloat8_b)
        ht, p = check_parity(name, z, xcm, cfg, no_gb, ref64, ref_ht)
        ttnn.deallocate(z)
        if ref_ht is None:
            ref_ht = ht
        parity[name] = p
        emit({"parity": name, **p})

    # 2. Shifted-mean (mean=10) parity for base vs nogb_retile_sbw4
    xs = (x.float() + 10.0).to(torch.bfloat16)
    xcm_s = up(xs.permute(0, 3, 1, 2), xdt)
    refs = make_ref(xs)
    for name, cfg, no_gb in (ARMS[0], ARMS[3]):
        z = up(zh, ttnn.bfloat8_b)
        _, p = check_parity(f"shift10_{name}", z, xcm_s, cfg, no_gb, refs)
        ttnn.deallocate(z)
        emit({"shift10_parity": name, **p})
    ttnn.deallocate(xcm_s)

    # 3. T2STATS compile + finiteness with nogb + retile_batch + sbw4
    st_shape = [B, n, n // 32, 64]
    st_t = ttnn.allocate_tensor_on_device(ttnn.Shape(st_shape), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, dev,
                                          ttnn.DRAM_MEMORY_CONFIG)
    z_st = up(zh, ttnn.bfloat8_b)
    run_arm(z_st, xcm, ARMS[3][1], True, stats=st_t)
    ttnn.synchronize_device(dev)
    st_ok = bool(torch.isfinite(ttnn.to_torch(st_t).float()).all())
    z_st_ok = bool(torch.isfinite(ttnn.to_torch(z_st).float()).all())
    ttnn.deallocate(st_t)
    ttnn.deallocate(z_st)
    emit({"t2stats_nogb_retile_sbw4_ok": st_ok and z_st_ok, "stats_finite": st_ok, "z_finite": z_st_ok})

    # 4. Interleaved timing rounds
    zt = up(zh, ttnn.bfloat8_b)
    res = {name: [] for name, *_ in ARMS}
    for r in range(A.rounds):
        order = ARMS if r % 2 == 0 else list(reversed(ARMS))
        for name, cfg, no_gb in order:
            ms = timed(lambda c=cfg, ng=no_gb: run_arm(zt, xcm, c, ng))
            res[name].append(ms)
        emit({"round": r, "ms": {k: v[-1] for k, v in res.items()}})

    # 5. T2_ABL breakdown on z8_nogb_retile_sbw4
    abl_res = {name: [] for name, _ in ABL_ARMS}
    for r in range(2):
        order = ABL_ARMS if r % 2 == 0 else list(reversed(ABL_ARMS))
        for name, abl in order:
            cfg = {"T2_SBW": 4, "T2_LOFI_WH": False, "T2_RETILE_BATCH": 1, "T2_ABL": abl}
            ms = timed(lambda c=cfg: run_arm(zt, xcm, c, True))
            abl_res[name].append(ms)
        emit({"abl_round": r, "ms": {k: v[-1] for k, v in abl_res.items()}})
    ttnn.deallocate(zt)

    med = {k: round(statistics.median(v), 4) for k, v in res.items()}
    calls_per_design = 14 * 180 / B
    base_ms = med["z8_base"]
    summary = {
        name: {
            "med_ms": med[name],
            "delta_ms": round(med[name] - base_ms, 4),
            "delta_s_per_design": round((med[name] - base_ms) * calls_per_design / 1000.0, 4),
            "all_ms": res[name],
            **parity[name],
        }
        for name, *_ in ARMS
    }
    abl_med = {k: round(statistics.median(v), 4) for k, v in abl_res.items()}
    emit({"summary": True, "calls_per_design": calls_per_design, "arms": summary, "abl_nogb_retile_sbw4": abl_med})
