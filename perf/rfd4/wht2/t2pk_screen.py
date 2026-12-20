"""Wormhole 352 b4 T2PK screen for rfn-wh-t2 (`t2_ln_nogb`, `t2_lofi`, `t2_retile_batch`).

Screens each lever individually and combined under EXACT WH_NORMAL_LEVERS with zero-bias LayerNorm and
non-unit gamma (matching RFD4 checkpoint range 0.3..2.1), measuring ms/call, s/d equiv, bit-equality,
and rel_rms vs float64.

usage: TT_VISIBLE_DEVICES=<chip> timeout 360 python perf/rfd4/wht2/t2pk_screen.py --out f.jsonl
"""
import argparse, json, statistics, sys, time
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[3]))
sys.path.append(str(Path(__file__).resolve().parents[2]))

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=352)
ap.add_argument("--b", type=int, default=4)
ap.add_argument("--reps", type=int, default=12)
ap.add_argument("--rounds", type=int, default=4)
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
# Match RFD4 checkpoint: norm_out.bias is zero, gamma spans ~0.3..2.1.
gamh = (1.1 + 0.35 * torch.randn(1, K, generator=gen)).clamp(0.31, 2.14).to(torch.bfloat16)
beth = torch.zeros(1, K, dtype=torch.bfloat16)

x64 = x.to(torch.float64)
mu64 = x64.mean(dim=-1, keepdim=True)
var64 = ((x64 - mu64) ** 2).mean(dim=-1, keepdim=True)
xn64 = (x64 - mu64) * torch.rsqrt(var64 + 1e-5) * gamh.to(torch.float64)
ref64 = zh.to(torch.float64) + (xn64 @ wh.to(torch.float64)) * torch.sigmoid(gh.to(torch.float64))

xdt = ttnn.bfloat8_b
xcm = up(x.permute(0, 3, 1, 2), xdt)
xo = ttnn.allocate_tensor_on_device(ttnn.Shape([B, n, n, K]), xdt, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
g = up(gh, ttnn.bfloat8_b)
w_base = up(wh)
w_nogb = up(TT.t2_host_weights(wh, gamh), w_base.dtype)
gamma, beta = up(gamh), up(beth)

KNOBS = ("T2_SBW", "T2_PSIG_FIRST", "T2_LN_BATCH", "T2_LN_BLK", "T2_LN_FUSED",
         "T2PK_MB", "T2PK_IN", "T2_LOFI_WH", "T2_RETILE_BATCH")
DEFS = {k: getattr(TT, k) for k in KNOBS}

# (name, cfg, no_gb)
ARMS = [
    ("base",             {"T2PK_MB": 2, "T2PK_IN": 2, "T2_LOFI_WH": False, "T2_RETILE_BATCH": 0}, False),
    ("nogb",             {"T2PK_MB": 2, "T2PK_IN": 2, "T2_LOFI_WH": False, "T2_RETILE_BATCH": 0}, True),
    ("lofi",             {"T2PK_MB": 2, "T2PK_IN": 2, "T2_LOFI_WH": True,  "T2_RETILE_BATCH": 0}, False),
    ("retile",           {"T2PK_MB": 2, "T2PK_IN": 2, "T2_LOFI_WH": False, "T2_RETILE_BATCH": 1}, False),
    ("nogb_retile",      {"T2PK_MB": 2, "T2PK_IN": 2, "T2_LOFI_WH": False, "T2_RETILE_BATCH": 1}, True),
    ("nogb_lofi",        {"T2PK_MB": 2, "T2PK_IN": 2, "T2_LOFI_WH": True,  "T2_RETILE_BATCH": 0}, True),
    ("all3",             {"T2PK_MB": 2, "T2PK_IN": 2, "T2_LOFI_WH": True,  "T2_RETILE_BATCH": 1}, True),
    ("all3_sbw4",        {"T2PK_MB": 2, "T2PK_IN": 2, "T2_LOFI_WH": True,  "T2_RETILE_BATCH": 1, "T2_SBW": 4}, True),
    ("all3_sbw2",        {"T2PK_MB": 2, "T2PK_IN": 2, "T2_LOFI_WH": True,  "T2_RETILE_BATCH": 1, "T2_SBW": 2}, True),
    ("nogb_retile_sbw4", {"T2PK_MB": 2, "T2PK_IN": 2, "T2_LOFI_WH": False, "T2_RETILE_BATCH": 1, "T2_SBW": 4}, True),
    ("all3_pf0",         {"T2PK_MB": 2, "T2PK_IN": 2, "T2_LOFI_WH": True,  "T2_RETILE_BATCH": 1, "T2_PSIG_FIRST": False}, True),
]


def run_arm(z, cfg, no_gb, stats=None):
    for k, v in DEFS.items():
        setattr(TT, k, cfg.get(k, v))
    try:
        r = TT.fused_tail_ln(xo, gamma, beta, w_nogb if no_gb else w_base, g, z, ckc, grid,
                             stream16=True, stats=stats, xcm=xcm, no_gb=no_gb)
        assert r is not None, f"T2 declined ({cfg}, no_gb={no_gb}): {dict(TT.T2PK_WHY)} {dict(TT.REJECTS)}"
        return r
    finally:
        for k, v in DEFS.items():
            setattr(TT, k, v)


emit({"start": True, "n": n, "b": B, "grid": grid, "arch": T.arch_name(), "ckc": [str(c) for c in ckc]})

with T.lever_scope(WH_NORMAL_LEVERS):
    TT.set_t2(True)
    # 1. Parity vs float64 and bit-equality vs base.
    parity = {}
    ref_t = None
    for name, cfg, no_gb in ARMS:
        z = up(zh)
        run_arm(z, cfg, no_gb)
        ttnn.synchronize_device(dev)
        ht = ttnn.to_torch(z).float()
        ttnn.deallocate(z)
        assert torch.isfinite(ht).all(), f"non-finite output in {name}"
        if ref_t is None:
            ref_t = ht
        err64 = (ht.double() - ref64).pow(2).mean().sqrt().item() / ref64.pow(2).mean().sqrt().item()
        # Update-only rel_rms (z subtracted) isolates T2's own arithmetic error from resid magnitude.
        upd_ref = ref64 - zh.to(torch.float64)
        upd_got = ht.double() - zh.to(torch.float64)
        upd_err64 = (upd_got - upd_ref).pow(2).mean().sqrt().item() / upd_ref.pow(2).mean().sqrt().item()
        parity[name] = {
            "bit_equal": bool(torch.equal(ref_t, ht)),
            "max_abs": round(float((ref_t - ht).abs().max()), 6),
            "rel_rms_fp64": round(err64, 6),
            "upd_rel_rms_fp64": round(upd_err64, 6),
        }
        emit({"parity": name, **parity[name]})

    # 2. T2STATS compile + finite check with no_gb + retile_batch.
    st_buf = ttnn.allocate_tensor_on_device(
        ttnn.Shape([B, n, n // 32, 64]), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
    z_st = up(zh)
    run_arm(z_st, {"T2PK_MB": 2, "T2PK_IN": 2, "T2_LOFI_WH": False, "T2_RETILE_BATCH": 1}, True, stats=st_buf)
    ttnn.synchronize_device(dev)
    st_ok = bool(torch.isfinite(ttnn.to_torch(st_buf).float()).all())
    z_st_ok = bool(torch.isfinite(ttnn.to_torch(z_st).float()).all())
    ttnn.deallocate(st_buf)
    ttnn.deallocate(z_st)
    emit({"t2stats_nogb_retile_ok": st_ok and z_st_ok, "stats_finite": st_ok, "z_finite": z_st_ok})

    # 3. Interleaved timing rounds.
    zt = up(zh)
    res = {name: [] for name, *_ in ARMS}
    for r in range(A.rounds):
        order = ARMS if r % 2 == 0 else list(reversed(ARMS))
        for name, cfg, no_gb in order:
            ms = timed(lambda c=cfg, ng=no_gb: run_arm(zt, c, ng))
            res[name].append(ms)
        emit({"round": r, "ms": {k: v[-1] for k, v in res.items()}})
    ttnn.deallocate(zt)

    med = {k: round(statistics.median(v), 4) for k, v in res.items()}
    calls_per_design = 14 * 180 / B
    base_ms = med["base"]
    summary = {}
    for name, *_ in ARMS:
        m = med[name]
        summary[name] = {
            "med_ms": m,
            "delta_ms": round(m - base_ms, 4),
            "delta_s_per_design": round((m - base_ms) * calls_per_design / 1000.0, 4),
            "all_ms": res[name],
            **parity[name],
        }
    emit({"summary": True, "calls_per_design": calls_per_design, "arms": summary})
