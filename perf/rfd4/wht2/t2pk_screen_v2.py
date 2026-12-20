"""Wormhole 352 b4 T2PK diagnostic screen v2 for rfn-wh-t2.

Fixes screen v1's z dtype (uses bfloat8_b to match production mask_at_mix_z8 at 336 b4 in 352),
logs exact compiled _build_t2 config per arm, isolates why nogb regressed +0.474 ms on bf16 z,
and measures T2_ABL breakdown on bfp8 z.

usage: TT_VISIBLE_DEVICES=<chip> timeout 420 python perf/rfd4/wht2/t2pk_screen_v2.py --out f.jsonl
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


# Capture exact compiled _build_t2 parameters per arm.
BUILT = {}
_orig_build_t2 = TT._build_t2


def _spy_build_t2(x, ln_w, ln_b, wp, g, resid, grid, ckc, block, eps, wg=None, moved=None, ex=None, fold=False,
                  rot=False, copy=None, stats=None, ln_batch=False, pace=(0, 0, 0), retile=None, retile_in=None,
                  ln_fused=0, ln_blk=1, no_gb=False, retile_batch=False):
    BUILT["last"] = {
        "z_dtype": str(resid.dtype),
        "x_dtype": str(x.dtype),
        "g_dtype": str(g.dtype),
        "mb": int(block[0]),
        "sbw": int(block[4]),
        "ln_batch": bool(ln_batch),
        "ln_fused": int(ln_fused),
        "ln_blk": int(ln_blk),
        "retile_in": None if retile_in is None else int(retile_in),
        "retile_batch": bool(retile_batch),
        "no_gb": bool(no_gb),
        "mmfid": str(TT.t2_mm_fid(K // 32, N // 32, wg is not None)),
        "psig": int(TT._t2_psig(wg is not None, fold, copy is not None, 0)),
        "psig_first": bool(TT._t2_psig_first(TT._t2_psig(wg is not None, fold, copy is not None, 0), retile)),
        "mcast": bool(TT._t2_mcast(K // 32, N // 32, wg is not None, 0, grid, B * n * n)),
        "abl": int(TT.T2_ABL),
    }
    return _orig_build_t2(x, ln_w, ln_b, wp, g, resid, grid, ckc, block, eps, wg=wg, moved=moved, ex=ex, fold=fold,
                          rot=rot, copy=copy, stats=stats, ln_batch=ln_batch, pace=pace, retile=retile,
                          retile_in=retile_in, ln_fused=ln_fused, ln_blk=ln_blk, no_gb=no_gb,
                          retile_batch=retile_batch)


TT._build_t2 = _spy_build_t2

gen = torch.Generator().manual_seed(n * 31 + B)
x = (torch.randn(B, n, n, K, generator=gen) * 2.0 + torch.randn(B, n, n, 1, generator=gen)).to(torch.bfloat16)
zh = torch.randn(B, n, n, N, generator=gen).to(torch.bfloat16)
gh = torch.randn(B, n, n, N, generator=gen).to(torch.bfloat16)
wh = (torch.randn(K, N, generator=gen) / (K ** 0.5)).to(torch.bfloat16)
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
         "T2PK_MB", "T2PK_IN", "T2_LOFI_WH", "T2_RETILE_BATCH", "T2_ABL")
DEFS = {k: getattr(TT, k) for k in KNOBS}

# (name, cfg, no_gb, z_dtype)
ARMS_Z8 = [
    ("z8_base",          {"T2PK_MB": 2, "T2PK_IN": 2, "T2_LOFI_WH": False, "T2_RETILE_BATCH": 0}, False),
    ("z8_base_lnf1",     {"T2PK_MB": 2, "T2PK_IN": 2, "T2_LOFI_WH": False, "T2_RETILE_BATCH": 0, "T2_LN_FUSED": 1}, False),
    ("z8_base_lnf0",     {"T2PK_MB": 2, "T2PK_IN": 2, "T2_LOFI_WH": False, "T2_RETILE_BATCH": 0, "T2_LN_FUSED": 0}, False),
    ("z8_base_lnb0",     {"T2PK_MB": 2, "T2PK_IN": 2, "T2_LOFI_WH": False, "T2_RETILE_BATCH": 0, "T2_LN_BATCH": False, "T2_LN_FUSED": False}, False),
    ("z8_base_rin1",     {"T2PK_MB": 2, "T2PK_IN": 1, "T2_LOFI_WH": False, "T2_RETILE_BATCH": 0}, False),
    ("z8_nogb",          {"T2PK_MB": 2, "T2PK_IN": 2, "T2_LOFI_WH": False, "T2_RETILE_BATCH": 0}, True),
    ("z8_nogb_rin1",     {"T2PK_MB": 2, "T2PK_IN": 1, "T2_LOFI_WH": False, "T2_RETILE_BATCH": 0}, True),
    ("z8_nogb_lnb0",     {"T2PK_MB": 2, "T2PK_IN": 2, "T2_LOFI_WH": False, "T2_RETILE_BATCH": 0, "T2_LN_BATCH": False, "T2_LN_FUSED": False}, True),
    ("z8_lofi",          {"T2PK_MB": 2, "T2PK_IN": 2, "T2_LOFI_WH": True,  "T2_RETILE_BATCH": 0}, False),
    ("z8_retile",        {"T2PK_MB": 2, "T2PK_IN": 2, "T2_LOFI_WH": False, "T2_RETILE_BATCH": 1}, False),
    ("z8_nogb_lofi",     {"T2PK_MB": 2, "T2PK_IN": 2, "T2_LOFI_WH": True,  "T2_RETILE_BATCH": 0}, True),
    ("z8_nogb_retile",   {"T2PK_MB": 2, "T2PK_IN": 2, "T2_LOFI_WH": False, "T2_RETILE_BATCH": 1}, True),
    ("z8_all3",          {"T2PK_MB": 2, "T2PK_IN": 2, "T2_LOFI_WH": True,  "T2_RETILE_BATCH": 1}, True),
    ("z8_all3_sbw2",     {"T2PK_MB": 2, "T2PK_IN": 2, "T2_LOFI_WH": True,  "T2_RETILE_BATCH": 1, "T2_SBW": 2}, True),
    ("z8_all3_sbw4",     {"T2PK_MB": 2, "T2PK_IN": 2, "T2_LOFI_WH": True,  "T2_RETILE_BATCH": 1, "T2_SBW": 4}, True),
    ("z8_base_sbw2",     {"T2PK_MB": 2, "T2PK_IN": 2, "T2_LOFI_WH": False, "T2_RETILE_BATCH": 0, "T2_SBW": 2}, False),
    ("z8_base_sbw4",     {"T2PK_MB": 2, "T2PK_IN": 2, "T2_LOFI_WH": False, "T2_RETILE_BATCH": 0, "T2_SBW": 4}, False),
    ("z8_all3_pf0",      {"T2PK_MB": 2, "T2PK_IN": 2, "T2_LOFI_WH": True,  "T2_RETILE_BATCH": 1, "T2_PSIG_FIRST": False}, True),
]

# Ablation breakdown on z8_base (timing only).
ABL_ARMS = [
    ("abl_none",       0),
    ("abl_no_ln",      1),
    ("abl_no_mm",      2),
    ("abl_no_epi",     8),
    ("abl_no_sig",     16),
    ("abl_no_ln_mm",   3),
    ("abl_no_ln_mm_e", 11),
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
    # 1. Parity + build spy on bfp8 z.
    parity = {}
    configs = {}
    ref_t = None
    for name, cfg, no_gb in ARMS_Z8:
        BUILT.pop("last", None)
        z = up(zh, ttnn.bfloat8_b)
        run_arm(z, cfg, no_gb)
        ttnn.synchronize_device(dev)
        configs[name] = BUILT.get("last")
        ht = ttnn.to_torch(z).float()
        ttnn.deallocate(z)
        assert torch.isfinite(ht).all(), f"non-finite output in {name}"
        if ref_t is None:
            ref_t = ht
        err64 = (ht.double() - ref64).pow(2).mean().sqrt().item() / ref64.pow(2).mean().sqrt().item()
        upd_ref = ref64 - zh.to(torch.float64)
        upd_got = ht.double() - zh.to(torch.float64)
        upd_err64 = (upd_got - upd_ref).pow(2).mean().sqrt().item() / upd_ref.pow(2).mean().sqrt().item()
        parity[name] = {
            "bit_equal": bool(torch.equal(ref_t, ht)),
            "max_abs": round(float((ref_t - ht).abs().max()), 6),
            "rel_rms_fp64": round(err64, 6),
            "upd_rel_rms_fp64": round(upd_err64, 6),
        }
        emit({"parity": name, **parity[name], "cfg": configs[name]})

    # 2. Interleaved timing rounds on bfp8 z.
    zt = up(zh, ttnn.bfloat8_b)
    res = {name: [] for name, *_ in ARMS_Z8}
    for r in range(A.rounds):
        order = ARMS_Z8 if r % 2 == 0 else list(reversed(ARMS_Z8))
        for name, cfg, no_gb in order:
            ms = timed(lambda c=cfg, ng=no_gb: run_arm(zt, c, ng))
            res[name].append(ms)
        emit({"round": r, "ms": {k: v[-1] for k, v in res.items()}})

    # 3. Ablation breakdown on bfp8 z (2 rounds).
    abl_res = {name: [] for name, _ in ABL_ARMS}
    for r in range(2):
        order = ABL_ARMS if r % 2 == 0 else list(reversed(ABL_ARMS))
        for name, abl in order:
            cfg = {"T2PK_MB": 2, "T2PK_IN": 2, "T2_LOFI_WH": False, "T2_RETILE_BATCH": 0, "T2_ABL": abl}
            ms = timed(lambda c=cfg: run_arm(zt, c, False))
            abl_res[name].append(ms)
        emit({"abl_round": r, "ms": {k: v[-1] for k, v in abl_res.items()}})
    ttnn.deallocate(zt)

    # 4. Also check bf16 z base vs base_lnf1 vs nogb (2 rounds) to explain screen v1.
    bf16_arms = [
        ("bf16_base",      {"T2PK_MB": 2, "T2PK_IN": 2, "T2_LOFI_WH": False, "T2_RETILE_BATCH": 0}, False),
        ("bf16_base_lnf1", {"T2PK_MB": 2, "T2PK_IN": 2, "T2_LOFI_WH": False, "T2_RETILE_BATCH": 0, "T2_LN_FUSED": 1}, False),
        ("bf16_nogb",      {"T2PK_MB": 2, "T2PK_IN": 2, "T2_LOFI_WH": False, "T2_RETILE_BATCH": 0}, True),
    ]
    zt16 = up(zh, ttnn.bfloat16)
    bf16_cfgs = {}
    bf16_res = {name: [] for name, *_ in bf16_arms}
    for r in range(2):
        order = bf16_arms if r % 2 == 0 else list(reversed(bf16_arms))
        for name, cfg, no_gb in order:
            BUILT.pop("last", None)
            ms = timed(lambda c=cfg, ng=no_gb: run_arm(zt16, c, ng))
            if r == 0:
                bf16_cfgs[name] = BUILT.get("last")
            bf16_res[name].append(ms)
    ttnn.deallocate(zt16)
    emit({"bf16_check": {k: {"med_ms": round(statistics.median(v), 4), "all_ms": v, "cfg": bf16_cfgs.get(k)}
                         for k, v in bf16_res.items()}})

    med = {k: round(statistics.median(v), 4) for k, v in res.items()}
    calls_per_design = 14 * 180 / B
    base_ms = med["z8_base"]
    summary = {}
    for name, *_ in ARMS_Z8:
        m = med[name]
        summary[name] = {
            "med_ms": m,
            "delta_ms": round(m - base_ms, 4),
            "delta_s_per_design": round((m - base_ms) * calls_per_design / 1000.0, 4),
            "all_ms": res[name],
            **parity[name],
            "cfg": configs[name],
        }
    abl_med = {k: round(statistics.median(v), 4) for k, v in abl_res.items()}
    emit({"summary": True, "calls_per_design": calls_per_design, "arms": summary, "abl": abl_med})
