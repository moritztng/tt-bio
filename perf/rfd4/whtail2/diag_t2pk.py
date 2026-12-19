"""Stage-1 T2PK ablation + reader-overlap + z8 screen on Wormhole 352 b4 under EXACT WH_NORMAL_LEVERS.

Measures:
  1. Exact stage ablation of shipped T2PK (z=bf16): compute-only, no-read, no-write, no-retile, io-only, no-gemm.
  2. Bit-exact t2pk_reader_overlap levers (T2_ROVL bits + T2PK_IN + SBW + T2_ZW early push), every arm checked
     bit-for-bit against shipped pk_base and fp64 rel_rms.
  3. t2pk_z8 (z=bfp8) standalone timing + fp64 parity (base, rovl_all, Mb=4 check).

usage: TT_VISIBLE_DEVICES=<chip> timeout 260 python perf/rfd4/whtail2/diag_t2pk.py --out f.jsonl
"""
import argparse, json, statistics, sys, time
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[3]))
sys.path.append(str(Path(__file__).resolve().parents[2]))

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=352)
ap.add_argument("--b", type=int, default=4)
ap.add_argument("--reps", type=int, default=8)
ap.add_argument("--rounds", type=int, default=2)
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
K, N = 256, 384
B, n = A.b, A.n


def up(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT):
    return ttnn.from_torch(t.contiguous(), dtype=dtype, layout=layout, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)


def emit(rec):
    line = json.dumps(rec)
    print(line, flush=True)
    if A.out:
        with open(A.out, "a") as f:
            f.write(line + "\n")


def timed(f, reps=A.reps):
    f(); ttnn.synchronize_device(dev)
    ms = []
    for _ in range(reps):
        t0 = time.perf_counter()
        f(); ttnn.synchronize_device(dev)
        ms.append((time.perf_counter() - t0) * 1e3)
    return round(statistics.median(ms), 4), round(min(ms), 4)


emit({"start": True, "n": n, "b": B, "grid": grid, "arch": T.arch_name(), "ckc": [str(c) for c in ckc]})

gen = torch.Generator().manual_seed(n * 19 + B)
x = (torch.randn(B, n, n, K, generator=gen) * 2 + torch.randn(B, n, n, 1, generator=gen)).to(torch.bfloat16)
zh = torch.randn(B, n, n, N, generator=gen).to(torch.bfloat16)
gh = torch.randn(B, n, n, N, generator=gen).to(torch.bfloat16)
wh = (torch.randn(K, N, generator=gen) / K ** 0.5).to(torch.bfloat16)
gamh = (1 + 0.1 * torch.randn(1, K, generator=gen)).to(torch.bfloat16)
beth = (0.1 * torch.randn(1, K, generator=gen)).to(torch.bfloat16)

x64 = x.to(torch.float64)
mu64 = x64.mean(dim=-1, keepdim=True)
var64 = ((x64 - mu64) ** 2).mean(dim=-1, keepdim=True)
xn64 = (x64 - mu64) * torch.rsqrt(var64 + 1e-5) * gamh.to(torch.float64) + beth.to(torch.float64)
ref64 = zh.to(torch.float64) + (xn64 @ wh.to(torch.float64)) * torch.sigmoid(gh.to(torch.float64))
ref_norm = float(ref64.norm())

xdt = ttnn.bfloat8_b if B > 1 else ttnn.bfloat16
xcm = up(x.permute(0, 3, 1, 2), xdt)
xo = ttnn.allocate_tensor_on_device(ttnn.Shape([B, n, n, K]), xdt, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
g = up(gh, ttnn.bfloat8_b)
w = up(wh)
gamma, beta = up(gamh), up(beth)

KNOBS = ("T2_ABL", "T2_ROVL", "T2PK_IN", "T2PK_MB", "T2_SBW", "T2_PSIG_FIRST", "T2_ZW", "T2_LN_FUSED")
DEFS = {k: getattr(TT, k) for k in KNOBS}


def run_cfg(z, cfg):
    for k, v in DEFS.items():
        setattr(TT, k, cfg.get(k, v))
    try:
        r = TT.fused_tail_ln(xo, gamma, beta, w, g, z, ckc, grid, stream16=True, stats=None, xcm=xcm)
        if r is None:
            return None
        return r
    finally:
        for k, v in DEFS.items():
            setattr(TT, k, v)


# 1. Stage ablations (bf16 z, shipped WH_NORMAL_LEVERS)
ABL_ARMS = [
    ("pk_base", {}),
    ("abl_comp_only", {"T2_ABL": 96}),
    ("abl_noread", {"T2_ABL": 64}),
    ("abl_nowrite", {"T2_ABL": 32}),
    ("abl_noretile", {"T2_ABL": 128}),
    ("abl_comp_noretile", {"T2_ABL": 224}),
    ("abl_io_only", {"T2_ABL": 155}),
    ("abl_nogemm", {"T2_ABL": 2}),
]

# 2. Bit-exact reader-overlap levers (bf16 z)
ROVL_ARMS = [
    ("pk_base", {}),
    ("rovl_bank", {"T2_ROVL": 1}),
    ("rovl_split_gz", {"T2_ROVL": 2}),
    ("rovl_xchunk", {"T2_ROVL": 4}),
    ("rovl_epop", {"T2_ROVL": 16}),
    ("rovl_in4", {"T2PK_IN": 4}),
    ("rovl_xpref", {"T2PK_IN": 8, "T2_ROVL": 8 | 64}),
    ("rovl_bank_split_epop", {"T2PK_IN": 4, "T2_ROVL": 1 | 2 | 16}),
    ("rovl_all_nochunk", {"T2PK_IN": 8, "T2_ROVL": 1 | 2 | 8 | 16 | 64}),
    ("rovl_all", {"T2PK_IN": 8, "T2_ROVL": 1 | 2 | 4 | 8 | 16 | 64}),
    ("rovl_zw_early", {"T2_ZW": True, "T2_ROVL": 1 | 32}),
    ("sbw2_pf1_rovl", {"T2_SBW": 2, "T2_PSIG_FIRST": True, "T2PK_IN": 8, "T2_ROVL": 1 | 2 | 8 | 16 | 64}),
    ("sbw4_pf0_rovl", {"T2_SBW": 4, "T2_PSIG_FIRST": False, "T2PK_IN": 8, "T2_ROVL": 1 | 2 | 8 | 16 | 64}),
]

# 3. t2pk_z8 (bfp8 z)
Z8_ARMS = [
    ("z8_base", {}),
    ("z8_rovl_all", {"T2PK_IN": 8, "T2_ROVL": 1 | 2 | 8 | 16}),
    ("z8_rovl_bank_split", {"T2PK_IN": 4, "T2_ROVL": 1 | 2 | 16}),
    ("z8_mb4", {"T2PK_MB": 4, "T2PK_IN": 2, "T2_ROVL": 1 | 2 | 16}),
]

with T.lever_scope(WH_NORMAL_LEVERS):
    # First: parity + bit-exactness check on ROVL arms (bf16 z)
    ref_out = None
    z_chk = up(zh, ttnn.bfloat16)
    run_cfg(z_chk, {})
    ttnn.synchronize_device(dev)
    ref_out = ttnn.to_torch(z_chk)
    ttnn.deallocate(z_chk)
    base_rel = float((ref_out.double() - ref64).norm()) / ref_norm
    emit({"section": "parity_bf16", "arm": "pk_base", "exact": True, "rel64": round(base_rel, 6)})

    valid_rovl = []
    for name, cfg in ROVL_ARMS:
        if name == "pk_base":
            valid_rovl.append((name, cfg))
            continue
        z_chk = up(zh, ttnn.bfloat16)
        r = run_cfg(z_chk, cfg)
        if r is None:
            emit({"section": "parity_bf16", "arm": name, "declined": dict(TT.T2PK_WHY)})
            ttnn.deallocate(z_chk)
            continue
        ttnn.synchronize_device(dev)
        got = ttnn.to_torch(z_chk)
        ttnn.deallocate(z_chk)
        exact = bool(torch.equal(got, ref_out))
        max_diff = float((got.float() - ref_out.float()).abs().max())
        rel = float((got.double() - ref64).norm()) / ref_norm
        emit({"section": "parity_bf16", "arm": name, "exact": exact, "max_diff": max_diff, "rel64": round(rel, 6)})
        valid_rovl.append((name, cfg))

    # Stage ablations timing
    z_time = up(zh, ttnn.bfloat16)
    for name, cfg in ABL_ARMS:
        r = run_cfg(z_time, cfg)
        if r is None:
            emit({"section": "abl", "arm": name, "declined": dict(TT.T2PK_WHY)})
            continue
        med, mn = timed(lambda c=cfg: run_cfg(z_time, c))
        emit({"section": "abl", "arm": name, "ms": med, "min_ms": mn, "s_design": round(med * 630 / 1000.0, 3)})

    # Interleaved timing rounds on bf16 ROVL arms
    times = {name: [] for name, _ in valid_rovl}
    for rd in range(A.rounds):
        order = valid_rovl if rd % 2 == 0 else list(reversed(valid_rovl))
        for name, cfg in order:
            med, mn = timed(lambda c=cfg: run_cfg(z_time, c))
            times[name].append(med)
            emit({"section": "rovl_round", "round": rd, "arm": name, "ms": med, "min_ms": mn})
    for name, _ in valid_rovl:
        med = round(statistics.median(times[name]), 4)
        emit({"section": "rovl_summary", "arm": name, "ms": med, "s_design": round(med * 630 / 1000.0, 3),
              "delta_s": round((med - statistics.median(times["pk_base"])) * 630 / 1000.0, 3)})
    ttnn.deallocate(z_time)

    # z=bfp8 parity + timing
    z8_base_out = None
    z8_valid = []
    for name, cfg in Z8_ARMS:
        z_chk = up(zh, ttnn.bfloat8_b)
        r = run_cfg(z_chk, cfg)
        if r is None:
            emit({"section": "z8_parity", "arm": name, "declined": dict(TT.T2PK_WHY)})
            ttnn.deallocate(z_chk)
            continue
        ttnn.synchronize_device(dev)
        got = ttnn.to_torch(z_chk)
        ttnn.deallocate(z_chk)
        if z8_base_out is None:
            z8_base_out = got
        exact = bool(torch.equal(got, z8_base_out))
        rel = float((got.double() - ref64).norm()) / ref_norm
        emit({"section": "z8_parity", "arm": name, "exact_vs_z8base": exact, "rel64": round(rel, 6)})
        z8_valid.append((name, cfg))

    z8_time = up(zh, ttnn.bfloat8_b)
    z8_times = {name: [] for name, _ in z8_valid}
    for rd in range(A.rounds):
        order = z8_valid if rd % 2 == 0 else list(reversed(z8_valid))
        for name, cfg in order:
            med, mn = timed(lambda c=cfg: run_cfg(z8_time, c))
            z8_times[name].append(med)
            emit({"section": "z8_round", "round": rd, "arm": name, "ms": med, "min_ms": mn})
    for name, _ in z8_valid:
        med = round(statistics.median(z8_times[name]), 4)
        emit({"section": "z8_summary", "arm": name, "ms": med, "s_design": round(med * 630 / 1000.0, 3),
              "delta_vs_bf16_s": round((med - statistics.median(times["pk_base"])) * 630 / 1000.0, 3)})
    ttnn.deallocate(z8_time)

emit({"done": True})
