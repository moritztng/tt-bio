"""Quick BH 512x4 T2PK probe comparing pk_in=1 vs pk_in=2 under ln_batch=True, no_gb, rt_alias, drop_var."""
import argparse, json, os, statistics, subprocess, sys, time
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[3]))

ap = argparse.ArgumentParser()
ap.add_argument("--reps", type=int, default=12)
ap.add_argument("--rounds", type=int, default=4)
ap.add_argument("--out", required=True)
A = ap.parse_args()

from tt_bio.main import ensure_p300_mesh_descriptor
ensure_p300_mesh_descriptor()
import torch, ttnn
from tt_bio import tenstorrent as T, trimul_tail as TT, mm_generic as MG
from tt_bio.rfd4.trunk import BH_NORMAL_LEVERS, compute_kernel_config

dev = T.get_device()
ckc = MG.ckc_args(T.trunk_compute_kernel_config(compute_kernel_config()))
grid = tuple(T.COMPUTE_GRID_MAIN)
K, N = 256, 384
CARD = int(os.environ.get("TT_VISIBLE_DEVICES", "0").split(",")[0])


def sample_aiclk():
    try:
        out = subprocess.check_output(["tt-smi", "-s"], stderr=subprocess.DEVNULL, text=True, timeout=5)
        devs = json.loads(out).get("device_info", [])
        if CARD < len(devs):
            return int(devs[CARD].get("telemetry", {}).get("aiclk", 0))
    except Exception:
        pass
    return 0


def emit(rec):
    line = json.dumps(rec)
    print(line, flush=True)
    with open(A.out, "a") as f:
        f.write(line + "\n")


def up(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT):
    return ttnn.from_torch(t.contiguous(), dtype=dtype, layout=layout, device=dev,
                           memory_config=ttnn.DRAM_MEMORY_CONFIG)


KNOBS = ("T2PK_MB", "T2PK_IN", "T2_SBW", "T2_LN_BATCH", "T2_LN_FUSED", "T2_LN_BLK", "T2_LN_FAST",
         "T2_LN_NO_GB", "T2_RETILE_BATCH", "T2_RT_ALIAS", "T2_DROP_VAR")
DEFS = {k: getattr(TT, k) for k in KNOBS}

ARMS = [
    ("base_m2_pk2", dict(
        T2PK_MB=2, T2PK_IN=2, T2_SBW=4, T2_LN_BATCH=True, T2_LN_FUSED=3, T2_LN_BLK=1, T2_LN_FAST=False,
        T2_LN_NO_GB=0, T2_RETILE_BATCH=0, T2_RT_ALIAS=0, T2_DROP_VAR=0), False),
    ("m4_pk1_lnb1_alias", dict(
        T2PK_MB=4, T2PK_IN=1, T2_SBW=4, T2_LN_BATCH=True, T2_LN_FUSED=1, T2_LN_BLK=1, T2_LN_FAST=False,
        T2_LN_NO_GB=1, T2_RETILE_BATCH=0, T2_RT_ALIAS=1, T2_DROP_VAR=1), True),
    ("m4_pk2_lnb1_alias", dict(
        T2PK_MB=4, T2PK_IN=2, T2_SBW=4, T2_LN_BATCH=True, T2_LN_FUSED=1, T2_LN_BLK=1, T2_LN_FAST=False,
        T2_LN_NO_GB=1, T2_RETILE_BATCH=0, T2_RT_ALIAS=1, T2_DROP_VAR=1), True),
    ("m4_pk1_lnb1_rt_alias", dict(
        T2PK_MB=4, T2PK_IN=1, T2_SBW=4, T2_LN_BATCH=True, T2_LN_FUSED=1, T2_LN_BLK=1, T2_LN_FAST=False,
        T2_LN_NO_GB=1, T2_RETILE_BATCH=1, T2_RT_ALIAS=1, T2_DROP_VAR=1), True),
    ("m4_pk2_lnb1_rt_alias", dict(
        T2PK_MB=4, T2PK_IN=2, T2_SBW=4, T2_LN_BATCH=True, T2_LN_FUSED=1, T2_LN_BLK=1, T2_LN_FAST=False,
        T2_LN_NO_GB=1, T2_RETILE_BATCH=1, T2_RT_ALIAS=1, T2_DROP_VAR=1), True),
]

n, B = 512, 4
gen = torch.Generator().manual_seed(n * 31 + B)
x = (torch.randn(B, n, n, K, generator=gen) * 2.0 + torch.randn(B, n, n, 1, generator=gen)).to(torch.bfloat16)
zh = torch.randn(B, n, n, N, generator=gen).to(torch.bfloat16)
gh = torch.randn(B, n, n, N, generator=gen).to(torch.bfloat16)
wph = (torch.randn(K, N, generator=gen) * 0.08).to(torch.bfloat16)
gamh = (torch.randn(K, generator=gen) * 0.2 + 1.0).to(torch.bfloat16)
beth = torch.zeros(K, dtype=torch.bfloat16)
with torch.no_grad():
    xf = x.to(torch.float64)
    ln = (xf - xf.mean(-1, keepdim=True)) * torch.rsqrt(xf.var(-1, keepdim=True, unbiased=False) + 1e-5)
    ref64 = zh.to(torch.float64) + ((ln * gamh.to(torch.float64)) @ wph.to(torch.float64)) * torch.sigmoid(gh.to(torch.float64))
    ref_rms = float(ref64.pow(2).mean().sqrt())
w_nogb_h = TT.t2_host_weights(wph, gamh)

xcm = up(x.permute(0, 3, 1, 2).reshape(B, K, n, n), ttnn.bfloat8_b, ttnn.ROW_MAJOR_LAYOUT)
xo = up(x, ttnn.bfloat8_b)
g = up(gh, ttnn.bfloat8_b)
w_base = up(wph, ttnn.bfloat16)
w_nogb = up(w_nogb_h, ttnn.bfloat16)
gamma, beta = up(gamh), up(beth)


def run_once(cfg, no_gb, z):
    for k, v in DEFS.items():
        setattr(TT, k, cfg.get(k, v))
    try:
        with T.lever_scope(BH_NORMAL_LEVERS):
            r = TT.fused_tail_ln(xo, gamma, beta, w_nogb if no_gb else w_base, g, z, ckc, grid,
                                 stream16=True, xcm=xcm, no_gb=no_gb)
        assert r is not None, f"declined: {dict(TT.T2PK_WHY)} {dict(TT.REJECTS)}"
        return r
    finally:
        for k, v in DEFS.items():
            setattr(TT, k, v)


TT.set_t2(True)
valid = []
for name, cfg, no_gb in ARMS:
    TT.T2PK_WHY.clear()
    TT.REJECTS.clear()
    cb_b = TT._t2pk_cb_bytes(8, 12, cfg["T2PK_MB"], ttnn.bfloat8_b, ttnn.bfloat8_b, ttnn.bfloat8_b,
                             psig=2, ln_batch=cfg["T2_LN_BATCH"], pk_in=cfg["T2PK_IN"],
                             no_gb=no_gb, ln_fused=cfg["T2_LN_FUSED"],
                             rt_alias=bool(cfg["T2_RT_ALIAS"]), drop_var=bool(cfg["T2_DROP_VAR"]))
    try:
        z = up(zh, ttnn.bfloat8_b)
        out = run_once(cfg, no_gb, z)
        ttnn.synchronize_device(dev)
        got = ttnn.to_torch(out).to(torch.float64)
        rel_rms = float((got - ref64).pow(2).mean().sqrt() / ref_rms)
        finite = bool(torch.isfinite(got).all())
        ttnn.deallocate(z)
        emit({"kind": "parity", "arm": name, "cb_bytes": cb_b, "finite": finite,
              "rel_rms_fp64": round(rel_rms, 6), "ok": finite and rel_rms < 0.05})
        if finite and rel_rms < 0.05:
            valid.append((name, cfg, no_gb, cb_b))
    except Exception as e:
        emit({"kind": "error", "arm": name, "cb_bytes": cb_b, "err": str(e)[:400]})

samples = {name: [] for name, _, _, _ in valid}
clks = {name: [] for name, _, _, _ in valid}
for rnd in range(A.rounds):
    order = valid if rnd % 2 == 0 else list(reversed(valid))
    for name, cfg, no_gb, cb_b in order:
        z_time = up(zh, ttnn.bfloat8_b)
        run_once(cfg, no_gb, z_time)
        ttnn.synchronize_device(dev)
        c0 = sample_aiclk()
        ms = []
        for _ in range(A.reps):
            t0 = time.perf_counter()
            run_once(cfg, no_gb, z_time)
            ttnn.synchronize_device(dev)
            ms.append((time.perf_counter() - t0) * 1e3)
        c1 = sample_aiclk()
        ttnn.deallocate(z_time)
        med = statistics.median(ms)
        samples[name].append(med)
        clks[name].extend([c for c in (c0, c1) if c > 0])
        emit({"kind": "time", "round": rnd, "arm": name, "ms": round(med, 4), "aiclk_mhz": [c0, c1]})

base_med = statistics.median(samples["base_m2_pk2"]) if samples.get("base_m2_pk2") else None
for name, cfg, no_gb, cb_b in valid:
    med = statistics.median(samples[name])
    clk_med = statistics.median(clks[name]) if clks[name] else 0
    d = (med - base_med) if base_med else 0.0
    emit({"kind": "summary", "arm": name, "cb_bytes": cb_b, "ms_med": round(med, 4),
          "delta_ms": round(d, 4), "delta_pct": round(100.0 * d / base_med, 2) if base_med else 0.0,
          "aiclk_med": clk_med})
emit({"kind": "done"})
