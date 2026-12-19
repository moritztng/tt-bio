"""Stage-2 t2pk_z8 trunk-call A/B + float64 parity diagnostic on Wormhole.

Measures:
  1. Full 14-block, 3-cycle trunk call at 336->352 b4 under EXACT WH_NORMAL_LEVERS vs
     WH_NORMAL_LEVERS | {"mask_at_mix_z8"} (pair_bias_fuse KEPT ON) vs WH_FAST_LEVERS-style (pair_bias_fuse off).
  2. Float64 parity (rel_rms, bf16-mixed floor, the bfp8-z floor the parity suite grades against once the floor
     stores z the way the card does, ratio vs each, PCC) for both s and z across:
     - 0% pad (128->128) with WH_NORMAL_LEVERS (shipped pair_bfp8z already bfp8)
     - 21.9% pad (100->128) with WH_NORMAL_LEVERS vs +mask_at_mix_z8
     - 4.5% pad (336->352) with WH_NORMAL_LEVERS vs +mask_at_mix_z8

usage: TT_VISIBLE_DEVICES=<chip> timeout 260 python perf/rfd4/whtail2/trunk_z8_diag.py --out f.jsonl
"""
import argparse, json, os, statistics, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

ap = argparse.ArgumentParser()
ap.add_argument("--out")
ap.add_argument("--rounds", type=int, default=2)
ap.add_argument("--part", choices=("all", "parity", "timing"), default="all",
                help="parity: section 1 only; timing: section 2 only (each fits one <=280 s pool cell)")
ap.add_argument("--first-round", type=int, default=0, help="round index of the first timing round (odd = reversed order)")
A = ap.parse_args()

from tt_bio.main import ensure_p300_mesh_descriptor
ensure_p300_mesh_descriptor()
import torch, ttnn
from tt_bio import tenstorrent as T
from tt_bio.rfd4 import trunk as TR
import rfd4_reference as REF

dev = T.get_device()
DIM, DIM_PAIR, DIM_COND, HEADS = 768, 384, 256, 12


def emit(rec):
    line = json.dumps(rec)
    print(line, flush=True)
    if A.out:
        with open(A.out, "a") as f:
            f.write(line + "\n")


def rel_rms(a, b):
    return float((a - b).pow(2).mean().sqrt() / b.pow(2).mean().sqrt())


def pcc(a, b):
    return float(torch.corrcoef(torch.stack([a.flatten(), b.flatten()]))[0, 1])


def scope(w):
    return T.WeightScope({k: v.to(torch.float32) for k, v in w.items()})


def build(w, nlayers, spec):
    """A Trunk built on `spec` edited onto this card's normal set. `Trunk` reads its levers from `mode_levers()`
    at build (TT_BIO_LEVERS or the mode set), NOT from an enclosing `lever_scope`: the 12-19 run wrapped the build
    in `lever_scope` and every z8 arm silently ran WH normal (z_dtype bfloat16 in all three)."""
    os.environ["TT_BIO_LEVERS"] = spec
    try:
        return TR.Trunk(scope(w), TR.compute_kernel_config(), nlayers, HEADS, residual_dtype=ttnn.float32)
    finally:
        os.environ.pop("TT_BIO_LEVERS", None)


def up(t, dt=ttnn.bfloat16):
    return ttnn.from_torch(t.to(torch.float32).contiguous(), dtype=dt, layout=ttnn.TILE_LAYOUT,
                           device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)


#: (name, TT_BIO_LEVERS spec edited onto the card's normal set)
ARMS = [("wh_normal", ""), ("wh_normal_z8_pb", "+mask_at_mix_z8"), ("wh_normal_z8_nopb", "-pair_bias_fuse+mask_at_mix_z8")]

emit({"start": True, "arch": T.arch_name(), "grid": tuple(T.COMPUTE_GRID_MAIN)})

# 1. Float64 parity across 0% pad (128), 21.9% pad (100->128), and 4.5% pad (336->352) on 4x2 trunk
w4 = REF.trunk_weights(4, DIM, DIM_PAIR, DIM_COND, HEADS, seed=21)
wb4 = {k: REF.bf16(v) for k, v in w4.items()}

for real_n, buck_n in ((128, 128), (100, 128)) if A.part != "timing" else ():
    s0, z0, _, mask = REF.block_inputs(1, real_n, DIM, DIM_PAIR, DIM_COND, seed=22)
    g = torch.Generator().manual_seed(23)
    conds = [torch.randn(1, real_n, DIM_COND, generator=g, dtype=torch.float64) for _ in range(2)]
    ref_s, ref_z = REF.trunk(w4, s0, z0, conds, mask, 4, n_heads=HEADS)
    fl_s, fl_z = REF.trunk(wb4, s0, z0, conds, mask, 4, n_heads=HEADS, rnd=REF.bf16_mixed)
    pair = (mask[:, :, None] * mask[:, None, :]).bool()
    m = mask.bool()
    fl_s_err = rel_rms(fl_s[m], ref_s[m])
    fl_z_err = rel_rms(fl_z[pair], ref_z[pair])
    # The floor the parity suite grades against once it stores z the way the card does (REF.with_bfp8_z): the
    # same bf16-mixed recipe, with the pair stream kept in bfloat8_b between blocks.
    f8_s, f8_z = REF.trunk(wb4, s0, z0, conds, mask, 4, n_heads=HEADS, rnd=REF.with_bfp8_z(REF.bf16_mixed))
    f8_s_err = rel_rms(f8_s[m], ref_s[m])
    f8_z_err = rel_rms(f8_z[pair], ref_z[pair])

    arms = [("wh_normal", "")] + (ARMS[1:] if real_n < buck_n else [])
    pad_mask = torch.zeros(1, buck_n)
    pad_mask[:, :real_n] = 1.0

    for name, spec in arms:
        mod = build(w4, 4, spec)
        s_out, z_out = mod.run_bucketed(s0, z0, conds, mask, dev)
        zd = mod.pair_dtype(mod.masks_for(pad_mask, dev))
        z8 = zd == ttnn.bfloat8_b
        s_err = rel_rms(s_out.double()[m], ref_s[m])
        z_err = rel_rms(z_out.double()[pair], ref_z[pair])
        emit({
            "section": "parity_4x2", "real_n": real_n, "buck_n": buck_n, "arm": name,
            "s_rel64": round(s_err, 5), "s_floor": round(fl_s_err, 5), "s_ratio": round(s_err / max(fl_s_err, 1e-4), 3),
            "s_pcc": round(pcc(s_out.double()[m], ref_s[m]), 6),
            "z_rel64": round(z_err, 5), "z_floor": round(fl_z_err, 5), "z_ratio": round(z_err / max(fl_z_err, 1e-4), 3),
            "z_pcc": round(pcc(z_out.double()[pair], ref_z[pair]), 6),
            "z_dtype": str(zd),
            # what tests/test_rfd4_trunk_parity.py grades after the floor fix: a bfp8 z stream against a bfp8 floor
            "z_floor_matched": round(f8_z_err if z8 else fl_z_err, 5),
            "z_ratio_matched": round(z_err / max(f8_z_err if z8 else fl_z_err, 1e-4), 3),
            "s_floor_matched": round(f8_s_err if z8 else fl_s_err, 5),
            "s_ratio_matched": round(s_err / max(f8_s_err if z8 else fl_s_err, 1e-4), 3),
            "floor_factor": 3.0,
        })
        del mod

if A.part == "parity":
    emit({"done": True, "part": "parity"})
    sys.exit(0)

# 2. Full 14-block, 3-cycle trunk call timing at 336->352 b4 (need_pair=False, exact serving path)
w14 = REF.trunk_weights(14, DIM, DIM_PAIR, DIM_COND, HEADS, seed=77)
gen = torch.Generator().manual_seed(78)
B, real_n, buck_n = 4, 336, 352
s_h = torch.randn(B, buck_n, DIM, generator=gen, dtype=torch.float32)
z_h = torch.randn(B, buck_n, buck_n, DIM_PAIR, generator=gen, dtype=torch.float32)
c_h = [torch.randn(B, buck_n, DIM_COND, generator=gen, dtype=torch.float32) for _ in range(3)]
m_h = torch.zeros(B, buck_n, dtype=torch.float32)
m_h[:, :real_n] = 1.0

TIMING_ARMS = [("wh_normal_bf16", "")] + ARMS[1:]

times = {name: [] for name, _ in TIMING_ARMS}
for rd in range(A.first_round, A.first_round + A.rounds):
    order = TIMING_ARMS if rd % 2 == 0 else list(reversed(TIMING_ARMS))
    for name, spec in order:
        mod = build(w14, 14, spec)
        masks = mod.masks_for(m_h, dev)
        zdt = mod.pair_dtype(masks)
        assert (zdt == ttnn.bfloat8_b) == ("z8" in name), f"{name}: pair stream {zdt}, the arm did not take"
        s_d = up(s_h, ttnn.float32)
        z_d = up(z_h, ttnn.float32)
        c_d = [up(c, ttnn.bfloat16) for c in c_h]
        # Warmup (compile)
        so, zo = mod(s_d, z_d, c_d, masks, need_pair=False)
        ttnn.synchronize_device(dev)
        ttnn.deallocate(so); ttnn.deallocate(zo)
        # Timed reps (2 calls of 3 cycles = 6 passes)
        ms = []
        for _ in range(2):
            t0 = time.perf_counter()
            so, zo = mod(s_d, z_d, c_d, masks, need_pair=False)
            ttnn.synchronize_device(dev)
            ms.append((time.perf_counter() - t0) * 1e3)
            ttnn.deallocate(so); ttnn.deallocate(zo)
        med = round(statistics.median(ms), 2)
        times[name].append(med)
        emit({"section": "trunk_352_b4", "round": rd, "arm": name, "ms_3cyc": med, "z_dtype": str(zdt)})
        for t in (s_d, z_d, *c_d):
            ttnn.deallocate(t)
        del mod

base_ms = statistics.median(times["wh_normal_bf16"])
for name, _ in TIMING_ARMS:
    med = round(statistics.median(times[name]), 2)
    # 90 passes/design = 30 3-cycle calls/design -> at b4 = 7.5 b4 3-cycle calls/design
    emit({"section": "trunk_summary", "arm": name, "ms_3cyc": med,
          "delta_ms": round(med - base_ms, 2),
          "est_delta_s_design": round((med - base_ms) * 7.5 / 1000.0, 3)})

emit({"done": True})
