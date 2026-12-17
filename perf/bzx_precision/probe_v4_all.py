"""Comprehensive device-synced precision lever probe on origin/main (659e18c1f).
Part 1: Op-level device-synced probe (pair_ln vs ws_ln_resid vs ws_lofi, trimul_t2 HiFi2).
Part 2: Full-fold cdk2x2_512 probe with device-synced trunk + 200-step traced replay,
        RMSD vs NORMAL, AICLK, and fused-kernel STATS verification (zero silent fallbacks!).
"""
import json, math, statistics, sys, time
from pathlib import Path

tree = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(tree))
sys.path.insert(0, str(tree / "scripts" / "gpu_vs_tt"))
sys.path.insert(0, str(tree / "perf"))
sys.path.insert(0, str(tree / "perf" / "other512"))

import numpy as np
import torch
import ttnn
import tt_bio.tenstorrent as T
import tt_bio.pair_ln as PLN
import tt_bio.pair_swiglu_ws as WS
import tt_bio.triatt_sdpa_tail as TST
import tt_bio.trimul_tail as TT2
import tt_bio.mm_gres as MMG
import tt_bio.boltz2 as B2
import tt_baseline as B
import clocksample
from fold_ab_multi import patch_boltz2_cfg
from Bio.PDB import MMCIFParser


def rel_rms(got, ref):
    g = got.to(torch.float64)
    r = ref.to(torch.float64)
    return float(torch.linalg.norm(g - r) / (torch.linalg.norm(r) + 1e-12))


def load_coords(cif_path):
    st = MMCIFParser(QUIET=True).get_structure("s", str(cif_path))
    ca, aa = [], []
    for m in st:
        for ch in m:
            for res in ch:
                if "CA" in res:
                    ca.append(res["CA"].get_coord())
                for at in res:
                    if at.element != "H":
                        aa.append(at.get_coord())
        break
    return np.asarray(ca, dtype=np.float64), np.asarray(aa, dtype=np.float64)


def kabsch_rmsd(P, Q):
    n = min(len(P), len(Q))
    P, Q = P[:n] - P[:n].mean(0), Q[:n] - Q[:n].mean(0)
    U, _, Vt = np.linalg.svd(P.T @ Q)
    d = np.linalg.det(U @ Vt)
    R = U @ np.diag([1.0, 1.0, -1.0 if d < 0 else 1.0]) @ Vt
    diff = P @ R - Q
    return float(np.sqrt((diff * diff).sum(axis=1).mean()))


def rmsd_vs(base_cif, test_cif):
    ca0, aa0 = load_coords(base_cif)
    ca1, aa1 = load_coords(test_cif)
    h = len(ca0) // 2
    return (round(kabsch_rmsd(ca0, ca1), 3),
            round(kabsch_rmsd(aa0, aa1), 3),
            round(kabsch_rmsd(ca0[:h], ca1[:h]), 3))


def timed_interleaved(dev, fns, rounds=12, warmup=3):
    names = list(fns.keys())
    for _ in range(warmup):
        for n in names:
            r = fns[n]()
            if isinstance(r, ttnn.Tensor):
                ttnn.deallocate(r)
    ttnn.synchronize_device(dev)
    times = {n: [] for n in names}
    with clocksample.during(period=0.2) as clk:
        for rd in range(rounds):
            order = names if rd % 2 == 0 else list(reversed(names))
            for n in order:
                ttnn.synchronize_device(dev)
                t0 = time.perf_counter()
                r = fns[n]()
                ttnn.synchronize_device(dev)
                dt = (time.perf_counter() - t0) * 1000.0
                times[n].append(dt)
                if isinstance(r, ttnn.Tensor):
                    ttnn.deallocate(r)
    meds = {n: round(statistics.median(v), 4) for n, v in times.items()}
    return meds, clk.summary()


# ============================================================
# Build Boltz-2 once (opens device with trace region!)
# ============================================================
fixdir = tree / "perf" / "size512" / "fixtures"
tgt, a3m = fixdir / "cdk2x2_512.yaml", fixdir / "cdk2x2_512.a3m"
msa_dir = tree / ".msa_xmodel_boltz2_512"
out_dir = tree / "perf" / "bzx_precision" / "probe_v4"
out_dir.mkdir(parents=True, exist_ok=True)

B.RECYCLING_STEPS = 3
patch_boltz2_cfg(diffusion_trace=True)
one_fold, meta, state = B.build_fold("boltz2", msa_dir, tgt, a3m, fast=False, trace=True, recycling_steps=3)[:3]
struct_dir = Path(meta["struct_dir"])
model = state.model
dev = T.get_device()
grid = tuple(T.COMPUTE_GRID_MAIN)

# ============================================================
# PART 1 skipped (already measured)
# PART 2: Full-fold + device-synced trunk + 200-step replay probe
# ============================================================
print("\n=== PART 2: FULL-FOLD + DEVICE-SYNCED STAGE PROBE (cdk2x2_512) ===", flush=True)

_orig_sdpa_tail = TST.sdpa_tail
def _patched_sdpa_tail(q, k, v, mask, g, wo, z_in, z_out, scale, rows=None, out_t=False, ckc=None):
    if ckc is None and T.lever("triatt_lofi") and T.lofi_allowed():
        ckc = (ttnn.MathFidelity.LoFi, True, False, False)
    return _orig_sdpa_tail(q, k, v, mask, g, wo, z_in, z_out, scale, rows=rows, out_t=out_t, ckc=ckc)
TST.sdpa_tail = _patched_sdpa_tail

_orig_exec = ttnn.execute_trace
_rep = [0.0, 0]
def _timed_exec(d, tid, *a, **kw):
    ttnn.synchronize_device(d)
    t0 = time.perf_counter()
    r = _orig_exec(d, tid, *a, **kw)
    ttnn.synchronize_device(d)
    _rep[0] += time.perf_counter() - t0
    _rep[1] += 1
    return r
ttnn.execute_trace = _timed_exec

# Also time trunk (pairformer + msa) device-synced!
_trunk_s = [0.0]
for attr in ("pairformer_module", "msa_module"):
    mod = getattr(model, attr, None)
    if mod is not None:
        orig_call = mod.__call__
        def mk_wrap(oc):
            def wrapped(*a, **kw):
                ttnn.synchronize_device(dev)
                t0 = time.perf_counter()
                r = oc(*a, **kw)
                ttnn.synchronize_device(dev)
                _trunk_s[0] += time.perf_counter() - t0
                return r
            return wrapped
        mod.__call__ = mk_wrap(orig_call)

# Patch _hifi2_ckc so we can toggle LoFi on _hifi2_site!
_orig_hifi2_ckc = T._hifi2_ckc
_LOFI_OVERRIDE = [False]
_LOFI_CKCS = {}
def _flex_hifi2_ckc(c):
    if _LOFI_OVERRIDE[0]:
        h = _LOFI_CKCS.get(id(c))
        if h is None:
            h = _LOFI_CKCS[id(c)] = (c, type(c)(math_fidelity=ttnn.MathFidelity.LoFi, math_approx_mode=c.math_approx_mode,
                                                fp32_dest_acc_en=c.fp32_dest_acc_en, packer_l1_acc=c.packer_l1_acc))
        return h[1]
    return _orig_hifi2_ckc(c)
T._hifi2_ckc = _flex_hifi2_ckc

NORM = B2.BH_LEVERS_NORMAL
FAST = B2.BH_LEVERS_FAST
sm = model.structure_module.score_model
diff_mod = sm.module

def stats_snap():
    return {
        "qkvf": list(T.DIT_QKVF_STATS),
        "gres": list(T.DIT_GRES_STATS),
        "mmg": list(MMG.STATS),
        "fc123g_ref": len(T._DIT_FC123G_REFUSED),
        "shard_ref": len(T._TRANSITION_SHARD_REFUSED),
    }

def run_arm(name, levers, reps=2, ref_cif=None, release_trace=True):
    if release_trace:
        sm._release_trace()
    model._levers = levers
    # 1 warmup (also captures fresh trace!)
    _rep[0], _rep[1], _trunk_s[0] = 0.0, 0, 0.0
    one_fold()
    st0 = stats_snap()
    walls, trunks, reps_s, clk_meds = [], [], [], []
    for _ in range(reps):
        _rep[0], _rep[1], _trunk_s[0] = 0.0, 0, 0.0
        with clocksample.during(period=0.5) as clk:
            t0 = time.perf_counter()
            one_fold()
            dt = time.perf_counter() - t0
        cs = clk.summary()
        clk_meds.append(cs.get(0, {}).get("median", 0))
        walls.append(round(dt, 3))
        trunks.append(round(_trunk_s[0], 3))
        reps_s.append(round(_rep[0], 3))
    st1 = stats_snap()
    d_qkvf = [st1["qkvf"][i] - st0["qkvf"][i] for i in range(2)]
    d_gres = [st1["gres"][i] - st0["gres"][i] for i in range(2)]
    cifs = sorted(struct_dir.rglob("*.cif"))
    cif_path = out_dir / f"{name}.cif"
    cif_path.write_bytes(cifs[0].read_bytes())
    rmsd = (0.0, 0.0, 0.0) if ref_cif is None else rmsd_vs(ref_cif, cif_path)
    row = {
        "name": name,
        "wall_min": min(walls), "walls": walls,
        "trunk_min": min(trunks), "trunks": trunks,
        "rep_min": min(reps_s), "reps": reps_s,
        "rep_calls": _rep[1],
        "ca": rmsd[0], "aa": rmsd[1], "h1": rmsd[2],
        "clk": min(clk_meds),
        "qkvf_sd": d_qkvf, "gres_sd": d_gres,
        "fc123g_ref": st1["fc123g_ref"], "shard_ref": st1["shard_ref"],
    }
    print("  {:26s} | wall={:.3f} trunk={:.3f} rep={:.3f} | CA={:.3f} AA={:.3f} 1st={:.3f} | clk={} | qkvf={} gres={} ref={}/{}".format(
        name, row["wall_min"], row["trunk_min"], row["rep_min"], row["ca"], row["aa"], row["h1"],
        row["clk"], d_qkvf, d_gres, st1["fc123g_ref"], st1["shard_ref"]), flush=True)
    return row, cif_path

summary = []
r_norm, norm_cif = run_arm("NORMAL", NORM)
summary.append(r_norm)
r_fast, _ = run_arm("FAST", FAST, ref_cif=norm_cif)
summary.append(r_fast)
r_tl, _ = run_arm("FAST+triatt_lofi", FAST | {"triatt_lofi"}, ref_cif=norm_cif)
summary.append(r_tl)
r_wl, _ = run_arm("FAST+ws_lofi", FAST | {"ws_lofi"}, ref_cif=norm_cif)
summary.append(r_wl)
r_noh4, _ = run_arm("FAST-dit_qkvf_h4", FAST - {"dit_qkvf_h4"}, ref_cif=norm_cif)
summary.append(r_noh4)

# Mark atom encoder + decoder as _hifi2_site!
diff_mod.encoder.mark_hifi2_site()
diff_mod.decoder.mark_hifi2_site()
r_ah2, _ = run_arm("FAST+atom_hifi2", FAST, ref_cif=norm_cif)
summary.append(r_ah2)

# Unmark atom encoder/decoder for clean token-only dit_lofi test
for mod in (diff_mod.encoder, diff_mod.decoder):
    seen, todo = set(), [mod]
    while todo:
        m = todo.pop()
        if id(m) in seen: continue
        seen.add(id(m))
        m._hifi2_site = False
        for v in vars(m).values():
            for x in (v if isinstance(v, (list, tuple)) else (v,)):
                if isinstance(x, T.Module): todo.append(x)

# Test dit_lofi on token_transformer!
_LOFI_OVERRIDE[0] = True
r_dlofi, _ = run_arm("FAST+dit_lofi", FAST, ref_cif=norm_cif)
summary.append(r_dlofi)
_LOFI_OVERRIDE[0] = False

# Test trimul_tail T2_HIFI2 on FAST!
TT2.T2_HIFI2 = True
r_t2h2, _ = run_arm("FAST+t2_hifi2", FAST, ref_cif=norm_cif)
summary.append(r_t2h2)
TT2.T2_HIFI2 = False

# ============================================================
# Now test dit_w8 FIXED (preserving _cat_w so dit_qkvf/dit_gres/dit_act_l1 STAY SERVED!)
# ============================================================
def cast_b8(t):
    if t is None or t.dtype == ttnn.bfloat8_b:
        return t
    o = ttnn.typecast(t, ttnn.bfloat8_b)
    ttnn.deallocate(t)
    return o

tok = diff_mod.token_transformer
n_cast = 0
for layer in tok.layers:
    apb = layer.attn_pair_bias
    # Ensure _cat_w["w"] is built while g_weight/o_weight are still bf16!
    cw = apb._cat_weights()
    assert cw is not None, "cat_w was None before casting!"
    apb._cat_w["w"] = (cast_b8(cw[0]), cast_b8(cw[1]))
    n_cast += 2
    apb.qkv_weight = cast_b8(apb.qkv_weight)
    n_cast += 1
    tr = layer.transition
    w3 = tr._w123()
    if w3 is not None:
        tr._w3 = cast_b8(w3)
        n_cast += 1
    tr.b_to_a_weight = cast_b8(tr.b_to_a_weight)
    n_cast += 1
if "ws" in tok._cond_cache:
    sw, sb, bw = tok._cond_cache["ws"]
    tok._cond_cache["ws"] = (cast_b8(sw), sb, cast_b8(bw))
    n_cast += 2
if "w" in tok._cond_cache:
    ad_w, ad_b, op_w, op_b = tok._cond_cache["w"]
    tok._cond_cache["w"] = (cast_b8(ad_w), ad_b, cast_b8(op_w), op_b)
    n_cast += 2
print(f"\n>>> Cast {n_cast} token_transformer weights to bfloat8_b WITH _cat_w/_w3 PRESERVED <<<", flush=True)

r_w8_n, _ = run_arm("NORMAL+dit_w8_fixed", NORM, ref_cif=norm_cif)
summary.append(r_w8_n)
r_w8_f, _ = run_arm("FAST+dit_w8_fixed", FAST, ref_cif=norm_cif)
summary.append(r_w8_f)
r_w8_noh4, _ = run_arm("FAST+dit_w8-qkvf_h4", FAST - {"dit_qkvf_h4"}, ref_cif=norm_cif)
summary.append(r_w8_noh4)

_LOFI_OVERRIDE[0] = True
r_w8_lofi, _ = run_arm("FAST+dit_w8+dit_lofi", FAST, ref_cif=norm_cif)
summary.append(r_w8_lofi)
_LOFI_OVERRIDE[0] = False

# Also cast atom encoder/decoder weights to bfloat8_b!
n_acast = 0
for mod in (diff_mod.encoder, diff_mod.decoder):
    mod.mark_hifi2_site()
    for layer in mod.layers:
        apb = layer.attn_pair_bias
        for attr in ("qkv_weight", "g_weight", "o_weight"):
            if getattr(apb, attr, None) is not None:
                setattr(apb, attr, cast_b8(getattr(apb, attr)))
                n_acast += 1
        tr = layer.transition
        for attr in ("swish_weight", "gates_weight", "a_to_b_weight", "b_to_a_weight"):
            if getattr(tr, attr, None) is not None:
                setattr(tr, attr, cast_b8(getattr(tr, attr)))
                n_acast += 1
print(f">>> Cast {n_acast} atom encoder/decoder weights to bfloat8_b + atom_hifi2 <<<", flush=True)
r_w8_atom, _ = run_arm("FAST+dit_w8+atom_w8_h2", FAST, ref_cif=norm_cif)
summary.append(r_w8_atom)

# Combined stack preview!
r_combo, _ = run_arm("FAST+w8+atom+tl+wl-h4", (FAST | {"triatt_lofi", "ws_lofi"}) - {"dit_qkvf_h4"}, ref_cif=norm_cif)
summary.append(r_combo)

(out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
print("PROBE_V4_DONE", flush=True)
