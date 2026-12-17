"""Fast single-process probe on qb2 card 2 (8ccd4b4b3) measuring:
1. Baseline BH_LEVERS_NORMAL and BH_LEVERS_FAST warm fold + 200-step traced replay time
2. triatt_lofi wired into triatt_sdpa_tail (fold + page CA/AA/1st-half RMSD)
3. ws_ln_resid on normal (fold + page CA/AA/1st-half RMSD)
4. dit_hifi2 + dit_mask8 + atom_hifi2 on normal (fold + replay + page RMSD)
5. dit_w8 (token_transformer matmul weights cast to bfloat8_b, activations bf16) on normal and --fast!
"""
import hashlib, json, os, statistics, sys, time
from pathlib import Path

tree = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(tree))
sys.path.insert(0, str(tree / "scripts" / "gpu_vs_tt"))
sys.path.insert(0, str(tree / "perf"))
sys.path.insert(0, str(tree / "perf" / "pfm_accuracy"))

import torch
import ttnn
import tt_bio.tenstorrent as T
import tt_bio.triatt_sdpa_tail as TST
import tt_baseline as B
import clocksample
from Bio.PDB import MMCIFParser
import numpy as np

# Helpers for CA / all-atom / 1st-half RMSD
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
    D = np.diag([1.0, 1.0, -1.0 if d < 0 else 1.0])
    R = U @ D @ Vt
    diff = P @ R - Q
    return float(np.sqrt((diff * diff).sum(axis=1).mean()))

def rmsd_vs(base_cif, test_cif):
    ca0, aa0 = load_coords(base_cif)
    ca1, aa1 = load_coords(test_cif)
    h = len(ca0) // 2
    return kabsch_rmsd(ca0, ca1), kabsch_rmsd(aa0, aa1), kabsch_rmsd(ca0[:h], ca1[:h])

# Instrument DiffusionModule.forward_traced to time 200 replays directly (device-synced)
_orig_exec = ttnn.execute_trace
_replay_s = [0.0, 0]
def _timed_exec(dev, tid, *a, **kw):
    ttnn.synchronize_device(dev)
    t0 = time.perf_counter()
    r = _orig_exec(dev, tid, *a, **kw)
    ttnn.synchronize_device(dev)
    _replay_s[0] += time.perf_counter() - t0
    _replay_s[1] += 1
    return r

# Monkey-patch triatt_sdpa_tail to obey triatt_lofi
_orig_sdpa_tail = TST.sdpa_tail
def _patched_sdpa_tail(q, k, v, mask, g, wo, z_in, z_out, scale, rows=None, out_t=False, ckc=None):
    if ckc is None and T.lever("triatt_lofi") and T.lofi_allowed():
        ckc = (ttnn.MathFidelity.LoFi, True, False, False)
    return _orig_sdpa_tail(q, k, v, mask, g, wo, z_in, z_out, scale, rows=rows, out_t=out_t, ckc=ckc)
TST.sdpa_tail = _patched_sdpa_tail

fixdir = tree / "perf" / "size512" / "fixtures"
tgt, a3m = fixdir / "cdk2x2_512.yaml", fixdir / "cdk2x2_512.a3m"
msa_dir = tree / ".msa_xmodel_boltz2_512"
out_dir = tree / "perf" / "bzx_precision" / "probe_new"
out_dir.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(tree / "perf" / "other512"))
from fold_ab_multi import patch_boltz2_cfg
B.RECYCLING_STEPS = 3
patch_boltz2_cfg(diffusion_trace=True)
one_fold, meta, state = B.build_fold("boltz2", msa_dir, tgt, a3m, fast=False, trace=True, recycling_steps=3)[:3]
struct_dir = Path(meta["struct_dir"])
model = state.model
base_levers = model._levers

def run_fold(tag, levers, reps=2, time_replay=False):
    model._levers = levers
    if time_replay:
        ttnn.execute_trace = _timed_exec
    else:
        ttnn.execute_trace = _orig_exec
    walls, reps_s = [], []
    cif_copy = out_dir / f"{tag}.cif"
    clk_sum = None
    for i in range(reps):
        _replay_s[0], _replay_s[1] = 0.0, 0
        with clocksample.during(period=0.5) as clk:
            t0 = time.perf_counter()
            one_fold()
            dt = time.perf_counter() - t0
        clk_sum = clk.summary()
        walls.append(dt)
        reps_s.append(_replay_s[0])
    ttnn.execute_trace = _orig_exec
    cifs = sorted(struct_dir.rglob("*.cif"))
    cif_copy.write_bytes(cifs[0].read_bytes())
    sha = hashlib.sha256(cif_copy.read_bytes()).hexdigest()[:16]
    # plddt
    conf_jsons = sorted(struct_dir.rglob("confidence_*.json"))
    plddt = json.loads(conf_jsons[0].read_text()).get("complex_plddt") if conf_jsons else None
    return {"tag": tag, "wall_min": min(walls), "walls": [round(w, 3) for w in walls],
            "replay_min": min(reps_s) if time_replay else None,
            "sha": sha, "plddt": round(plddt, 5) if plddt else None, "cif": cif_copy, "clk": clk_sum}

# Warm up cold compile
print("Warming up cold fold...", flush=True)
run_fold("cold", base_levers, reps=1)

# 1. Baseline normal (with replay timing on rep 2)
r_norm = run_fold("normal", base_levers, reps=2, time_replay=True)
print(f"NORMAL   wall={r_norm['walls']} replay={r_norm['replay_min']:.3f}s plddt={r_norm['plddt']} sha={r_norm['sha']} clk={r_norm['clk']}", flush=True)

# 2. triatt_lofi on normal
r_tlofi = run_fold("norm_triatt_lofi", base_levers | {"triatt_lofi"}, reps=2)
ca, aa, h1 = rmsd_vs(r_norm["cif"], r_tlofi["cif"])
print(f"+triatt_lofi  wall={r_tlofi['walls']} delta={r_tlofi['wall_min']-r_norm['wall_min']:+.3f}s CA={ca:.3f} AA={aa:.3f} 1st={h1:.3f} plddt={r_tlofi['plddt']} clk={r_tlofi['clk']}", flush=True)

# 3. ws_ln_resid on normal
r_wsln = run_fold("norm_ws_ln_resid", base_levers | {"ws_ln_resid"}, reps=2)
ca, aa, h1 = rmsd_vs(r_norm["cif"], r_wsln["cif"])
print(f"+ws_ln_resid  wall={r_wsln['walls']} delta={r_wsln['wall_min']-r_norm['wall_min']:+.3f}s CA={ca:.3f} AA={aa:.3f} 1st={h1:.3f} plddt={r_wsln['plddt']} clk={r_wsln['clk']}", flush=True)

# 4. dit_hifi2 + dit_mask8 on normal (with replay timing!)
r_dh2 = run_fold("norm_dit_hifi2_m8", base_levers | {"dit_hifi2", "dit_mask8"}, reps=2, time_replay=True)
ca, aa, h1 = rmsd_vs(r_norm["cif"], r_dh2["cif"])
print(f"+dit_hifi2+m8 wall={r_dh2['walls']} replay={r_dh2['replay_min']:.3f}s (d_rep={r_dh2['replay_min']-r_norm['replay_min']:+.3f}s) CA={ca:.3f} AA={aa:.3f} 1st={h1:.3f} plddt={r_dh2['plddt']} clk={r_dh2['clk']}", flush=True)

# 5. Current BH_LEVERS_FAST (with replay timing!)
import tt_bio.boltz2 as B2
r_fast = run_fold("fast", B2.BH_LEVERS_FAST, reps=2, time_replay=True)
ca, aa, h1 = rmsd_vs(r_norm["cif"], r_fast["cif"])
print(f"FAST     wall={r_fast['walls']} replay={r_fast['replay_min']:.3f}s (d_rep={r_fast['replay_min']-r_norm['replay_min']:+.3f}s) CA={ca:.3f} AA={aa:.3f} 1st={h1:.3f} plddt={r_fast['plddt']} clk={r_fast['clk']}", flush=True)

# 6. NOW TEST dit_w8: cast token_transformer matmul weights to bfloat8_b in-place!
diff_mod = model.structure_module.score_model.diffusion_module._tt_module
tok = diff_mod.token_transformer
n_cast = 0
def cast_b8(t):
    if t is None or t.dtype == ttnn.bfloat8_b:
        return t
    o = ttnn.typecast(t, ttnn.bfloat8_b)
    ttnn.deallocate(t)
    return o

for layer in tok.layers:
    apb = layer.pair_bias_attn
    for attr in ("qkv_weight", "g_weight", "o_weight"):
        setattr(apb, attr, cast_b8(getattr(apb, attr)))
        n_cast += 1
    apb._cat_w.clear()
    tr = layer.transition
    for attr in ("swish_weight", "gates_weight", "a_to_b_weight", "b_to_a_weight", "output_projection_weight"):
        if getattr(tr, attr, None) is not None:
            setattr(tr, attr, cast_b8(getattr(tr, attr)))
            n_cast += 1
    if getattr(tr, "_w3", None) is not None:
        tr._w3 = cast_b8(tr._w3)
        n_cast += 1
# Also cast hoisted _cond_cache weights (sw, bw, op_w)!
if "ws" in tok._cond_cache:
    sw, sb, bw = tok._cond_cache["ws"]
    tok._cond_cache["ws"] = (cast_b8(sw), sb, cast_b8(bw))
    n_cast += 2
if "w" in tok._cond_cache:
    ad_w, ad_b, op_w, op_b = tok._cond_cache["w"]
    tok._cond_cache["w"] = (cast_b8(ad_w), ad_b, cast_b8(op_w), op_b)
    n_cast += 2
print(f"Cast {n_cast} token_transformer weight tensors to bfloat8_b!", flush=True)

r_w8_norm = run_fold("norm_dit_w8_hifi2", base_levers | {"dit_hifi2", "dit_mask8"}, reps=2, time_replay=True)
ca, aa, h1 = rmsd_vs(r_norm["cif"], r_w8_norm["cif"])
print(f"NORM+dit_w8+h2 wall={r_w8_norm['walls']} replay={r_w8_norm['replay_min']:.3f}s (d_rep_vs_h2={r_w8_norm['replay_min']-r_dh2['replay_min']:+.3f}s, vs_norm={r_w8_norm['replay_min']-r_norm['replay_min']:+.3f}s) CA={ca:.3f} AA={aa:.3f} 1st={h1:.3f} plddt={r_w8_norm['plddt']} clk={r_w8_norm['clk']}", flush=True)

r_w8_fast = run_fold("fast_dit_w8", B2.BH_LEVERS_FAST | {"triatt_lofi", "ws_ln_resid"}, reps=2, time_replay=True)
ca, aa, h1 = rmsd_vs(r_norm["cif"], r_w8_fast["cif"])
ca_f, aa_f, h1_f = rmsd_vs(r_fast["cif"], r_w8_fast["cif"])
print(f"FAST+dit_w8+tlofi+wsln wall={r_w8_fast['walls']} replay={r_w8_fast['replay_min']:.3f}s (d_rep_vs_fast={r_w8_fast['replay_min']-r_fast['replay_min']:+.3f}s) vs_norm CA={ca:.3f} AA={aa:.3f} 1st={h1:.3f} | vs_fast CA={ca_f:.3f} 1st={h1_f:.3f} plddt={r_w8_fast['plddt']} clk={r_w8_fast['clk']}", flush=True)
