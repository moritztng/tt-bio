import hashlib, json, os, sys, time
from pathlib import Path

tree = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(tree))
sys.path.insert(0, str(tree / "scripts" / "gpu_vs_tt"))
sys.path.insert(0, str(tree / "perf"))
sys.path.insert(0, str(tree / "perf" / "other512"))

import numpy as np
import ttnn
import tt_bio.tenstorrent as T
import tt_bio.triatt_sdpa_tail as TST
import tt_bio.boltz2 as B2
import tt_baseline as B
import clocksample
from fold_ab_multi import patch_boltz2_cfg
from Bio.PDB import MMCIFParser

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
    return kabsch_rmsd(ca0, ca1), kabsch_rmsd(aa0, aa1), kabsch_rmsd(ca0[:h], ca1[:h])

_orig_exec = ttnn.execute_trace
_replay = [0.0, 0]
def _timed_exec(dev, tid, *a, **kw):
    ttnn.synchronize_device(dev)
    t0 = time.perf_counter()
    r = _orig_exec(dev, tid, *a, **kw)
    ttnn.synchronize_device(dev)
    _replay[0] += time.perf_counter() - t0
    _replay[1] += 1
    return r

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

B.RECYCLING_STEPS = 3
patch_boltz2_cfg(diffusion_trace=True)
one_fold, meta, state = B.build_fold("boltz2", msa_dir, tgt, a3m, fast=False, trace=True, recycling_steps=3)[:3]
struct_dir = Path(meta["struct_dir"])
model = state.model
base_levers = model._levers

def run_fold(tag, levers, reps=2):
    model._levers = levers
    ttnn.execute_trace = _timed_exec
    walls, reps_s = [], []
    cif_copy = out_dir / f"{tag}.cif"
    clk_sum = None
    for _ in range(reps):
        _replay[0], _replay[1] = 0.0, 0
        with clocksample.during(period=0.5) as clk:
            t0 = time.perf_counter()
            one_fold()
            dt = time.perf_counter() - t0
        clk_sum = clk.summary()
        walls.append(round(dt, 3))
        reps_s.append(round(_replay[0], 3))
    ttnn.execute_trace = _orig_exec
    cifs = sorted(struct_dir.rglob("*.cif"))
    cif_copy.write_bytes(cifs[0].read_bytes())
    return {"walls": walls, "rep_min": min(reps_s), "reps": reps_s, "cif": cif_copy, "clk": clk_sum}

run_fold("cold", base_levers, reps=1)
r_norm = run_fold("w8_norm", base_levers, reps=2)
print(f"NORMAL          walls={r_norm['walls']} replay={r_norm['reps']} clk={r_norm['clk']}", flush=True)

r_fast = run_fold("w8_fast", B2.BH_LEVERS_FAST, reps=2)
ca, aa, h1 = rmsd_vs(r_norm["cif"], r_fast["cif"])
print(f"FAST (baseline) walls={r_fast['walls']} replay={r_fast['reps']} d_rep={r_fast['rep_min']-r_norm['rep_min']:+.3f}s CA={ca:.3f} AA={aa:.3f} 1st={h1:.3f} clk={r_fast['clk']}", flush=True)

# Now cast token_transformer matmul weights to bfloat8_b in-place!
diff_mod = model.structure_module.score_model.module
tok = diff_mod.token_transformer
def cast_b8(t):
    if t is None or t.dtype == ttnn.bfloat8_b:
        return t
    o = ttnn.typecast(t, ttnn.bfloat8_b)
    ttnn.deallocate(t)
    return o

n_cast = 0
for layer in tok.layers:
    apb = layer.attn_pair_bias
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
if "ws" in tok._cond_cache:
    sw, sb, bw = tok._cond_cache["ws"]
    tok._cond_cache["ws"] = (cast_b8(sw), sb, cast_b8(bw))
    n_cast += 2
if "w" in tok._cond_cache:
    ad_w, ad_b, op_w, op_b = tok._cond_cache["w"]
    tok._cond_cache["w"] = (cast_b8(ad_w), ad_b, cast_b8(op_w), op_b)
    n_cast += 2
# Reset cached diffusion traces so they recapture with bfp8 weights!
model.structure_module.score_model.drop_traces() if hasattr(model.structure_module.score_model, "drop_traces") else None
for attr in ("_diff_trace", "_trace", "_traces"):
    if hasattr(model.structure_module.score_model, attr):
        val = getattr(model.structure_module.score_model, attr)
        if isinstance(val, dict):
            val.clear()
T.account_state.drop() if hasattr(T.account_state, "drop") else None
print(f"Cast {n_cast} token_transformer weight tensors to bfloat8_b!", flush=True)

r_w8_n = run_fold("w8_on_norm", base_levers, reps=2)
ca, aa, h1 = rmsd_vs(r_norm["cif"], r_w8_n["cif"])
print(f"NORM+dit_w8     walls={r_w8_n['walls']} replay={r_w8_n['reps']} d_rep={r_w8_n['rep_min']-r_norm['rep_min']:+.3f}s CA={ca:.3f} AA={aa:.3f} 1st={h1:.3f} clk={r_w8_n['clk']}", flush=True)

r_w8_f = run_fold("w8_on_fast", B2.BH_LEVERS_FAST | {"triatt_lofi", "ws_ln_resid"}, reps=2)
ca, aa, h1 = rmsd_vs(r_norm["cif"], r_w8_f["cif"])
print(f"FAST+w8+tl+ws   walls={r_w8_f['walls']} replay={r_w8_f['reps']} d_rep_vs_norm={r_w8_f['rep_min']-r_norm['rep_min']:+.3f}s (vs_fast={r_w8_f['rep_min']-r_fast['rep_min']:+.3f}s) CA={ca:.3f} AA={aa:.3f} 1st={h1:.3f} clk={r_w8_f['clk']}", flush=True)
