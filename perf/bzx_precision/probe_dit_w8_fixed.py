"""Probe dit_w8 FIXED (preserving _cat_w and _w3 so dit_qkvf, dit_gres, dit_act_l1, dit_fc123g stay 100% served!)
plus dit_qkvf_h4 off, atom_w8, dit_lean on origin/main (659e18c1f), cdk2x2_512."""
import json, sys, time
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
import tt_bio.mm_gres as MMG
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
    return (round(kabsch_rmsd(ca0, ca1), 3),
            round(kabsch_rmsd(aa0, aa1), 3),
            round(kabsch_rmsd(ca0[:h], ca1[:h]), 3))


_orig_sdpa_tail = TST.sdpa_tail
def _patched_sdpa_tail(q, k, v, mask, g, wo, z_in, z_out, scale, rows=None, out_t=False, ckc=None):
    if ckc is None and T.lever("triatt_lofi") and T.lofi_allowed():
        ckc = (ttnn.MathFidelity.LoFi, True, False, False)
    return _orig_sdpa_tail(q, k, v, mask, g, wo, z_in, z_out, scale, rows=rows, out_t=out_t, ckc=ckc)
TST.sdpa_tail = _patched_sdpa_tail

fixdir = tree / "perf" / "size512" / "fixtures"
tgt, a3m = fixdir / "cdk2x2_512.yaml", fixdir / "cdk2x2_512.a3m"
msa_dir = tree / ".msa_xmodel_boltz2_512"
out_dir = tree / "perf" / "bzx_precision" / "probe_w8"
out_dir.mkdir(parents=True, exist_ok=True)

B.RECYCLING_STEPS = 3
patch_boltz2_cfg(diffusion_trace=True)
one_fold, meta, state = B.build_fold("boltz2", msa_dir, tgt, a3m, fast=False, trace=True, recycling_steps=3)[:3]
struct_dir = Path(meta["struct_dir"])
model = state.model
NORM = B2.BH_LEVERS_NORMAL
FAST = B2.BH_LEVERS_FAST
sm = model.structure_module.score_model
diff_mod = sm.module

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


def stats_snap():
    return {
        "qkvf": list(T.DIT_QKVF_STATS),
        "gres": list(T.DIT_GRES_STATS),
        "mmg": list(MMG.STATS),
        "fc123g_ref": len(T._DIT_FC123G_REFUSED),
        "shard_ref": len(T._TRANSITION_SHARD_REFUSED),
    }


def run_arm(name, levers, reps=2, ref_cif=None):
    sm._release_trace()
    model._levers = levers
    _rep[0], _rep[1] = 0.0, 0
    one_fold()
    st0 = stats_snap()
    walls, reps_s, clks = [], [], []
    for _ in range(reps):
        _rep[0], _rep[1] = 0.0, 0
        with clocksample.during(period=0.5) as clk:
            t0 = time.perf_counter()
            one_fold()
            dt = time.perf_counter() - t0
        cs = clk.summary()
        clks.append(cs.get(0, {}).get("median", 0))
        walls.append(round(dt, 3))
        reps_s.append(round(_rep[0], 3))
    st1 = stats_snap()
    d_qkvf = [st1["qkvf"][i] - st0["qkvf"][i] for i in range(2)]
    d_gres = [st1["gres"][i] - st0["gres"][i] for i in range(2)]
    cifs = sorted(struct_dir.rglob("*.cif"))
    cif_path = out_dir / f"{name}.cif"
    cif_path.write_bytes(cifs[0].read_bytes())
    rmsd = (0.0, 0.0, 0.0) if ref_cif is None else rmsd_vs(ref_cif, cif_path)
    row = {
        "name": name, "wall_min": min(walls), "walls": walls,
        "rep_min": min(reps_s), "reps": reps_s,
        "ca": rmsd[0], "aa": rmsd[1], "h1": rmsd[2], "clk": min(clks),
        "qkvf": d_qkvf, "gres": d_gres, "ref": [st1["fc123g_ref"], st1["shard_ref"]],
    }
    print("  {:26s} | wall={:.3f} rep={:.3f} | CA={:.3f} AA={:.3f} 1st={:.3f} | clk={} | qkvf={} gres={} ref={}".format(
        name, row["wall_min"], row["rep_min"], row["ca"], row["aa"], row["h1"],
        row["clk"], d_qkvf, d_gres, row["ref"]), flush=True)
    return row, cif_path


def cast_b8(t):
    if t is None or t.dtype == ttnn.bfloat8_b:
        return t
    o = ttnn.typecast(t, ttnn.bfloat8_b)
    ttnn.deallocate(t)
    return o


summary = []
r_norm, norm_cif = run_arm("NORMAL", NORM)
summary.append(r_norm)
r_fast, _ = run_arm("FAST", FAST, ref_cif=norm_cif)
summary.append(r_fast)
r_lean, _ = run_arm("FAST+dit_lean", FAST | {"dit_lean"}, ref_cif=norm_cif)
summary.append(r_lean)

# Cast token_transformer weights to bfloat8_b WITH _cat_w["w"] and _w3 PRESERVED!
tok = diff_mod.token_transformer
n_cast = 0
with T.levers(FAST):
    for layer in tok.layers:
        apb = layer.attn_pair_bias
        cw = apb._cat_weights()
        assert cw is not None, "cat_w was None inside levers(FAST)!"
        apb._cat_w["w"] = (cast_b8(cw[0]), cast_b8(cw[1]))
        n_cast += 2
        apb.qkv_weight = cast_b8(apb.qkv_weight)
        n_cast += 1
        tr = layer.transition
        w3 = tr._w123()
        assert w3 is not None, "_w123 was None inside levers(FAST)!"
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
print(f"\n>>> Cast {n_cast} token_transformer weights to bfloat8_b (preserving _cat_w/_w3!) <<<", flush=True)

r_w8_n, _ = run_arm("NORMAL+dit_w8", NORM, ref_cif=norm_cif)
summary.append(r_w8_n)
r_w8_f, _ = run_arm("FAST+dit_w8", FAST, ref_cif=norm_cif)
summary.append(r_w8_f)
r_w8_noh4, _ = run_arm("FAST+dit_w8-qkvf_h4", FAST - {"dit_qkvf_h4"}, ref_cif=norm_cif)
summary.append(r_w8_noh4)
r_w8_lean, _ = run_arm("FAST+dit_w8+dit_lean", FAST | {"dit_lean"}, ref_cif=norm_cif)
summary.append(r_w8_lean)

# Also cast atom encoder/decoder weights to bfloat8_b!
n_acast = 0
for mod in (diff_mod.encoder, diff_mod.decoder):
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
print(f"\n>>> Cast {n_acast} atom encoder/decoder weights to bfloat8_b <<<", flush=True)
r_w8_atom, _ = run_arm("FAST+dit_w8+atom_w8", FAST, ref_cif=norm_cif)
summary.append(r_w8_atom)

r_combo, _ = run_arm("FAST+w8+atom+tl-h4", (FAST | {"triatt_lofi"}) - {"dit_qkvf_h4"}, ref_cif=norm_cif)
summary.append(r_combo)

(out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
print("PROBE_W8_DONE", flush=True)
