"""Clean ABBA timing for S9 fallback (trimul_t1_fgate,trimul_t1_fgmask,trimul_ln_fused)
on top of origin/main BH_LEVERS_NORMAL (includes dit_qkvg_104), cdk2x2_512 normal, traced.
Samples AICLK and loadavg during every fold; records device-synced diffusion replay time,
warm fold wall, CIF sha256, and Kabsch CA/AA/1st-half RMSD.
"""
import hashlib, json, os, statistics, sys, time
from pathlib import Path

tree = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(tree))
sys.path.insert(0, str(tree / "scripts" / "gpu_vs_tt"))
sys.path.insert(0, str(tree / "perf"))
sys.path.insert(0, str(tree / "perf" / "other512"))

import numpy as np
import ttnn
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
    return (
        round(kabsch_rmsd(ca0, ca1), 4),
        round(kabsch_rmsd(aa0, aa1), 4),
        round(kabsch_rmsd(ca0[:h], ca1[:h]), 4),
    )


def get_load1():
    return round(os.getloadavg()[0], 2)


fixdir = tree / "perf" / "size512" / "fixtures"
tgt, a3m = fixdir / "cdk2x2_512.yaml", fixdir / "cdk2x2_512.a3m"
msa_dir = tree / ".msa_xmodel_boltz2_512"
out_dir = tree / "perf" / "bzx_precision" / "ab_s9_fb"
out_dir.mkdir(parents=True, exist_ok=True)

B.RECYCLING_STEPS = 3
patch_boltz2_cfg(diffusion_trace=True)
one_fold, meta, state = B.build_fold(
    "boltz2", msa_dir, tgt, a3m, fast=False, trace=True, recycling_steps=3
)[:3]
struct_dir = Path(meta["struct_dir"])
model = state.model
sm = model.structure_module.score_model

BASE = frozenset(B2.BH_LEVERS_NORMAL)
FB_ADD = frozenset({"trimul_t1_fgate", "trimul_t1_fgmask", "trimul_ln_fused"})
FB = BASE | FB_ADD
print(f"BASE ({len(BASE)}): {sorted(BASE)}", flush=True)
print(f"FB_ADD: {sorted(FB_ADD)}", flush=True)
print(f"chip_env={os.environ.get('TT_VISIBLE_DEVICES')} load1={get_load1()}", flush=True)

_orig_exec = ttnn.execute_trace
_rep = [0.0]


def _timed_exec(dev, tid, *a, **kw):
    ttnn.synchronize_device(dev)
    t0 = time.perf_counter()
    r = _orig_exec(dev, tid, *a, **kw)
    ttnn.synchronize_device(dev)
    _rep[0] += time.perf_counter() - t0
    return r


ttnn.execute_trace = _timed_exec


def fold_once(levers, save_tag=None):
    sm._release_trace()
    model._levers = set(levers)
    # 1 warmup fold per switch to capture the arm trace & avoid billing compile
    one_fold()
    l0 = get_load1()
    _rep[0] = 0.0
    with clocksample.during(period=0.25) as clk:
        t0 = time.perf_counter()
        one_fold()
        dt = time.perf_counter() - t0
    l1 = get_load1()
    cs = clk.summary()
    c0 = cs.get(0, {})
    cifs = sorted(struct_dir.rglob("*.cif"))
    raw = cifs[0].read_bytes()
    sha = hashlib.sha256(raw).hexdigest()[:16]
    cif_path = None
    if save_tag:
        cif_path = out_dir / f"{save_tag}.cif"
        cif_path.write_bytes(raw)
    return {
        "fold_s": dt,
        "rep_s": _rep[0],
        "clk_med": c0.get("median", 0),
        "clk_min": c0.get("min", 0),
        "clk_max": c0.get("max", 0),
        "clk_n": c0.get("n", 0),
        "load_pre": l0,
        "load_post": l1,
        "sha": sha,
        "cif_path": str(cif_path) if cif_path else None,
    }


def run_abba(name, levers_a, levers_b, quads=4):
    # Each quad is ABBA (2 pairs: (A, B) then (B, A)).
    pairs = []
    rows = []
    shas_a, shas_b = set(), set()
    cif_a = cif_b = None
    for q in range(quads):
        for p_idx, order in enumerate((("A", "B"), ("B", "A"))):
            vals = {}
            for side in order:
                lv = levers_a if side == "A" else levers_b
                tag = f"{name}_{side}" if (q == 0 and p_idx == 0) else None
                r = fold_once(lv, save_tag=tag)
                r["quad"] = q
                r["pair_in_quad"] = p_idx
                r["side"] = side
                rows.append(r)
                vals[side] = r
                if side == "A":
                    shas_a.add(r["sha"])
                    if r["cif_path"]:
                        cif_a = r["cif_path"]
                else:
                    shas_b.add(r["sha"])
                    if r["cif_path"]:
                        cif_b = r["cif_path"]
            pairs.append({
                "quad": q,
                "order": "".join(order),
                "d_fold": vals["B"]["fold_s"] - vals["A"]["fold_s"],
                "d_rep": vals["B"]["rep_s"] - vals["A"]["rep_s"],
            })
            print(
                f"{name} q{q} {pairs[-1]['order']} "
                f"A={vals['A']['fold_s']:.4f} B={vals['B']['fold_s']:.4f} "
                f"d={pairs[-1]['d_fold']:+.4f} "
                f"clkA={vals['A']['clk_med']} clkB={vals['B']['clk_med']} "
                f"load={vals['A']['load_post']}/{vals['B']['load_post']}",
                flush=True,
            )

    q_dfold = [
        0.5 * (pairs[2 * q]["d_fold"] + pairs[2 * q + 1]["d_fold"])
        for q in range(quads)
    ]
    q_drep = [
        0.5 * (pairs[2 * q]["d_rep"] + pairs[2 * q + 1]["d_rep"])
        for q in range(quads)
    ]
    a_rows = [r for r in rows if r["side"] == "A"]
    b_rows = [r for r in rows if r["side"] == "B"]
    mean_df = statistics.mean(q_dfold)
    se_df = statistics.stdev(q_dfold) / (len(q_dfold) ** 0.5) if len(q_dfold) > 1 else 0.0
    mean_dr = statistics.mean(q_drep)
    se_dr = statistics.stdev(q_drep) / (len(q_drep) ** 0.5) if len(q_drep) > 1 else 0.0
    ca, aa, h1 = rmsd_vs(cif_a, cif_b)
    summary = {
        "name": name,
        "quads": quads,
        "pairs": len(pairs),
        "A_fold_med": round(statistics.median(r["fold_s"] for r in a_rows), 4),
        "B_fold_med": round(statistics.median(r["fold_s"] for r in b_rows), 4),
        "balanced_fold_mean": round(mean_df, 4),
        "balanced_fold_se": round(se_df, 4),
        "quad_fold_deltas": [round(x, 4) for x in q_dfold],
        "quads_neg": sum(1 for x in q_dfold if x < 0),
        "raw_pair_fold_med": round(statistics.median(p["d_fold"] for p in pairs), 4),
        "A_rep_med": round(statistics.median(r["rep_s"] for r in a_rows), 4),
        "B_rep_med": round(statistics.median(r["rep_s"] for r in b_rows), 4),
        "balanced_rep_mean": round(mean_dr, 4),
        "balanced_rep_se": round(se_dr, 4),
        "clk_A_med": statistics.median(r["clk_med"] for r in a_rows),
        "clk_B_med": statistics.median(r["clk_med"] for r in b_rows),
        "clk_min": min(r["clk_min"] for r in rows if r["clk_min"] > 0),
        "load_med": round(statistics.median(r["load_post"] for r in rows), 2),
        "load_max": max(r["load_post"] for r in rows),
        "shas_A": sorted(shas_a),
        "shas_B": sorted(shas_b),
        "ca_rmsd": ca,
        "aa_rmsd": aa,
        "half1_rmsd": h1,
    }
    print(f"SUMMARY {json.dumps(summary)}", flush=True)
    return {"summary": summary, "pairs": pairs, "rows": rows}


# Cold warmup for both arms
print("Warming up BASE and FB...", flush=True)
fold_once(BASE)
fold_once(FB)

res_aa = run_abba("AA_BASE", BASE, BASE, quads=2)
res_fb = run_abba("BASE_vs_FB", BASE, FB, quads=4)
out = {"base_levers": sorted(BASE), "fb_add": sorted(FB_ADD), "aa": res_aa, "fb": res_fb}
(out_dir / "ab.json").write_text(json.dumps(out, indent=2))
print("AB_S9_FB_DONE", flush=True)
