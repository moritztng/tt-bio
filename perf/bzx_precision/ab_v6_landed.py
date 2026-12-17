"""What the LANDED Blackhole normal set is worth, benchlocked, on the page cell.

6-pair interleaved ABBA of the normal set as users get it today (A = the landed set minus dit_hifi2, dit_mask8,
dit_w8) against the landed default (B), the same pair for --fast, and landed normal against landed fast. Measures
warm wall, the device-synced 200-step traced replay, AICLK sampled during the fold, and the cdk2x2_512 CA / all-atom
/ 1st-half deviation A vs B. Accuracy is graded elsewhere (44 folds, 11 complexes, seeds 101-104); this answers
only "seconds per fold".
"""
import json, statistics, sys, time
from pathlib import Path

tree = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(tree))
sys.path.insert(0, str(tree / "scripts" / "gpu_vs_tt"))
sys.path.insert(0, str(tree / "perf"))
sys.path.insert(0, str(tree / "perf" / "other512"))

import numpy as np
import ttnn
import tt_bio.tenstorrent as T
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
    return round(kabsch_rmsd(ca0, ca1), 4), round(kabsch_rmsd(aa0, aa1), 4), round(kabsch_rmsd(ca0[:h], ca1[:h]), 4)


fixdir = tree / "perf" / "size512" / "fixtures"
tgt, a3m = fixdir / "cdk2x2_512.yaml", fixdir / "cdk2x2_512.a3m"
msa_dir = tree / ".msa_xmodel_boltz2_512"
out_dir = tree / "perf" / "bzx_precision" / "ab_v6"
out_dir.mkdir(parents=True, exist_ok=True)

B.RECYCLING_STEPS = 3
patch_boltz2_cfg(diffusion_trace=True)
one_fold, meta, state = B.build_fold("boltz2", msa_dir, tgt, a3m, fast=False, trace=True, recycling_steps=3)[:3]
struct_dir = Path(meta["struct_dir"])
model = state.model
sm = model.structure_module.score_model

W8 = {"dit_hifi2", "dit_mask8", "dit_w8"}   # what this family landed in normal (run9 grade: PASS)
NORM = B2.BH_LEVERS_NORMAL
FAST = B2.BH_LEVERS_FAST
NORM_PRE = NORM - W8   # the normal set on origin/main today
FAST_PRE = FAST - W8   # FAST composes over NORMAL, so it carried the set too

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
    model._levers = levers
    # 1 warmup fold per switch to capture the arm's trace so compile/capture isn't billed to timed fold
    one_fold()
    _rep[0] = 0.0
    with clocksample.during(period=0.5) as clk:
        t0 = time.perf_counter()
        one_fold()
        dt = time.perf_counter() - t0
    cs = clk.summary()
    cif_path = None
    if save_tag:
        cifs = sorted(struct_dir.rglob("*.cif"))
        cif_path = out_dir / f"{save_tag}.cif"
        cif_path.write_bytes(cifs[0].read_bytes())
    return dt, _rep[0], cs, cif_path

# Cold warmup for all 4 sets
for lv in (NORM_PRE, NORM, FAST_PRE, FAST):
    fold_once(lv)

def abba(name, levers_a, levers_b, pairs=6):
    da, db, ra, rb, deltas, rdeltas, clks = [], [], [], [], [], [], []
    cif_a = cif_b = None
    for i in range(pairs):
        order = ("A", "B") if i % 2 == 0 else ("B", "A")
        vals = {}
        for side in order:
            lv = levers_a if side == "A" else levers_b
            tag = f"{name}_{side}" if i == 0 else None
            dt, rep, cs, cp = fold_once(lv, save_tag=tag)
            vals[side] = (dt, rep, cs)
            if side == "A" and cp: cif_a = cp
            if side == "B" and cp: cif_b = cp
            clks.append(cs.get(0, {}).get("median", 0))
        da.append(vals["A"][0]); db.append(vals["B"][0])
        ra.append(vals["A"][1]); rb.append(vals["B"][1])
        deltas.append(vals["B"][0] - vals["A"][0])
        rdeltas.append(vals["B"][1] - vals["A"][1])
    ca, aa, h1 = rmsd_vs(cif_a, cif_b)
    res = {
        "name": name, "pairs": pairs,
        "A_med": round(statistics.median(da), 3),
        "B_med": round(statistics.median(db), 3),
        "delta_med": round(statistics.median(deltas), 3),
        "deltas": [round(x, 3) for x in deltas],
        "rep_A_med": round(statistics.median(ra), 3),
        "rep_B_med": round(statistics.median(rb), 3),
        "rep_delta_med": round(statistics.median(rdeltas), 3),
        "ca": ca, "aa": aa, "half1": h1,
        "aiclk_min_med": min(clks) if clks else 0,
    }
    print(json.dumps(res), flush=True)
    return res

results = [
    abba("NORMAL_PRE_vs_NORMAL_LANDED", NORM_PRE, NORM, pairs=6),
    abba("FAST_PRE_vs_FAST_LANDED", FAST_PRE, FAST, pairs=6),
    abba("NORMAL_LANDED_vs_FAST_LANDED", NORM, FAST, pairs=6),
]
(out_dir / "summary.json").write_text(json.dumps(results, indent=2))
print("AB_V6_DONE", flush=True)
