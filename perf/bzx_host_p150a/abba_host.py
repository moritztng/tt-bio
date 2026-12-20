#!/usr/bin/env python3
import argparse, hashlib, json, os, statistics, subprocess, sys, time
from pathlib import Path

def run_leg(tree: Path, label: str, n_warm: int, n_timed: int, out_json: Path):
    code = r"""
import hashlib, json, os, sys, time
from pathlib import Path
tree = Path(sys.argv[1])
n_warm, n_timed = int(sys.argv[2]), int(sys.argv[3])
out_json = Path(sys.argv[4])
sys.path.insert(0, str(tree))
sys.path.insert(0, str(tree / "scripts" / "gpu_vs_tt"))
import tt_bio.tenstorrent as T
import tt_baseline as B
sys.path.insert(0, str(tree / "perf"))
import clocksample
from tt_bio.main import (_resolve_sampling_steps, _resolve_recycling_steps,
                         _detect_p300_devices, _find_ttnn_mesh_graph_descriptor)
assert Path(T.__file__).resolve().is_relative_to(tree), T.__file__
if _detect_p300_devices() and not os.environ.get("TT_MESH_GRAPH_DESC_PATH"):
    mgd = _find_ttnn_mesh_graph_descriptor("p150_mesh_graph_descriptor.textproto")
    if mgd:
        os.environ["TT_MESH_GRAPH_DESC_PATH"] = mgd
B.SAMPLING_STEPS = _resolve_sampling_steps(None, "boltz2")
snap = list(sys.path)
sys.path.insert(0, str(tree / "perf" / "other512"))
from fold_ab_multi import patch_boltz2_cfg
sys.path[:] = snap
B.RECYCLING_STEPS = _resolve_recycling_steps(None, "boltz2")
patch_boltz2_cfg(diffusion_trace=True)
fixdir = tree / "perf" / "size512" / "fixtures"
tgt, a3m = fixdir / "cdk2x2_512.yaml", fixdir / "cdk2x2_512.a3m"
msa_dir = tree / ".msa_xmodel_boltz2_512"
one_fold, meta, state = B.build_fold(
    "boltz2", msa_dir, tgt, a3m, fast=False, instrument=False, trace=True, recycling_steps=None
)[:3]
rows = []
for i in range(n_warm + n_timed):
    c0, p0 = time.thread_time(), time.process_time()
    with clocksample.during(period=0.5) as clk:
        fs, res = one_fold()
    c1, p1 = time.thread_time(), time.process_time()
    cs = clk.summary().get(0) or {}
    plddt = float(res.get("plddt", -1)) if isinstance(res, dict) else -1.0
    coords_h = ""
    if isinstance(res, dict):
        for ck in ("coords", "positions", "atom_positions", "cif_sha256", "sha256", "digest"):
            if ck in res and res[ck] is not None:
                v = res[ck]
                if isinstance(v, str):
                    coords_h = v[:16]
                else:
                    import numpy as np
                    arr = np.asarray(v, dtype=np.float32)
                    coords_h = hashlib.sha256(arr.tobytes()).hexdigest()[:16]
                break
        if not coords_h and "cif" in res and res["cif"]:
            coords_h = hashlib.sha256(res["cif"].encode()).hexdigest()[:16]
    rec = dict(
        i=i, warm=(i < n_warm),
        fold_s=round(fs, 5),
        main_cpu_s=round(c1 - c0, 5),
        proc_cpu_s=round(p1 - p0, 5),
        host_frac=round((c1 - c0) / fs, 4),
        aiclk_med=cs.get("median"),
        aiclk_min=cs.get("min"),
        plddt=round(plddt, 6),
        coords_h=coords_h,
        res_keys=sorted(res.keys()) if isinstance(res, dict) else [],
        grid=[int(T.COMPUTE_GRID_MAIN[0]), int(T.COMPUTE_GRID_MAIN[1])],
    )
    rows.append(rec)
    print("  [{}] warm={} fold={:.4f}s main_cpu={:.4f}s host_frac={:.4f} clk={}/{} plddt={} h={}".format(i, rec["warm"], rec["fold_s"], rec["main_cpu_s"], rec["host_frac"], rec["aiclk_med"], rec["aiclk_min"], rec["plddt"], coords_h), flush=True)
out_json.write_text(json.dumps(rows, indent=2))
"""
    print(f"=== LEG {label} ({tree}) ===", flush=True)
    env = dict(os.environ)
    env.setdefault("TT_VISIBLE_DEVICES", "2")
    env.setdefault("TT_BIO_LEASE_CARDS", "2")
    env.setdefault("TT_BIO_LEASE_HOLDER", "worker:bzx-host-p150a")
    subprocess.check_call(
        [sys.executable, "-c", code, str(tree), str(n_warm), str(n_timed), str(out_json)],
        env=env,
    )
    return json.loads(out_json.read_text())

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--cand", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--n-warm", type=int, default=2)
    ap.add_argument("--n-timed", type=int, default=4)
    ap.add_argument("--pattern", default="ABBA")
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    legs = []
    for idx, ch in enumerate(a.pattern):
        tree = a.base if ch == "A" else a.cand
        rows = run_leg(tree, f"{idx}_{ch}", a.n_warm, a.n_timed, a.out_dir / f"leg_{idx}_{ch}.json")
        legs.append((ch, rows))
    timed_a = [r for ch, rs in legs if ch == "A" for r in rs if not r["warm"]]
    timed_b = [r for ch, rs in legs if ch == "B" for r in rs if not r["warm"]]
    # Pair B-A per position inside ABBA (or matched index across legs)
    def stats(xs):
        m = statistics.mean(xs)
        se = statistics.stdev(xs) / (len(xs) ** 0.5) if len(xs) > 1 else 0.0
        return round(m, 5), round(se, 5)
    # balanced by leg mean:
    leg_means_a = [statistics.mean(r["fold_s"] for r in rs if not r["warm"]) for ch, rs in legs if ch == "A"]
    leg_means_b = [statistics.mean(r["fold_s"] for r in rs if not r["warm"]) for ch, rs in legs if ch == "B"]
    fold_a, fold_a_se = stats([r["fold_s"] for r in timed_a])
    fold_b, fold_b_se = stats([r["fold_s"] for r in timed_b])
    cpu_a, cpu_a_se = stats([r["main_cpu_s"] for r in timed_a])
    cpu_b, cpu_b_se = stats([r["main_cpu_s"] for r in timed_b])
    hf_a = round(statistics.mean(r["host_frac"] for r in timed_a), 4)
    hf_b = round(statistics.mean(r["host_frac"] for r in timed_b), 4)
    # paired differences within each AB / BA half
    pair_deltas = []
    pair_cpu_deltas = []
    for i in range(0, len(legs), 2):
        (c1, r1), (c2, r2) = legs[i], legs[i + 1]
        t1 = [r for r in r1 if not r["warm"]]
        t2 = [r for r in r2 if not r["warm"]]
        for x, y in zip(t1, t2):
            if c1 == "A" and c2 == "B":
                pair_deltas.append(y["fold_s"] - x["fold_s"])
                pair_cpu_deltas.append(y["main_cpu_s"] - x["main_cpu_s"])
            elif c1 == "B" and c2 == "A":
                pair_deltas.append(x["fold_s"] - y["fold_s"])
                pair_cpu_deltas.append(x["main_cpu_s"] - y["main_cpu_s"])
    d_mean, d_se = stats(pair_deltas)
    dc_mean, dc_se = stats(pair_cpu_deltas)
    plddt_a = sorted({r["plddt"] for r in timed_a})
    plddt_b = sorted({r["plddt"] for r in timed_b})
    summary = dict(
        pattern=a.pattern, n_a=len(timed_a), n_b=len(timed_b),
        fold_a_mean=fold_a, fold_a_se=fold_a_se,
        fold_b_mean=fold_b, fold_b_se=fold_b_se,
        balanced_delta_s=d_mean, balanced_se_s=d_se,
        main_cpu_a_mean=cpu_a, main_cpu_b_mean=cpu_b,
        main_cpu_delta_s=dc_mean, main_cpu_delta_se_s=dc_se,
        host_frac_a=hf_a, host_frac_b=hf_b,
        plddt_a=plddt_a, plddt_b=plddt_b,
        exact_plddt=(plddt_a == plddt_b),
    )
    (a.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\nSUMMARY:", json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
