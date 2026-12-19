"""End-to-end cdk2x2_512 fold parity, reachability STATS, CIF digests, and per-copy CA RMSD."""
import hashlib, json, os, shutil, sys, time
from pathlib import Path
import numpy as np

WT = Path("/home/ttuser/.coworker/wt/bzx-atom-fuse")
sys.path.insert(0, str(WT))
sys.path.insert(0, str(WT / "scripts" / "gpu_vs_tt"))

import tt_bio.tenstorrent as T
import tt_baseline as B
from tt_bio import opm_fused as OF, atom_dit_fuse as ADF, sparse_bmm as SBMM, sdpa_generic as SG
from tt_bio.main import _resolve_sampling_steps, _resolve_recycling_steps

def ca_coords(cif_path: Path):
    xs = []
    for line in cif_path.read_text().splitlines():
        if not line.startswith("ATOM "):
            continue
        p = line.split()
        if p[3] == "CA":
            xs.append([float(p[10]), float(p[11]), float(p[12])])
    return np.array(xs, dtype=np.float64)

def kabsch_rmsd(P, Q):
    Pc = P - P.mean(0)
    Qc = Q - Q.mean(0)
    U, S, Vt = np.linalg.svd(Pc.T @ Qc)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    diff = Pc @ R.T - Qc
    return float(np.sqrt((diff ** 2).sum(axis=1).mean()))

def main():
    B.SAMPLING_STEPS = _resolve_sampling_steps(None, "boltz2")
    B.RECYCLING_STEPS = _resolve_recycling_steps(None, "boltz2")
    snap = list(sys.path)
    sys.path.insert(0, str(WT / "perf" / "other512"))
    from fold_ab_multi import patch_boltz2_cfg
    sys.path[:] = snap
    patch_boltz2_cfg(diffusion_trace=True)

    out_dir = WT / "perf" / "bzx_atom_fuse" / "out" / "parity"
    out_dir.mkdir(parents=True, exist_ok=True)
    fx = WT / "perf" / "size512" / "fixtures"
    yaml_p = fx / "cdk2x2_512.yaml"
    a3m_p = fx / "cdk2x2_512.a3m"
    msa_dir = WT / ".msa_xmodel_boltz2_512"
    one_fold, meta, state = B.build_fold("boltz2", msa_dir, yaml_p, a3m_p, fast=False, trace=True)[:3]
    struct_dir = Path(meta["struct_dir"])

    holders = [o for o in [state.model, *vars(state.model).values()]
               if isinstance(getattr(o, "_levers", None), frozenset)]
    base_levers = {id(o): o._levers for o in holders}

    # Count atom_dit_fuse & sparse_bmm & atom_frame invocations
    orig_qkvg = ADF.adaln_qkvg
    orig_sbmm = SBMM.sparse_bmm
    counts = {"adf": 0, "sbmm": 0}
    def wrap_qkvg(*a, **kw):
        counts["adf"] += 1
        return orig_qkvg(*a, **kw)
    def wrap_sbmm(*a, **kw):
        r = orig_sbmm(*a, **kw)
        if r is not None:
            counts["sbmm"] += 1
        return r
    ADF.adaln_qkvg = wrap_qkvg
    SBMM.sparse_bmm = wrap_sbmm

    def set_extra(names):
        add = T.parse_levers(names) if names else frozenset()
        for o in holders:
            o._levers = base_levers[id(o)] | add

    set_extra("")
    t0, m0 = one_fold()
    p0 = m0.get("complex_plddt", m0.get("plddt"))
    print(f"[cold base] {t0:.3f}s plddt={p0}", flush=True)

    arms = [
        ("base", ""),
        ("atom_sdpa_frame", "atom_sdpa_frame"),
        ("dit_sparse_a2t", "dit_sparse_a2t"),
        ("opm_fused", "opm_fused"),
        ("atom_dit_fuse", "atom_dit_fuse"),
        ("stack_all", "opm_fused,atom_dit_fuse,dit_sparse_a2t"),
        ("base_repeat", ""),
    ]
    results = {}
    base_ca = None
    for name, lv in arms:
        OF.STATS[:] = [0, 0]
        counts["adf"] = counts["sbmm"] = 0
        set_extra(lv)
        fold_s, m = one_fold()
        cifs = sorted(struct_dir.glob("*.cif"))
        cif = cifs[0]
        dst = out_dir / f"{name}.cif"
        shutil.copyfile(cif, dst)
        sha = hashlib.sha256(cif.read_bytes()).hexdigest()[:16]
        plddt = m.get("complex_plddt", m.get("plddt"))
        ca = ca_coords(dst)
        if base_ca is None:
            base_ca = ca
            r_all = r_c1 = r_c2 = 0.0
        else:
            half = len(ca) // 2
            r_all = kabsch_rmsd(ca, base_ca)
            r_c1 = kabsch_rmsd(ca[:half], base_ca[:half])
            r_c2 = kabsch_rmsd(ca[half:], base_ca[half:])
        rec = {
            "fold_s": round(fold_s, 3), "sha": sha, "plddt": round(float(plddt), 5),
            "ca_all": round(r_all, 4), "ca_c1": round(r_c1, 4), "ca_c2": round(r_c2, 4),
            "opm_stats": list(OF.STATS), "adf_calls": counts["adf"], "sbmm_calls": counts["sbmm"],
        }
        results[name] = rec
        c_adf, c_sbmm = counts["adf"], counts["sbmm"]
        print(f"[{name:16s}] {fold_s:6.3f}s sha={sha} plddt={plddt:.5f} "
              f"CA(all={r_all:.4f} c1={r_c1:.4f} c2={r_c2:.4f}) opm={OF.STATS} adf={c_adf} sbmm={c_sbmm}", flush=True)
    (out_dir / "summary.json").write_text(json.dumps(results, indent=2))

if __name__ == "__main__":
    main()
