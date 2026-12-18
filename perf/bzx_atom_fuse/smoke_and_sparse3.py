"""Verify dit_sparse_a2t + stack_all on 9LV4_512/9TY2_512/9W3L_512 (the 3 odd-k_span complexes)
and run multi-size smokes (256, 507, 768, 1024, 512 --fast) for opm_fused + atom_dit_fuse + dit_sparse_a2t."""
import hashlib, json, os, shutil, sys
from pathlib import Path
import numpy as np

WT = Path("/home/ttuser/.coworker/wt/bzx-atom-fuse")
sys.path.insert(0, str(WT))
sys.path.insert(0, str(WT / "scripts" / "gpu_vs_tt"))

import tt_bio.tenstorrent as T
import tt_baseline as B
from tt_bio import opm_fused as OF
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
    Pc, Qc = P - P.mean(0), Q - Q.mean(0)
    U, S, Vt = np.linalg.svd(Pc.T @ Qc)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    return float(np.sqrt(((Pc @ R.T - Qc) ** 2).sum(axis=1).mean()))

def run_pair(label, yaml_p, a3m_p, fast, extra_levers, out_dir):
    msa_dir = WT / f".msa_smoke_{label}"
    one_fold, meta, state = B.build_fold("boltz2", msa_dir, yaml_p, a3m_p, fast=fast, trace=True)[:3]
    struct_dir = Path(meta["struct_dir"])
    holders = [o for o in [state.model, *vars(state.model).values()]
               if isinstance(getattr(o, "_levers", None), frozenset)]
    base_l = {id(o): o._levers for o in holders}
    add = T.parse_levers(extra_levers)

    def fold_arm(on):
        OF.STATS[:] = [0, 0]
        for o in holders:
            o._levers = (base_l[id(o)] | add) if on else base_l[id(o)]
        s, m = one_fold()
        cif = sorted(struct_dir.glob("*.cif"))[0]
        dst = out_dir / f"{label}_{on if on else off}.cif"
        shutil.copyfile(cif, dst)
        sha = hashlib.sha256(cif.read_bytes()).hexdigest()[:16]
        plddt = float(m.get("complex_plddt", m.get("plddt")))
        ca = ca_coords(dst)
        return {"s": round(s, 3), "sha": sha, "plddt": round(plddt, 5), "opm": list(OF.STATS),
                "finite": bool(np.isfinite(ca).all()), "n_ca": int(len(ca))}, ca

    r_off, ca_off = fold_arm(False)
    r_on, ca_on = fold_arm(True)
    rmsd = kabsch_rmsd(ca_on, ca_off) if (r_off["finite"] and r_on["finite"] and len(ca_on) == len(ca_off) and len(ca_on) > 0) else float("nan")
    rec = {"label": label, "extra": extra_levers, "fast": fast, "off": r_off, "on": r_on, "ca_rmsd": round(rmsd, 4)}
    print(f"[{label:14s}] off={r_off[s]:.2f}s(plddt={r_off[plddt]:.4f},fin={r_off[finite]}) "
          f"on={r_on[s]:.2f}s(plddt={r_on[plddt]:.4f},fin={r_on[finite]}) "
          f"CA={rmsd:.4f}A opm={r_on[opm]}", flush=True)
    return rec

def main():
    B.SAMPLING_STEPS = _resolve_sampling_steps(None, "boltz2")
    B.RECYCLING_STEPS = _resolve_recycling_steps(None, "boltz2")
    snap = list(sys.path)
    sys.path.insert(0, str(WT / "perf" / "other512"))
    from fold_ab_multi import patch_boltz2_cfg
    sys.path[:] = snap
    patch_boltz2_cfg(diffusion_trace=True)

    out_dir = WT / "perf" / "bzx_atom_fuse" / "out" / "smoke"
    out_dir.mkdir(parents=True, exist_ok=True)
    fx = WT / "perf" / "size512" / "fixtures"
    spd = Path("/home/ttuser/spd-data")
    results = []

    # 1. Previously-collapsed odd k_span complexes for dit_sparse_a2t (and stack_all)
    for stem in ("9LV4_512", "9TY2_512", "9W3L_512"):
        yp = spd / "inputs" / f"{stem}.yaml"
        # Check if yaml embeds msa or has paired a3m
        if yp.exists():
            a3m_cand = spd / "msa" / f"{stem}.a3m"
            a3m = a3m_cand if a3m_cand.exists() else None
            try:
                results.append(run_pair(f"sp_{stem}", yp, a3m, False, "dit_sparse_a2t", out_dir))
                results.append(run_pair(f"all_{stem}", yp, a3m, False, "opm_fused,atom_dit_fuse,dit_sparse_a2t", out_dir))
            except Exception as exc:
                print(f"[{stem}] ERROR: {exc}", flush=True)
                results.append({"label": stem, "error": str(exc)})

    # 2. Multi-size + --fast smokes for full stack
    stack = "opm_fused,atom_dit_fuse,dit_sparse_a2t"
    for lbl, sz, fast in [
        ("sz256", 256, False),
        ("sz507", 507, False),
        ("sz512_fast", 512, True),
        ("sz768", 768, False),
        ("sz1024", 1024, False),
    ]:
        yp = fx / f"cdk2x2_{sz}.yaml"
        ap = fx / f"cdk2x2_{sz}.a3m"
        if not yp.exists():
            print(f"[{lbl}] fixture missing: {yp}", flush=True)
            continue
        try:
            results.append(run_pair(lbl, yp, ap if ap.exists() else None, fast, stack, out_dir))
        except Exception as exc:
            print(f"[{lbl}] ERROR: {exc}", flush=True)
            results.append({"label": lbl, "error": str(exc)})

    (out_dir / "summary.json").write_text(json.dumps(results, indent=2))
    print("ALL SMOKES COMPLETE", flush=True)

if __name__ == "__main__":
    main()
