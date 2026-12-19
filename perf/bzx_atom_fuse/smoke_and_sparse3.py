"""Verify dit_sparse_a2t + stack_all on 9LV4_512/9TY2_512/9W3L_512 (previously-collapsed odd k_span)
and run multi-size smokes (256, 507 ragged, 768, 1024, 512 --fast) for opm_fused + atom_dit_fuse + dit_sparse_a2t."""
import hashlib, json, shutil, sys, tempfile, time
from pathlib import Path
import numpy as np

WT = Path("/home/ttuser/.coworker/wt/bzx-atom-fuse")
sys.path.insert(0, str(WT))
sys.path.insert(0, str(WT / "scripts" / "gpu_vs_tt"))

import torch
import tt_bio.tenstorrent as T
import tt_baseline as B
from tt_bio import opm_fused as OF
from tt_bio.main import _resolve_sampling_steps, _resolve_recycling_steps
from tt_bio.worker import _WorkerState, _ensure_local_artifacts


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


def build_state(fast: bool):
    torch.set_grad_enabled(False)
    from tt_bio import esmfold2 as _E
    _noop = lambda *a, **k: None
    _E.set_progress(_noop)
    T.get_device(trace="diffusion")
    recycles = _resolve_recycling_steps(None, "boltz2")
    steps = _resolve_sampling_steps(None, "boltz2")
    work = Path(tempfile.mkdtemp(prefix="smoke-boltz2-"))
    struct_dir = work / "out"
    struct_dir.mkdir(parents=True, exist_ok=True)
    cfg = dict(
        model="boltz2", fast=fast, output_format="cif",
        recycling_steps=recycles, sampling_steps=steps,
        diffusion_samples=1, max_parallel_samples=None,
        seed=B.SEED, trace=True,
        msa_dir=str(work / "msa"), struct_dir=str(struct_dir),
        use_msa_server=False, msa_db_path=None, use_envdb=False, msa_endpoint=None,
        single_sequence=False, msa_server_url="https://api.colabfold.com",
        msa_pairing_strategy="greedy", msa_server_username=None,
        msa_server_password=None, api_key_value=None, max_msa_seqs=8192,
        write_pae=False, write_pde=False, write_embeddings=False, method=None,
    )
    _ensure_local_artifacts(cfg)
    state = _WorkerState("tenstorrent")
    state.load_model(cfg)
    state.bind_run("smoke", cfg)
    state.pfn = _noop
    return state, cfg, struct_dir


def run_pair(state, cfg, struct_dir, label, yaml_p, msa_dir, extra_levers, out_dir):
    holders = [o for o in [state.model, *vars(state.model).values()]
               if isinstance(getattr(o, "_levers", None), frozenset)]
    base_l = {id(o): o._levers for o in holders}
    add = T.parse_levers(extra_levers)

    from tt_bio import atom_dit_fuse as ADF, sparse_bmm as SBMM
    adf_calls = [0]
    orig_adf = ADF.adaln_qkvg
    def wrap_adf(*a, **kw):
        adf_calls[0] += 1
        return orig_adf(*a, **kw)

    sbmm_calls = [0]
    orig_sbmm = SBMM.sparse_bmm
    def wrap_sbmm(*a, **kw):
        res = orig_sbmm(*a, **kw)
        if res is not None:
            sbmm_calls[0] += 1
        return res

    ADF.adaln_qkvg = wrap_adf
    SBMM.sparse_bmm = wrap_sbmm

    try:
        def fold_arm(on):
            OF.STATS[:] = [0, 0]
            adf_calls[0] = 0
            sbmm_calls[0] = 0
            for o in holders:
                o._levers = (base_l[id(o)] | add) if on else base_l[id(o)]
            for p in struct_dir.glob("*"):
                shutil.rmtree(p) if p.is_dir() else p.unlink()
            jcfg = dict(cfg, msa_dir=str(msa_dir), struct_dir=str(struct_dir))
            state.bind_run(label, jcfg)
            t0 = time.perf_counter()
            m, _, _ = state.predict_one(yaml_p, jcfg)
            dt = time.perf_counter() - t0
            cif = sorted(struct_dir.glob("*.cif"))[0]
            tag = "on" if on else "off"
            dst = out_dir / f"{label}_{tag}.cif"
            shutil.copyfile(cif, dst)
            sha = hashlib.sha256(cif.read_bytes()).hexdigest()[:16]
            plddt = float(m.get("complex_plddt", m.get("plddt")))
            ca = ca_coords(dst)
            return {
                "s": round(dt, 3), "sha": sha, "plddt": round(plddt, 5),
                "opm": list(OF.STATS), "adf": adf_calls[0], "sbmm": sbmm_calls[0],
                "finite": bool(np.isfinite(ca).all()), "n_ca": int(len(ca)),
            }, ca

        r_off, ca_off = fold_arm(False)
        r_on, ca_on = fold_arm(True)
    finally:
        for o in holders:
            o._levers = base_l[id(o)]
        ADF.adaln_qkvg = orig_adf
        SBMM.sparse_bmm = orig_sbmm

    rmsd = (kabsch_rmsd(ca_on, ca_off)
            if (r_off["finite"] and r_on["finite"] and len(ca_on) == len(ca_off) and len(ca_on) > 0)
            else float("nan"))
    rec = {"label": label, "extra": extra_levers, "fast": bool(cfg["fast"]),
           "off": r_off, "on": r_on, "ca_rmsd": round(rmsd, 4)}
    print(f"[{label:14s}] off={r_off['s']:.2f}s(plddt={r_off['plddt']:.4f},fin={r_off['finite']}) "
          f"on={r_on['s']:.2f}s(plddt={r_on['plddt']:.4f},fin={r_on['finite']}) "
          f"CA={rmsd:.4f}A opm={r_on['opm']} adf={r_on['adf']} sbmm={r_on['sbmm']}", flush=True)
    return rec


def main():
    snap = list(sys.path)
    sys.path.insert(0, str(WT / "perf" / "other512"))
    from fold_ab_multi import patch_boltz2_cfg
    sys.path[:] = snap
    B.SAMPLING_STEPS = _resolve_sampling_steps(None, "boltz2")
    B.RECYCLING_STEPS = _resolve_recycling_steps(None, "boltz2")
    patch_boltz2_cfg(diffusion_trace=True)

    out_dir = WT / "perf" / "bzx_atom_fuse" / "out" / "smoke"
    out_dir.mkdir(parents=True, exist_ok=True)
    fx = WT / "perf" / "size512" / "fixtures"
    spd = Path("/home/ttuser/spd-data")
    results = []
    stack = "opm_fused,atom_dit_fuse,dit_sparse_a2t"

    # Normal mode: 1 model load for all 3 odd-k_span complexes + 4 sizes
    state, cfg, struct_dir = build_state(fast=False)
    for stem in ("9LV4_512", "9TY2_512", "9W3L_512"):
        yp = spd / "inputs" / f"{stem}.yaml"
        if not yp.exists():
            print(f"[{stem}] missing {yp}", flush=True)
            continue
        for lbl, lev in [(f"sp_{stem}", "dit_sparse_a2t"), (f"all_{stem}", stack)]:
            try:
                results.append(run_pair(state, cfg, struct_dir, lbl, yp, spd / "msa", lev, out_dir))
            except Exception as exc:
                import traceback; traceback.print_exc()
                results.append({"label": lbl, "error": str(exc)})

    for lbl, sz in [("sz256", 256), ("sz507", 507), ("sz768", 768), ("sz1024", 1024)]:
        yp = fx / f"cdk2x2_{sz}.yaml"
        ap = fx / f"cdk2x2_{sz}.a3m"
        if not yp.exists() or not ap.exists():
            print(f"[{lbl}] missing fixture", flush=True)
            continue
        mdir = WT / f".msa_smoke_{lbl}"
        mdir.mkdir(parents=True, exist_ok=True)
        B.seed_msa_cache(yp, ap, mdir)
        try:
            results.append(run_pair(state, cfg, struct_dir, lbl, yp, mdir, stack, out_dir))
        except Exception as exc:
            import traceback; traceback.print_exc()
            results.append({"label": lbl, "error": str(exc)})

    # Fast mode: 512 --fast
    state_f, cfg_f, sdir_f = build_state(fast=True)
    yp = fx / "cdk2x2_512.yaml"
    ap = fx / "cdk2x2_512.a3m"
    mdir = WT / ".msa_smoke_512fast"
    mdir.mkdir(parents=True, exist_ok=True)
    B.seed_msa_cache(yp, ap, mdir)
    try:
        results.append(run_pair(state_f, cfg_f, sdir_f, "sz512_fast", yp, mdir, stack, out_dir))
    except Exception as exc:
        import traceback; traceback.print_exc()
        results.append({"label": "sz512_fast", "error": str(exc)})

    (out_dir / "summary.json").write_text(json.dumps(results, indent=2))
    print("ALL SMOKES COMPLETE", flush=True)


if __name__ == "__main__":
    main()
