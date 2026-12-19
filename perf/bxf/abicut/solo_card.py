"""One solo OpenFold3 fold, recorded so the same (tree, seed, env, target, mode) can be
compared across cards. Answers law-1219w's open question: is the structure card-dependent
inside ONE box and ONE env, with nothing armed and width 1?

Usage: TT_VISIBLE_DEVICES=<chip> ... python3 solo_card.py --tree <wt> --data ~/spd-data
         --target 28VJ_512 [--fast] --seed 101 --out x.json
"""
from __future__ import annotations
import argparse, hashlib, json, os, sys, tempfile, time
from pathlib import Path


def read_cif_atoms(d: Path):
    import torch
    if d.is_dir():
        files = sorted(d.rglob("*.cif"))
        if len(files) != 1:
            raise RuntimeError(f"{len(files)} cif files under {d}, expected 1")
        d = files[0]
    cols, xyz, in_loop = [], [], False
    for ln in d.read_text().splitlines():
        t = ln.strip()
        if t.startswith("_atom_site."):
            cols.append(t.split(".", 1)[1].split()[0]); in_loop = True; continue
        if in_loop and (t.startswith("ATOM") or t.startswith("HETATM")):
            f = t.split()
            xyz.append([float(f[cols.index(c)]) for c in ("Cartn_x", "Cartn_y", "Cartn_z")])
        elif in_loop and xyz and not t.startswith(("ATOM", "HETATM")):
            break
    if not xyz:
        raise RuntimeError(f"no atom records in {d}")
    return torch.tensor(xyz, dtype=torch.float64), d.name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--target", required=True)
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    tree = a.tree.resolve(); sys.path.insert(0, str(tree))
    from tt_bio import esmfold2 as _E
    from tt_bio import tenstorrent as T
    from tt_bio.main import _resolve_sampling_steps
    from tt_bio.worker import _WorkerState, _ensure_local_artifacts
    noop = lambda *x, **k: None
    _E.set_progress(noop); T.get_device()
    import ttnn
    tp = Path(ttnn.__file__).parent
    def md5(p):
        try: return hashlib.md5(Path(p).read_bytes()).hexdigest()[:8]
        except Exception: return None
    work = Path(tempfile.mkdtemp(prefix="solo-card-"))
    steps = a.steps or _resolve_sampling_steps(None, "openfold3")
    cfg = dict(model="openfold3", fast=a.fast, output_format="cif", recycling_steps=None,
               sampling_steps=steps, diffusion_samples=1, seed=a.seed, trace=False,
               msa_dir=str(a.data / "msa"), msa_cache_only=True, struct_dir=str(work / "out"),
               use_msa_server=True, msa_db_path=None, use_envdb=False, msa_endpoint=None,
               single_sequence=False, msa_server_url="https://api.colabfold.com",
               msa_pairing_strategy="greedy", msa_server_username=None,
               msa_server_password=None, api_key_value=None, max_msa_seqs=8192,
               write_pae=False, write_pde=False, write_embeddings=False, method=None)
    _ensure_local_artifacts(cfg)
    state = _WorkerState("tenstorrent"); state.load_model(cfg)
    state.bind_run("solo-card", cfg); state.pfn = noop
    d1 = work / "solo"; (d1 / "in").mkdir(parents=True); (d1 / "out").mkdir(parents=True)
    p = d1 / "in" / f"{a.target}.yaml"
    p.write_bytes((a.data / "inputs" / f"{a.target}.yaml").read_bytes())
    t0 = time.perf_counter()
    state.predict_many([p], dict(cfg, struct_dir=str(d1 / "out"), job_id="solo"))
    wall = round(time.perf_counter() - t0, 3)
    x, fn = read_cif_atoms(d1 / "out")
    rec = {"tree": str(tree), "fast": a.fast, "seed": a.seed, "steps": steps,
           "target": a.target, "host": os.uname().nodename,
           "card": os.environ.get("TT_VISIBLE_DEVICES"),
           "python": "%d.%d" % sys.version_info[:2],
           "ttnn_dir": str(tp),
           "md5__ttnn": [md5(tp / f) for f in sorted(os.listdir(tp)) if f.startswith("_ttnn")],
           "md5_libtt_metal": md5(tp / "build/lib/libtt_metal.so"),
           "wall_s_indicative": wall, "file": fn, "n_atom": int(x.shape[0]),
           "coord_sha256": hashlib.sha256(x.numpy().tobytes()).hexdigest(),
           "centroid": [float(v) for v in x.mean(0)],
           "coords": [[round(float(v), 4) for v in row] for row in x],
           "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rec))
    print("OK", a.target, "fast" if a.fast else "normal", "card", rec["card"],
          "sha", rec["coord_sha256"][:12], "n", rec["n_atom"], wall, "s")


if __name__ == "__main__":
    main()
