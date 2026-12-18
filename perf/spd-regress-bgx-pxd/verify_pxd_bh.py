#!/usr/bin/env python3
"""Full Blackhole verification suite for PXDesign BH_DIT_FP32_NORMAL.

Runs three checks on one Blackhole chip, all via ProtenixDesign.load_from_checkpoint
(identical entry point, compute_kernel_config, and resolved_fp32 across arms), with
live 1 Hz AICLK + loadavg sampling and full provenance in every JSON artifact:

  1. grade: 12-seed paired grade on laczc_512_nomsa (base TT_BIO_LEVERS=normal vs
     shipped default with TT_BIO_LEVERS unset), scored with perf/pxdesign/lever_grade.py.
  2. abba:  interleaved ABBA timing on laczc_512_nomsa (A1 base -> B1 cand -> B2 cand
     -> A2 base), 4 warm reps + 1 dropped cold rep per arm (design_cell.py protocol).
  3. shapes: larger + ragged shapes laczc_768 (848 tokens) and laczc_960 (1040 tokens),
     base vs shipped default, verifying finite coords, CIF validity, quality metrics,
     and warm speed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path


def _tree_sha(tree: Path) -> str:
    return subprocess.run(
        ["git", "-C", str(tree), "rev-parse", "--short=9", "HEAD"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()


def _cif_check(path: Path, want_chains: list[int]) -> list[str]:
    import gemmi
    st = gemmi.read_structure(str(path))
    sizes = sorted(len(ch) for ch in st[0])
    bad = sum(
        1 for ch in st[0] for r in ch for at in r
        if not all(abs(v) < 1e6 for v in (at.pos.x, at.pos.y, at.pos.z))
    )
    err = []
    if sizes != sorted(want_chains):
        err.append(f"{path.name}: chains {sizes} != {sorted(want_chains)}")
    if bad:
        err.append(f"{path.name}: {bad} non-finite coordinates")
    return err


def _quality(entry: dict, fit_rmsd: float) -> dict:
    import torch
    ca = entry["binder"][entry["binder_ca"]]
    bond = (ca[1:] - ca[:-1]).norm(dim=-1)
    dm = torch.cdist(ca, ca)
    n = len(ca)
    far = torch.triu(torch.ones(n, n, dtype=torch.bool), 3)
    contacts = (torch.cdist(ca, entry["target"]) < 8.0).any(-1).sum()
    return {
        "fit_rmsd": round(float(fit_rmsd), 4),
        "ca_bond_err": round(float((bond - 3.8).abs().mean()), 5),
        "ca_clash": int((dm[far] < 3.0).sum()),
        "rg": round(float((ca - ca.mean(0)).norm(dim=-1).pow(2).mean().sqrt()), 4),
        "contact_res": int(contacts),
    }


def _run_arm_inproc(args) -> None:
    """Execute one arm inside a fresh subprocess so device/env/levers are completely clean."""
    tree = Path(args.tree).resolve()
    sys.path.insert(0, str(tree))
    import importlib.metadata as im
    import torch
    import yaml
    import tt_bio.tenstorrent as T
    from perf.clocksample import during
    from tt_bio.main import ensure_p300_mesh_descriptor, ensure_pxdesign_weights
    from tt_bio.pxdesign.inputs import design_inputs_from_yaml
    from tt_bio.pxdesign.model import ProtenixDesign
    from tt_bio.pxdesign.write import BINDER_RESTYPE, rigid_transform, write_design_cifs

    torch.set_grad_enabled(False)
    out_dir = Path(args.arm_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    spec_path = tree / f"perf/pxdesign/targets/{args.fixture}.yaml"
    spec = yaml.safe_load(spec_path.read_text())
    cif = tree / "perf/pxdesign/targets" / Path(spec["target"]["file"]).name
    spec["target"]["file"] = str(cif)
    for ch in (spec.get("target", {}).get("chains") or {}).values():
        if isinstance(ch, dict) and "msa" in ch and not Path(str(ch["msa"])).exists():
            ch.pop("msa", None)
    y = out_dir / f"{args.fixture}.yaml"
    y.write_text(yaml.safe_dump(spec))

    dev_idx = int(os.environ.get("TT_VISIBLE_DEVICES", "0").split(",")[0])
    started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    t_wall0 = time.time()

    with during(period=1.0) as clk:
        ensure_p300_mesh_descriptor()
        t_init = time.perf_counter()
        model = ProtenixDesign.load_from_checkpoint(str(ensure_pxdesign_weights(Path.home() / ".boltz")))
        model_init_s = round(time.perf_counter() - t_init, 3)

        if args.mode == "abba":
            seeds = list(range(args.seeds)) + [0]
        else:
            seeds = [0] + list(range(args.seeds))

        designs = []
        keep = {}
        errors = []
        n_token = None
        for i, seed in enumerate(seeds):
            t0 = time.perf_counter()
            feats = design_inputs_from_yaml(y)
            feats = {k: (v.float() if torch.is_tensor(v) and v.dtype == torch.float64 else v)
                     for k, v in feats.items()}
            t1 = time.perf_counter()
            coords = model.design(feats, n_step=400, n_sample=1, seed=seed)
            t2 = time.perf_counter()
            rows = write_design_cifs(coords, feats, out_dir / f"r{i}", stem=args.fixture)
            t3 = time.perf_counter()
            n_token = int(feats["restype"].shape[0])
            finite = bool(torch.isfinite(coords).all())
            coord_sha16 = hashlib.sha256(coords.contiguous().numpy().tobytes()).hexdigest()[:16]
            cif_path = Path(rows[0]["cif"])
            errors += _cif_check(cif_path, [80])
            if not finite:
                errors.append(f"rep {i} (seed {seed}): non-finite coordinates")

            d = {
                "rep": i,
                "seed": seed,
                "cold": i == 0,
                "wall_s": round(t3 - t0, 3),
                "feat_s": round(t1 - t0, 3),
                "design_s": round(t2 - t1, 3),
                "write_s": round(t3 - t2, 3),
                "fit_rmsd": round(float(rows[0]["fit_rmsd"]), 4),
                "finite": finite,
                "coord_sha16": coord_sha16,
                "cif_sha16": hashlib.sha256(cif_path.read_bytes()).hexdigest()[:16],
            }

            if i > 0 and args.mode in ("grade", "shape"):
                cond = feats["condition"]
                conditioned = torch.tensor([n != "xpb" for n in cond["res_name"]]) & cond["is_resolved"].bool()
                disto = feats["distogram_rep_atom_mask"].bool()
                a2t = feats["atom_to_token_idx"].long()
                at_binder = (feats["restype"].argmax(-1) == BINDER_RESTYPE)[a2t]
                ref = cond["coord"][conditioned].double()
                rep = coords[0][disto].double()
                r, ca, cb = rigid_transform(rep[conditioned], ref)
                chars = feats["ref_atom_name_chars"][at_binder]
                is_ca = torch.tensor([
                    "".join(chr(int(c.argmax()) + 32) for c in row).strip() == "CA"
                    for row in chars
                ])
                entry = {"binder": (coords[0][at_binder].double() - ca) @ r + cb,
                         "binder_ca": is_ca, "target": ref}
                keep[seed] = entry
                d["quality"] = _quality(entry, rows[0]["fit_rmsd"])

            designs.append(d)
            print(json.dumps(d), flush=True)

        if args.mode == "abba" and designs[0]["coord_sha16"] != designs[-1]["coord_sha16"]:
            errors.append("seed 0 did not reproduce its cold-rep coordinates")

        T.cleanup()

    t_wall1 = time.time()
    finished = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    clk_sum = clk.summary().get(dev_idx) or clk.summary().get(0) or {}
    loads = sorted(clk.load) if clk.load else []
    load_sum = {"min": loads[0], "median": loads[len(loads) // 2], "max": loads[-1]} if loads else {}

    warm = sorted(d["wall_s"] for d in designs if not d["cold"])
    warm_med = round(statistics.median(warm), 3) if warm else None
    warm_spread = round(100 * (warm[-1] - warm[0]) / statistics.median(warm), 2) if warm else None

    res = {
        "arm": args.arm_name,
        "mode": args.mode,
        "fixture": args.fixture,
        "n_token": n_token,
        "tree": _tree_sha(tree),
        "ttnn": im.version("ttnn"),
        "host": os.uname().nodename,
        "card": os.environ.get("TT_VISIBLE_DEVICES"),
        "arch": str(model.dev.arch()),
        "started": started,
        "finished": finished,
        "total_wall_s": round(t_wall1 - t_wall0, 2),
        "model_init_s": model_init_s,
        "tt_bio_levers_env": os.environ.get("TT_BIO_LEVERS"),
        "levers": sorted(model._levers),
        "bf16": False,
        "trace": False,
        "aiclk": clk_sum,
        "loadavg": load_sum,
        "warm_median_s": warm_med,
        "warm_spread_pct": warm_spread,
        "designs": designs,
        "errors": errors,
        "ok": not errors,
    }
    if keep:
        torch.save(keep, out_dir / "designs.pt")
    (out_dir / "arm.json").write_text(json.dumps(res, indent=1))
    print(
        f"ARM {args.arm_name} ({args.fixture}, nt={n_token}) levers_env={res['tt_bio_levers_env']!r} "
        f"n_levers={len(res['levers'])} warm_median={warm_med}s spread={warm_spread}% "
        f"aiclk={clk_sum} ok={res['ok']}",
        flush=True,
    )
    sys.exit(0 if res["ok"] else 1)


def _spawn_arm(tree: Path, out_root: Path, arm_name: str, mode: str, fixture: str,
               seeds: int, levers_env: str | None) -> dict:
    arm_dir = out_root / arm_name
    if arm_dir.exists():
        shutil.rmtree(arm_dir)
    env = dict(os.environ)
    env["PYTHONPATH"] = str(tree)
    for k in ("TT_BIO_METAL_OVERLAY", "TT_METAL_RUNTIME_ROOT", "TT_METAL_HOME", "TT_METAL_DISABLE_PRECOMPILED_FW"):
        env.pop(k, None)
    if levers_env is None:
        env.pop("TT_BIO_LEVERS", None)
    else:
        env["TT_BIO_LEVERS"] = levers_env

    cmd = [
        sys.executable, str(Path(__file__).resolve()),
        "--run-arm",
        "--tree", str(tree),
        "--arm-dir", str(arm_dir),
        "--arm-name", arm_name,
        "--mode", mode,
        "--fixture", fixture,
        "--seeds", str(seeds),
    ]
    print(f"=== [{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}] START {arm_name} "
          f"(mode={mode}, fixture={fixture}, seeds={seeds}, TT_BIO_LEVERS={levers_env!r}) ===", flush=True)
    rc = subprocess.run(cmd, cwd=str(tree), env=env).returncode
    if rc != 0:
        raise RuntimeError(f"arm {arm_name} exited with rc={rc}")
    return json.loads((arm_dir / "arm.json").read_text())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-arm", action="store_true")
    ap.add_argument("--tree", default=str(Path(__file__).resolve().parents[2]))
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "verify_bh")
    ap.add_argument("--grade-seeds", type=int, default=12)
    ap.add_argument("--abba-repeat", type=int, default=4)
    ap.add_argument("--shape-seeds", type=int, default=2)
    ap.add_argument("--only", default="grade,abba,shapes")
    # internal --run-arm flags
    ap.add_argument("--arm-dir", default="")
    ap.add_argument("--arm-name", default="")
    ap.add_argument("--mode", default="grade")
    ap.add_argument("--fixture", default="laczc_512_nomsa")
    ap.add_argument("--seeds", type=int, default=8)
    args = ap.parse_args()

    if args.run_arm:
        _run_arm_inproc(args)
        return

    tree = Path(args.tree).resolve()
    out_root = args.out.resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    only = {s.strip() for s in args.only.split(",") if s.strip()}

    summary: dict = {
        "tree": _tree_sha(tree),
        "host": os.uname().nodename,
        "card": os.environ.get("TT_VISIBLE_DEVICES"),
        "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    if "grade" in only:
        g_base = _spawn_arm(tree, out_root, "grade_base", "grade", "laczc_512_nomsa",
                            args.grade_seeds, levers_env="normal")
        g_cand = _spawn_arm(tree, out_root, "grade_cand", "grade", "laczc_512_nomsa",
                            args.grade_seeds, levers_env=None)
        grade_out = subprocess.run(
            [sys.executable, str(tree / "perf/pxdesign/lever_grade.py"),
             str(out_root / "grade_base"), str(out_root / "grade_cand")],
            cwd=str(tree), capture_output=True, text=True, check=True,
        ).stdout
        grade = json.loads(grade_out)
        grade["provenance"] = {
            "base": {k: g_base[k] for k in ("tree", "host", "card", "arch", "started", "finished",
                                            "tt_bio_levers_env", "levers", "aiclk", "loadavg", "warm_median_s")},
            "cand": {k: g_cand[k] for k in ("tree", "host", "card", "arch", "started", "finished",
                                            "tt_bio_levers_env", "levers", "aiclk", "loadavg", "warm_median_s")},
        }
        (out_root / "grade_summary.json").write_text(json.dumps(grade, indent=1))
        summary["grade"] = {
            "pass_pooled": grade["pass_pooled"],
            "pass_pose": grade["pass_pose"],
            "pooled": grade["pooled"],
            "warm_median_s": grade["warm_median_s"],
            "base_levers": g_base["levers"],
            "cand_levers": g_cand["levers"],
        }
        print("GRADE:", json.dumps(summary["grade"], indent=1), flush=True)

    if "abba" in only:
        a1 = _spawn_arm(tree, out_root, "abba_A1_base", "abba", "laczc_512_nomsa",
                        args.abba_repeat, levers_env="normal")
        b1 = _spawn_arm(tree, out_root, "abba_B1_cand", "abba", "laczc_512_nomsa",
                        args.abba_repeat, levers_env=None)
        b2 = _spawn_arm(tree, out_root, "abba_B2_cand", "abba", "laczc_512_nomsa",
                        args.abba_repeat, levers_env=None)
        a2 = _spawn_arm(tree, out_root, "abba_A2_base", "abba", "laczc_512_nomsa",
                        args.abba_repeat, levers_env="normal")
        a_med = round(statistics.mean([a1["warm_median_s"], a2["warm_median_s"]]), 3)
        b_med = round(statistics.mean([b1["warm_median_s"], b2["warm_median_s"]]), 3)
        abba = {
            "order": ["A1_base", "B1_cand", "B2_cand", "A2_base"],
            "A1_base": a1["warm_median_s"],
            "B1_cand": b1["warm_median_s"],
            "B2_cand": b2["warm_median_s"],
            "A2_base": a2["warm_median_s"],
            "base_mean_s": a_med,
            "cand_mean_s": b_med,
            "delta_s": round(b_med - a_med, 3),
            "delta_pct": round(100 * (b_med - a_med) / a_med, 2),
            "speedup_x": round(a_med / b_med, 3),
            "base_levers": a1["levers"],
            "cand_levers": b1["levers"],
            "aiclk": {
                "A1": a1["aiclk"], "B1": b1["aiclk"],
                "B2": b2["aiclk"], "A2": a2["aiclk"],
            },
            "loadavg": {
                "A1": a1["loadavg"], "B1": b1["loadavg"],
                "B2": b2["loadavg"], "A2": a2["loadavg"],
            },
        }
        (out_root / "abba_summary.json").write_text(json.dumps(abba, indent=1))
        summary["abba"] = abba
        print("ABBA:", json.dumps(abba, indent=1), flush=True)

    if "shapes" in only:
        shapes = {}
        for fx in ("laczc_768", "laczc_960"):
            sb = _spawn_arm(tree, out_root, f"shape_{fx}_base", "shape", fx,
                            args.shape_seeds, levers_env="normal")
            sc = _spawn_arm(tree, out_root, f"shape_{fx}_cand", "shape", fx,
                            args.shape_seeds, levers_env=None)
            shapes[fx] = {
                "n_token": sc["n_token"],
                "base_warm_s": sb["warm_median_s"],
                "cand_warm_s": sc["warm_median_s"],
                "delta_pct": round(100 * (sc["warm_median_s"] - sb["warm_median_s"]) / sb["warm_median_s"], 2),
                "base_ok": sb["ok"],
                "cand_ok": sc["ok"],
                "base_aiclk": sb["aiclk"],
                "cand_aiclk": sc["aiclk"],
                "base_quality": [d["quality"] for d in sb["designs"] if not d["cold"]],
                "cand_quality": [d["quality"] for d in sc["designs"] if not d["cold"]],
            }
        (out_root / "shapes_summary.json").write_text(json.dumps(shapes, indent=1))
        summary["shapes"] = shapes
        print("SHAPES:", json.dumps(shapes, indent=1), flush=True)

    summary["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    (out_root / "summary.json").write_text(json.dumps(summary, indent=1))
    print("=== ALL VERIFICATION CHECKS COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
