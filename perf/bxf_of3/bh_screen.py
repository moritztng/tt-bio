#!/usr/bin/env python3
"""OpenFold3 Blackhole lever screen + S=1/4/8 diffusion batching probe (bxf-of3 pass 5).

Runs each arm in its own fresh subprocess on the leased card (one device context per process),
sampling AICLK during every fold via clocksample and recording warm median wall, main/proc CPU,
CIF sha256, and pLDDT.

Usage (from worktree root, wrapped in benchlock.sh):
    TT_VISIBLE_DEVICES=0 TT_BIO_LEASE_CARDS=0 TT_BIO_LEASE_HOLDER=worker:bxf-of3 \
      python3 perf/bxf_of3/bh_screen.py --out artifacts/bxf-of3/bh_screen --repeat 3
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import statistics
import subprocess
import sys
import time
from pathlib import Path

TREE = Path(__file__).resolve().parents[2]
PYTHON = sys.executable

# Individual screening arms on top of --fast (all levers verified in tenstorrent.LEVERS).
FAST_GROUP_ARMS: list[tuple[str, str, dict[str, str]]] = [
    ("f_ref_memo",     "+ref_memo", {}),
    ("f_dit_shoist",   "+dit_shoist", {}),
    ("f_dit_stack",    "+dit_shoist,+dit_hifi2,+dit_sdpa_rd,+dit_kv_res,+dit_kl1", {}),
    ("f_triatt_tail",  "+triatt_sdpa_tail,+triatt_sdpa_f32s,+triatt_k1,+triatt_tail_t_pipe", {}),
    ("f_triatt_lofi",  "+triatt_sdpa_tail,+triatt_sdpa_f32s,+triatt_k1,+triatt_tail_t_pipe,+triatt_lofi_sn", {}),
    ("f_trans_pb",     "+pair_trans_pb,+ws_lut2,+ws_resid,+transition_b8,+pair_ln", {}),
    ("f_trimul_t12",   "+trimul_t1_psig,+trimul_t2_psig,+trimul_t1_hrr,+trimul_t2fold,+trimul_bres_bh,+trimul_gin_hifi2_sn,+opm_b8", {}),
    ("f_trimul_x8",    "-trimul_t2cm,+pair_x8t,+trimul_x8,+trimul_t1_psig,+trimul_t2_psig,+trimul_t1_hrr,+trimul_bres_bh,+trimul_gin_hifi2_sn,+opm_b8", {}),
    ("f_superset_dev", "", {"TT_BIO_OF3_SUPERSET_HOST": "0"}),
]


def _run_one(args: argparse.Namespace) -> None:
    sys.path.insert(0, str(TREE))
    sys.path.insert(0, str(TREE / "scripts" / "gpu_vs_tt"))
    sys.path.insert(0, str(TREE / "perf"))

    import clocksample
    import tt_baseline as B
    import tt_bio.tenstorrent as T
    from tt_bio.main import (_detect_p300_devices, _find_ttnn_mesh_graph_descriptor,
                             _resolve_sampling_steps)
    assert Path(T.__file__).resolve().is_relative_to(TREE), f"wrong tt_bio: {T.__file__}"
    if _detect_p300_devices() and not os.environ.get("TT_MESH_GRAPH_DESC_PATH"):
        mgd = _find_ttnn_mesh_graph_descriptor("p150_mesh_graph_descriptor.textproto")
        if mgd:
            os.environ["TT_MESH_GRAPH_DESC_PATH"] = mgd

    B.SAMPLING_STEPS = _resolve_sampling_steps(None, "openfold3")

    fixdir = TREE / "perf" / "size512" / "fixtures"
    tgt = fixdir / f"{args.target}_{args.size}.yaml"
    a3m = fixdir / f"{args.target}_{args.size}.a3m"
    msa_dir = TREE / f".msa_xmodel_openfold3_{args.size}"

    one_fold, meta = B.build_fold(
        "openfold3", msa_dir, tgt, a3m,
        samples=args.samples, fast=args.fast,
    )[:2]

    # Cold fold (warms kernel/program cache, never timed)
    t_cold0 = time.perf_counter()
    one_fold()
    cold_s = time.perf_counter() - t_cold0

    folds = []
    cif_sha = ""
    plddt = None
    for i in range(args.repeat):
        ru0 = resource.getrusage(resource.RUSAGE_SELF)
        th0 = time.thread_time()
        with clocksample.during(period=0.5) as clk:
            t0 = time.perf_counter()
            fold_s, m = one_fold()
            wall_s = time.perf_counter() - t0
        th1 = time.thread_time()
        ru1 = resource.getrusage(resource.RUSAGE_SELF)
        proc_cpu_s = (ru1.ru_utime - ru0.ru_utime) + (ru1.ru_stime - ru0.ru_stime)
        main_cpu_s = th1 - th0

        if i == 0 and isinstance(m, dict):
            plddt = m.get("plddt", m.get("complex_plddt"))
            sha = m.get("cif_sha256")
            if isinstance(sha, dict):          # {"cdk2x2_512.cif": "924bef520d402973"} (tt_baseline)
                sha = next(iter(sha.values()), "")
            cif_sha = str(sha or "")[:16]
            if not cif_sha:
                cif_path = m.get("cif") or m.get("cif_path") or m.get("path")
                if cif_path and Path(cif_path).exists():
                    cif_sha = hashlib.sha256(Path(cif_path).read_bytes()).hexdigest()[:16]
            if not cif_sha and meta.get("struct_dir"):   # tt_baseline folds write here and return no digest
                cifs = sorted(Path(meta["struct_dir"]).glob("*.cif"))
                if cifs:
                    cif_sha = hashlib.sha256(cifs[0].read_bytes()).hexdigest()[:16]

        cs = clk.summary().get(0) or {}
        try:
            from tt_bio import triatt_sdpa_tail as _tst
            sdpa_tail_stats = list(_tst.STATS)
        except Exception:
            sdpa_tail_stats = None
        folds.append({
            "wall_s": round(wall_s, 4),
            "fold_s": round(float(fold_s), 4),
            "main_cpu_s": round(main_cpu_s, 4),
            "proc_cpu_s": round(proc_cpu_s, 4),
            "aiclk_median": cs.get("median"),
            "aiclk_min": cs.get("min"),
            "aiclk_n": cs.get("n", 0),
            "sdpa_tail_served_declined": sdpa_tail_stats,
        })

    walls = [f["wall_s"] for f in folds]
    clks = [f["aiclk_median"] for f in folds if f["aiclk_median"] is not None]
    out = {
        "name": args.name,
        "status": "ok",
        "fast": args.fast,
        "samples": args.samples,
        "levers_spec": os.environ.get("TT_BIO_LEVERS", ""),
        "superset_host": os.environ.get("TT_BIO_OF3_SUPERSET_HOST", "1"),
        "cold_s": round(cold_s, 3),
        "wall_median_s": round(statistics.median(walls), 4),
        "wall_min_s": round(min(walls), 4),
        "wall_max_s": round(max(walls), 4),
        "main_cpu_median_s": round(statistics.median(f["main_cpu_s"] for f in folds), 4),
        "proc_cpu_median_s": round(statistics.median(f["proc_cpu_s"] for f in folds), 4),
        "aiclk_median": round(statistics.median(clks), 1) if clks else None,
        "aiclk_min": min((f["aiclk_min"] for f in folds if f["aiclk_min"] is not None), default=None),
        "cif_sha": cif_sha,
        "sdpa_tail_served_declined": folds[-1].get("sdpa_tail_served_declined"),
        "plddt": plddt,
        "folds": folds,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(out, indent=2) + "\n")
    tmp.replace(args.out)


def _launch_arm(
    name: str,
    out_dir: Path,
    *,
    fast: bool,
    levers: str = "",
    extra_env: dict[str, str] | None = None,
    repeat: int = 3,
    samples: int = 1,
    timeout_s: int = 360,
) -> dict:
    arm_json = out_dir / f"{name}.json"
    arm_log = out_dir / f"{name}.log"
    env = os.environ.copy()
    if levers:
        env["TT_BIO_LEVERS"] = levers
    else:
        env.pop("TT_BIO_LEVERS", None)
    env.pop("TT_BIO_OF3_SUPERSET_HOST", None)
    if extra_env:
        env.update(extra_env)

    cmd = [
        PYTHON, str(Path(__file__).resolve()),
        "--one", "--name", name, "--out", str(arm_json),
        "--repeat", str(repeat), "--samples", str(samples),
    ]
    if fast:
        cmd.append("--fast")

    t0 = time.perf_counter()
    with arm_log.open("w") as lf:
        try:
            proc = subprocess.run(cmd, env=env, cwd=str(TREE), stdout=lf, stderr=subprocess.STDOUT, timeout=timeout_s)
            rc = proc.returncode
        except subprocess.TimeoutExpired:
            rc = -9
            lf.write(f"\n[bh_screen] TIMEOUT after {timeout_s}s\n")
    dt = time.perf_counter() - t0

    if rc == 0 and arm_json.exists():
        data = json.loads(arm_json.read_text())
    else:
        tail = ""
        try:
            tail = "\n".join(arm_log.read_text().splitlines()[-12:])
        except Exception:
            pass
        data = {
            "name": name, "status": "timeout" if rc == -9 else f"error({rc})",
            "fast": fast, "samples": samples, "levers_spec": levers,
            "elapsed_s": round(dt, 1), "tail": tail,
        }
        arm_json.write_text(json.dumps(data, indent=2) + "\n")

    # Log crisp summary line
    if data.get("status") == "ok":
        line = (f"{name:<18s} fast={int(fast)} S={samples}  wall={data['wall_median_s']:.3f}s "
                f"[{data['wall_min_s']:.3f}..{data['wall_max_s']:.3f}]  "
                f"clk={data['aiclk_median']}MHz(min={data['aiclk_min']})  "
                f"cpu={data['main_cpu_median_s']:.2f}/{data['proc_cpu_median_s']:.2f}s  "
                f"sha={data['cif_sha']}  cold={data['cold_s']:.1f}s")
    else:
        line = f"{name:<18s} fast={int(fast)} S={samples}  FAILED: {data.get('status')} ({dt:.1f}s)"
    print(line, flush=True)
    with (out_dir / "summary.txt").open("a") as sf:
        sf.write(line + "\n")
    return data


def _merge_specs(specs: list[str]) -> str:
    tokens: list[str] = []
    seen: set[str] = set()
    for sp in specs:
        for tok in sp.split(","):
            tok = tok.strip()
            if tok and tok not in seen:
                tokens.append(tok)
                seen.add(tok)
    return ",".join(tokens)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--one", action="store_true")
    ap.add_argument("--name", default="arm")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--target", default="cdk2x2")
    args = ap.parse_args()

    if args.one:
        _run_one(args)
        return

    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"=== bxf-of3 BH screen starting at {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} ===", flush=True)

    # 1. Baselines (with our bit-exact host opts active)
    base_n = _launch_arm("base_normal", out_dir, fast=False, repeat=args.repeat)
    base_f = _launch_arm("base_fast", out_dir, fast=True, repeat=args.repeat)
    ref_fast_s = base_f.get("wall_median_s", 99.0) if base_f.get("status") == "ok" else 99.0

    # 1b. Trunk trace replay: the pass-4 profile's own lever (62.5 % of MainThread is ttnn's
    #     dispatch wrapper). Captures on the cold fold, so every timed fold replays all 4 cycles.
    #     Its digest must equal the baseline's -- a replay that is not bit-exact is a bug.
    #     The region reserved for "openfold3" is 64 MiB, sized for the 1,600-op diffusion step; a
    #     48-block stack is RFD4-trunk sized (its entry is 192 MiB), so the arm raises the region
    #     or the capture is simply refused and the arm measures the eager path.
    trace_env = {"TT_BIO_TRACE_REGION_MB": "192"}
    _launch_arm("n_trunk_trace", out_dir, fast=False, levers="+of3_trunk_trace",
                extra_env=trace_env, repeat=args.repeat, timeout_s=600)
    _launch_arm("f_trunk_trace", out_dir, fast=True, levers="+of3_trunk_trace",
                extra_env=trace_env, repeat=args.repeat, timeout_s=600)

    # 2. Grouped lever screens on top of --fast
    results: dict[str, dict] = {}
    for name, spec, extra_env in FAST_GROUP_ARMS:
        results[name] = _launch_arm(name, out_dir, fast=True, levers=spec, extra_env=extra_env, repeat=args.repeat)

    # 3. Assemble dynamic winning fast combo from surviving movers
    win_specs: list[str] = []
    win_env: dict[str, str] = {}
    # Pick best between f_triatt_lofi and f_triatt_tail
    tri_pick = None
    for cand in ("f_triatt_lofi", "f_triatt_tail"):
        r = results.get(cand, {})
        if r.get("status") == "ok" and r["wall_median_s"] < ref_fast_s - 0.03:
            if tri_pick is None or r["wall_median_s"] < results[tri_pick]["wall_median_s"]:
                tri_pick = cand
    # Pick best between f_trimul_x8 and f_trimul_t12
    tm_pick = None
    for cand in ("f_trimul_x8", "f_trimul_t12"):
        r = results.get(cand, {})
        if r.get("status") == "ok" and r["wall_median_s"] < ref_fast_s - 0.03:
            if tm_pick is None or r["wall_median_s"] < results[tm_pick]["wall_median_s"]:
                tm_pick = cand
    # Pick best between f_dit_stack and f_dit_shoist
    dit_pick = None
    for cand in ("f_dit_stack", "f_dit_shoist"):
        r = results.get(cand, {})
        if r.get("status") == "ok" and r["wall_median_s"] < ref_fast_s - 0.03:
            if dit_pick is None or r["wall_median_s"] < results[dit_pick]["wall_median_s"]:
                dit_pick = cand

    spec_map = {n: sp for n, sp, _ in FAST_GROUP_ARMS}
    for pick in ("f_ref_memo", dit_pick, tri_pick, "f_trans_pb", tm_pick):
        if pick is None:
            continue
        r = results.get(pick, {})
        if r.get("status") == "ok" and r["wall_median_s"] < ref_fast_s - 0.03:
            win_specs.append(spec_map[pick])

    if results.get("f_superset_dev", {}).get("status") == "ok" and results["f_superset_dev"]["wall_median_s"] < ref_fast_s - 0.03:
        win_env["TT_BIO_OF3_SUPERSET_HOST"] = "0"

    combo_fast_spec = _merge_specs(win_specs)
    print(f"--- Winning fast combo spec: {combo_fast_spec} env={win_env} ---", flush=True)
    if combo_fast_spec or win_env:
        _launch_arm("f_combo_all", out_dir, fast=True, levers=combo_fast_spec, extra_env=win_env, repeat=4)

    # 4. Normal candidate stack: add winning non-destructive movers + fast-proven trunk/DiT levers
    normal_add = _merge_specs([
        "+dit_kc,+dit_mask16,+ws_psilu,+apb_ln,+trimul_sig6,+trimul_bres,+trimul_bres_hifi2,+triatt_hifi2",
        combo_fast_spec,
    ])
    # Also test a conservative normal stack (no bfp8/LoFi cuts, keeping fp32/bf16 precision)
    norm_cons_parts = ["+dit_kc,+dit_mask16,+ws_psilu,+trimul_bres"]
    if results.get("f_ref_memo", {}).get("status") == "ok":
        norm_cons_parts.append("+ref_memo")
    if results.get("f_dit_shoist", {}).get("status") == "ok":
        norm_cons_parts.append("+dit_shoist")
    if results.get("f_triatt_tail", {}).get("status") == "ok":
        norm_cons_parts.append(spec_map["f_triatt_tail"])
    if results.get("f_trans_pb", {}).get("status") == "ok":
        norm_cons_parts.append("+pair_trans_pb,+ws_lut2,+ws_resid,+pair_ln")
    if tm_pick:
        norm_cons_parts.append("+trimul_t1_psig,+trimul_t2_psig,+trimul_t1_hrr,+trimul_bres_bh")
    norm_cons_spec = _merge_specs(norm_cons_parts)
    print(f"--- Conservative normal spec: {norm_cons_spec} ---", flush=True)
    _launch_arm("n_combo_cons", out_dir, fast=False, levers=norm_cons_spec, extra_env=win_env, repeat=4)
    print(f"--- Aggressive normal spec: {normal_add} ---", flush=True)
    _launch_arm("n_combo_full", out_dir, fast=False, levers=normal_add, extra_env=win_env, repeat=4)

    # 5. L1 diffusion batching probe: S=4 and S=8 on f_combo_all (prices fold_many marginal diffusion cost)
    _launch_arm("f_combo_S4", out_dir, fast=True, levers=combo_fast_spec, extra_env=win_env, repeat=2, samples=4)
    _launch_arm("f_combo_S8", out_dir, fast=True, levers=combo_fast_spec, extra_env=win_env, repeat=2, samples=8)

    print(f"=== bxf-of3 BH screen DONE at {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} ===", flush=True)


if __name__ == "__main__":
    main()
