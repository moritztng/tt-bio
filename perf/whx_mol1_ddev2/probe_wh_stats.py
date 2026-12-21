#!/usr/bin/env python3
"""Quick 1-fold WH diagnostic: print exact hit/decline counters for dit_mcast, opm_fused,
triatt_sdpa_tail, trimul_tail, bmm_res, plus OPM shape info."""
import argparse, json, os, sys, time
from pathlib import Path

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--chip", required=True, type=int)
    ap.add_argument("--model", required=True, choices=("mol1", "opendde-v2"))
    ap.add_argument("--input", default="9TH6_512")
    ap.add_argument("--data", type=Path, default=Path("~/spd-data").expanduser())
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--levers", default=None)
    ap.add_argument("--samples", type=int, default=5)
    ap.add_argument("--seed", type=int, default=101)
    a = ap.parse_args()

    tree = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(tree))
    os.environ["TT_VISIBLE_DEVICES"] = str(a.chip)
    if a.levers:
        os.environ["TT_BIO_LEVERS"] = a.levers

    import ttnn
    from tt_bio import main as M, worker as W, tenstorrent as T
    from tt_bio import dit_mcast, opm_fused, opm_prologue, triatt_sdpa_tail, trimul_tail

    yaml_path = a.data / "inputs" / f"{a.input}.yaml"
    msa_dir = a.data / "msa"
    captured = {}
    class _Stop(Exception): pass
    def _grab(*args, **kw):
        captured["payload"] = args[1] if isinstance(args[0], str) else args[0]
        raise _Stop()
    M._dispatch_run = _grab
    M._dispatch_to_controller = _grab
    argv = ["predict", str(yaml_path), "--model", a.model, "--diffusion_samples", str(a.samples),
            "--accelerator", "tenstorrent", "--output_format", "cif",
            "--msa_dir", str(msa_dir), "--msa_cache_only", "--out_dir", str(a.out / "cli")]
    if a.fast: argv.append("--fast")
    try: M.cli.main(argv, standalone_mode=False)
    except _Stop: pass
    job_cfg = dict(captured["payload"]["config"])
    W._ensure_local_artifacts(job_cfg)
    job_cfg["seed"] = a.seed
    job_cfg["write_coords"] = False
    job_cfg["fast"] = a.fast
    state = W._WorkerState("tenstorrent")
    W.protenix_open(job_cfg)
    state.load_model(job_cfg)
    state.bind_run("stats", job_cfg)
    model = state.model
    dev = model.dev

    # Wrap opm_fused.run to capture shapes + return status
    opm_calls = []
    orig_opm_run = opm_fused.run
    def w_opm(a_t, b_t, w_t, bias_rep, z_in, I, J, c_z, **kw):
        r = orig_opm_run(a_t, b_t, w_t, bias_rep, z_in, I, J, c_z, **kw)
        if len(opm_calls) < 8:
            opm_calls.append({
                "I": I, "J": J, "c_z": c_z,
                "a": tuple(int(x) for x in a_t.shape),
                "b": tuple(int(x) for x in b_t.shape),
                "ok": r is not None,
                "allow_chunked": kw.get("allow_chunked"),
                "why_c": opm_fused.eligible_chunked(a_t, b_t, w_t, bias_rep, z_in, I, J, c_z) if r is None else None,
            })
        return r
    opm_fused.run = w_opm

    # Warmup
    state.predict_one(yaml_path, job_cfg)
    ttnn.synchronize_device(dev)

    # Reset counters for 1 clean warm fold
    for mod, nm in ((dit_mcast, "STATS_GRES"), (dit_mcast, "STATS_FUSED"), (dit_mcast, "STATS_QKVG"),
                    (opm_fused, "STATS"), (opm_fused, "CHUNKED_STATS"),
                    (triatt_sdpa_tail, "STATS"), (opm_prologue, "STATS"),
                    (trimul_tail, "T1_STATS")):
        lst = getattr(mod, nm, None)
        if isinstance(lst, list):
            for i in range(len(lst)): lst[i] = 0
    opm_calls.clear()
    T.DIT_GRES_STATS[:] = [0, 0] if hasattr(T, "DIT_GRES_STATS") else []

    job_cfg["seed"] = a.seed + 1
    t0 = time.perf_counter()
    state.predict_one(yaml_path, job_cfg)
    ttnn.synchronize_device(dev)
    warm_s = time.perf_counter() - t0

    out = {
        "model": a.model, "fast": a.fast, "warm_s": round(warm_s, 3),
        "dit_gres_stats": list(getattr(T, "DIT_GRES_STATS", [])),
        "dit_mcast_gres": list(getattr(dit_mcast, "STATS_GRES", [])),
        "dit_mcast_fused": list(getattr(dit_mcast, "STATS_FUSED", [])),
        "dit_mcast_qkvg": list(getattr(dit_mcast, "STATS_QKVG", [])),
        "opm_fused_stats": list(getattr(opm_fused, "STATS", [])),
        "opm_chunked_stats": list(getattr(opm_fused, "CHUNKED_STATS", [])),
        "opm_prologue_stats": list(getattr(opm_prologue, "STATS", [])),
        "opm_calls_sample": opm_calls,
        "triatt_sdpa_tail_stats": list(getattr(triatt_sdpa_tail, "STATS", [])),
        "trimul_t1_stats": list(getattr(trimul_tail, "T1_STATS", [])),
        "trimul_t1_rejects": {f"{k[0]}|{k[1]}": v for k, v in (getattr(trimul_tail, "REJECTS", {}) or {}).items()},
        "fast_mode_flag": bool(T._FAST_MODE),
    }
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "stats.json").write_text(json.dumps(out, indent=2) + "\n")
    print("STATS_DONE " + json.dumps(out), flush=True)

if __name__ == "__main__":
    main()
