"""Parity and cross-fold width sweep for OpenDDE v2 fold_many / worker.predict_many.

Modes:
  parity  -- compare OpenDDE.fold_many([feats]*B) against serial OpenDDE.fold(feats)
             at the same seed (and distinct seeds): max_abs, Kabsch RMSD, PCC, pLDDT,
             plus seed-to-seed A/A floor.
  sweep   -- measure warm folds/s and s/fold at widths B in --widths through
             worker.predict_many (and overlapped worker.fold_many), with in-fold AICLK
             and per-member coord digests recorded on every leg.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def _pcc(a, b):
    import torch
    a = a.reshape(-1).double()
    b = b.reshape(-1).double()
    a = a - a.mean()
    b = b - b.mean()
    return float((a @ b) / (a.norm() * b.norm() + 1e-30))


def _digest(t):
    return hashlib.sha256(t.detach().float().cpu().numpy().tobytes()).hexdigest()[:16]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["parity", "sweep"], required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--target", default="cdk2x2")
    ap.add_argument("--batch", type=int, default=2, help="batch size for --mode parity")
    ap.add_argument("--widths", default="1,2,4", help="comma list of widths for --mode sweep")
    ap.add_argument("--repeat", type=int, default=2, help="timed rounds per width")
    ap.add_argument("--overlap-batches", type=int, default=3, help="back-to-back batches for overlap arm")
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--no-trace", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    tree = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(tree))
    sys.path.insert(0, str(tree / "scripts" / "gpu_vs_tt"))
    sys.path.insert(0, str(tree / "perf"))

    from tt_bio.main import ensure_p300_mesh_descriptor
    ensure_p300_mesh_descriptor()

    import torch
    import ttnn
    import tt_baseline as B_mod
    import clocksample
    from tt_bio.openfold3_fold import kabsch_rmsd

    fixdir = tree / "perf" / "size512" / "fixtures"
    tgt, a3m = fixdir / f"{a.target}_{a.size}.yaml", fixdir / f"{a.target}_{a.size}.a3m"
    _c = os.environ.get("TT_VISIBLE_DEVICES", "0").replace(",", "_")
    msa_dir = tree / f".msa_batch_ddev2_{a.size}_c{_c}"
    trace_arg = False if a.no_trace else None
    one_fold, meta, state = B_mod.build_fold(
        "opendde-v2", msa_dir, tgt, a3m, samples=1, fast=a.fast,
        instrument=False, trace=trace_arg)[:3]
    job_cfg = dict(meta["job_cfg"])
    job_cfg["seed"] = a.seed
    dev = state.model.dev

    def clk_run(fn):
        with clocksample.during(period=0.5) as clk:
            t0 = time.perf_counter()
            mt0 = time.thread_time()
            pt0 = time.process_time()
            res = fn()
            ttnn.synchronize_device(dev)
            dt = time.perf_counter() - t0
            mt = time.thread_time() - mt0
            pt = time.process_time() - pt0
        sm = clk.summary()
        node = dict(next(iter(sm.values()))) if sm else {}
        node["main_cpu_s"] = round(mt, 3)
        node["proc_cpu_s"] = round(pt, 3)
        node["host_frac_main"] = round(mt / dt, 4) if dt > 0 else 0.0
        return dt, res, node

    # Firing counters: a gate returning true means ALLOWED, not FIRED. Count the diffusion
    # rollout path each fold actually takes (device-resident rollout vs per-step host round trips).
    import tt_bio.protenix as _px
    _reach = {"rollout_device": 0, "denoise_traced": 0}
    for _name in ("rollout_device", "denoise_traced"):
        _orig = getattr(_px.DiffusionModule, _name)

        def _wrap(self, *aa, _o=_orig, _n=_name, **kw):
            _reach[_n] += 1
            return _o(self, *aa, **kw)

        setattr(_px.DiffusionModule, _name, _wrap)

    def _reach_delta(base):
        return {k: _reach[k] - base.get(k, 0) for k in _reach}

    cold_s, cold_res, cold_clk = clk_run(one_fold)
    print(f"[cold] wall={cold_s:.3f}s plddt={cold_res[1].get('plddt')} aiclk={cold_clk}", flush=True)

    out = {
        "model": "opendde-v2", "mode": a.mode, "size": a.size, "target": a.target,
        "fast": a.fast, "trace": job_cfg.get("trace"),
        "host": socket.gethostname(), "card": os.environ.get("TT_VISIBLE_DEVICES", "?"),
        "cold_s": round(cold_s, 3), "cold_aiclk": cold_clk,
        "sampling_steps": job_cfg["sampling_steps"],
        "recycling_steps": job_cfg["recycling_steps"],
    }

    if a.mode == "parity":
        B = a.batch
        feats, chains, cspecs, bonds = state._opendde_inputs(tgt, job_cfg)
        import tt_bio.worker as W
        tr = bool(W._protenix_trace(job_cfg) and W._protenix_region_reserved())
        out["resolved_trace"] = tr
        n_step = job_cfg["sampling_steps"]
        n_cycles = job_cfg["recycling_steps"]
        with torch.no_grad():
            s_dt, (single, single_conf), s_clk = clk_run(lambda: state.model.fold(
                feats, n_step=n_step, n_cycles=n_cycles, seed=a.seed, n_sample=1,
                return_confidence=True, trace=tr))
            m_dt, (many, many_conf), m_clk = clk_run(lambda: state.model.fold_many(
                [feats] * B, n_step=n_step, n_cycles=n_cycles, seed=a.seed,
                return_confidence=True, trace=tr))
            o_dt, other, o_clk = clk_run(lambda: state.model.fold(
                feats, n_step=n_step, n_cycles=n_cycles, seed=a.seed + 1, n_sample=1,
                return_confidence=False, trace=tr))
        ref = single[0].float()
        rows = []
        for b in range(B):
            got = many[b][0].float()
            d = got - ref
            rows.append({
                "member": b,
                "max_abs": round(float(d.abs().max()), 6),
                "rmsd_unaligned": round(float(d.pow(2).sum(-1).mean().sqrt()), 6),
                "rmsd_kabsch": round(float(kabsch_rmsd(got, ref)), 6),
                "pcc": round(_pcc(got, ref), 8),
                "bit_exact": bool(torch.equal(got, ref)),
                "digest": _digest(got),
                "ref_digest": _digest(ref),
                "plddt": round(float(many_conf[b]["plddt"]), 6),
                "ref_plddt": round(float(single_conf["plddt"]), 6),
            })
        out["batch"] = B
        out["single_s"] = round(s_dt, 3)
        out["single_aiclk"] = s_clk
        out["many_s"] = round(m_dt, 3)
        out["many_s_per_fold"] = round(m_dt / B, 3)
        out["many_aiclk"] = m_clk
        out["seed_floor_kabsch"] = round(float(kabsch_rmsd(other[0].float(), ref)), 6)
        out["parity"] = rows
        out["reach_total"] = dict(_reach)
        print(json.dumps(out, indent=2), flush=True)
    else:
        widths = [int(x) for x in a.widths.split(",") if x.strip()]
        legs = []
        for B in widths:
            paths = [tgt] * B
            leg = {"width": B}
            try:
                # Warm shapes for width B
                w_dt, _, w_clk = clk_run(lambda: state.predict_many(paths, job_cfg))
                leg["warm_s"] = round(w_dt, 3)
                leg["warm_aiclk"] = w_clk
                walls, clks, plddts = [], [], []
                _rbase = dict(_reach)
                for r in range(a.repeat):
                    dt, res, clk = clk_run(lambda: state.predict_many(paths, job_cfg))
                    walls.append(round(dt, 3))
                    clks.append(clk)
                    plddts.append([round(float(m["plddt"]), 6) for m, _, _ in res])
                med = statistics.median(walls)
                cv = (statistics.stdev(walls) / statistics.mean(walls) * 100.0) if len(walls) >= 2 else 0.0
                leg["predict_many_walls_s"] = walls
                leg["predict_many_med_s"] = round(med, 3)
                leg["predict_many_cv_pct"] = round(cv, 3)
                leg["predict_many_s_per_fold"] = round(med / B, 3)
                leg["predict_many_folds_per_h"] = round(3600.0 * B / med, 2)
                leg["predict_many_aiclk"] = clks
                leg["plddts"] = plddts
                leg["reach_per_fold"] = {k: round(v / (a.repeat * B), 3)
                                         for k, v in _reach_delta(_rbase).items()}

                # Overlapped host prep + output write stream over overlap_batches batches
                if a.overlap_batches >= 2:
                    def run_overlap():
                        with ThreadPoolExecutor(max_workers=1) as pool:
                            cur_prep = state.prepare_many(paths, job_cfg)
                            pending_fin = None
                            for k in range(a.overlap_batches):
                                need_next = (k + 1) < a.overlap_batches
                                def _host_step(pf=pending_fin, prep_next=need_next):
                                    if pf is not None:
                                        pf()
                                    return state.prepare_many(paths, job_cfg) if prep_next else None
                                host_fut = pool.submit(_host_step)
                                fin = state.fold_many(paths, job_cfg, prepared=cur_prep)
                                cur_prep = host_fut.result()
                                pending_fin = fin
                            if pending_fin is not None:
                                pending_fin()
                    ov_dt, _, ov_clk = clk_run(run_overlap)
                    n_tot = B * a.overlap_batches
                    leg["overlap_batches"] = a.overlap_batches
                    leg["overlap_wall_s"] = round(ov_dt, 3)
                    leg["overlap_s_per_fold"] = round(ov_dt / n_tot, 3)
                    leg["overlap_folds_per_h"] = round(3600.0 * n_tot / ov_dt, 2)
                    leg["overlap_aiclk"] = ov_clk
                leg["load"] = open("/proc/loadavg").read().split()[:3]
                leg["ok"] = True
            except Exception as e:
                leg["ok"] = False
                leg["error"] = f"{type(e).__name__}: {e}"
            print(f"[width={B}] {json.dumps(leg)}", flush=True)
            legs.append(leg)
        out["legs"] = legs

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=2) + "\n")
    print(f"WROTE {a.out}", flush=True)
    state.reset()
    from tt_bio.tenstorrent import cleanup
    cleanup()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
