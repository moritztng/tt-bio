#!/usr/bin/env python3
"""Verification and ABBA fold benchmark for bzg-kl-dit B=8 DiT optimizations.

Modes:
  ident  In-process B=8 cfcb_512 bit-exactness (OFF vs ON) + traced diffusion step breakdown.
  b1     In-process B=1 cfcb_512 bit-exactness + step/fold non-regression + multi-size DiT smoke (S=256..1024).
  abba   Interleaved ABBA warm fold A/B at B=8 cfcb_512 (acquires /tmp/bzg-timing.lock ONLY for timed pairs).
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import socket
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
for p in (ROOT, ROOT / "perf", ROOT / "perf" / "other512", ROOT / "scripts" / "gpu_vs_tt"):
    sys.path.insert(0, str(p))

FIXTURE = ROOT / "perf" / "size512" / "fixtures" / "cfcb_512.yaml"
NEW_LEVERS = frozenset({"dit_cond_l1", "dit_act_l1", "dit_qbox", "dit_gres_n3"})


def _sequence(path: Path) -> str:
    for line in path.read_text().splitlines():
        if line.strip().startswith("sequence:"):
            return line.split(":", 1)[1].strip()
    raise ValueError(f"no sequence in {path}")


def _setup(batch: int):
    import torch
    torch.set_grad_enabled(False)
    import ttnn
    from tt_bio import esmfold2 as _E
    import tt_bio.tenstorrent as T
    import tt_bio.boltz2 as B2
    from tt_bio.main import to_batch
    from tt_bio.worker import _WorkerState, _ensure_local_artifacts
    import tt_baseline
    from fold_ab_multi import patch_boltz2_cfg

    tt_baseline.RECYCLING_STEPS, tt_baseline.SAMPLING_STEPS, tt_baseline.DIFFUSION_SAMPLES = 3, 200, 1
    patch_boltz2_cfg(diffusion_trace=True)
    _E.set_progress(lambda *x, **k: None)
    T.get_device(trace="diffusion")

    work = Path(tempfile.mkdtemp(prefix="bzg-kldit-"))
    seq = _sequence(FIXTURE)
    paths = []
    for i in range(batch):
        k = (i * 37) % len(seq)
        p = work / f"v{i}.yaml"
        p.write_text("version: 1\nsequences:\n  - protein:\n      id: A\n"
                     f"      sequence: {seq[k:] + seq[:k]}\n      msa: empty\n")
        paths.append(p)

    cfg = dict(model="boltz2", fast=False, output_format="cif", recycling_steps=3, sampling_steps=200,
               diffusion_samples=1, seed=0, trace=True, msa_dir=str(work / "msa"), struct_dir=str(work / "out"),
               use_msa_server=False, msa_db_path=None, use_envdb=False, msa_endpoint=None, single_sequence=True,
               msa_server_url=None, msa_pairing_strategy="greedy", msa_server_username=None,
               msa_server_password=None, api_key_value=None, max_msa_seqs=8192,
               write_pae=False, write_pde=False, write_embeddings=False, method=None)
    _ensure_local_artifacts(cfg)
    state = _WorkerState("tenstorrent")
    state.load_model(cfg)
    state.bind_run("bzg-kldit", cfg)
    state.pfn = lambda *x, **k: None
    model = state.model
    batches = [to_batch(state.prepare(p, method=None, progress=state.pfn)[0], state.torch_device) for p in paths]
    owners = [m for m in model.modules() if isinstance(getattr(m, "_levers", None), frozenset)] or [model]
    base = {id(m): m._levers for m in owners}
    dm = next((m for m in model.modules() if isinstance(m, T.DiffusionModule)), None)

    def flip(on: bool, levers=NEW_LEVERS):
        for m in owners:
            m._levers = (base[id(m)] | levers) if on else (base[id(m)] - levers)
        if dm is not None:
            dm.reset_static_cache()

    def run(bs=None):
        torch.manual_seed(0)
        with state._maybe_ref_bf16():
            return model.predict_many(batches if bs is None else bs)

    return torch, ttnn, T, B2, model, batches, flip, run


def _coords_digest(preds):
    import numpy as np
    cs = [p["coords"].detach().float().cpu().numpy() for p in preds]
    shas = [hashlib.sha1(x.tobytes()).hexdigest()[:12] for x in cs]
    return cs, shas


def _compare(cs, ref):
    import numpy as np
    max_abs = max(float(np.abs(x - r).max()) for x, r in zip(cs, ref))
    rms = max(float(np.sqrt(((x - r) ** 2).sum(-1).mean())) for x, r in zip(cs, ref))
    eq = all(bool(np.array_equal(x, r)) for x, r in zip(cs, ref))
    return eq, round(max_abs, 6), round(rms, 6)


def _time_steps(T, B2, ttnn, run, bs=None):
    from clocksample import during
    dev = T.get_device()
    _sample, _ft = B2.AtomDiffusion.sample, T.DiffusionModule.forward_traced
    rec = {"sample": [], "step": []}

    def sample(self, *args, **kw):
        ttnn.synchronize_device(dev)
        t0 = time.perf_counter()
        try:
            return _sample(self, *args, **kw)
        finally:
            ttnn.synchronize_device(dev)
            rec["sample"].append(time.perf_counter() - t0)

    def ft(self, *args, **kw):
        t0 = time.perf_counter()
        try:
            return _ft(self, *args, **kw)
        finally:
            rec["step"].append(time.perf_counter() - t0)

    B2.AtomDiffusion.sample, T.DiffusionModule.forward_traced = sample, ft
    try:
        with during(period=0.5) as clk:
            t0 = time.perf_counter()
            preds = run(bs)
            wall = time.perf_counter() - t0
    finally:
        B2.AtomDiffusion.sample, T.DiffusionModule.forward_traced = _sample, _ft
    st = rec["step"][1:]
    return preds, dict(
        wall_s=round(wall, 3),
        sample_s=round(sum(rec["sample"]), 4),
        step_ms_median=round(1e3 * statistics.median(st), 3),
        step_ms_min=round(1e3 * min(st), 3),
        host_between_steps_s=round(sum(rec["sample"]) - sum(rec["step"]), 4),
        aiclk=clk.summary(),
        clock_line=clk.line(),
        loadavg=round(os.getloadavg()[0], 2),
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("ident", "b1", "abba"), required=True)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--pairs", type=int, default=4)
    ap.add_argument("--lock", default="/tmp/bzg-timing.lock")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    B = 1 if args.mode == "b1" else args.batch
    torch, ttnn, T, B2, model, batches, flip, run = _setup(B)

    res = dict(
        mode=args.mode,
        machine=socket.gethostname(),
        visible=os.environ.get("TT_VISIBLE_DEVICES"),
        B=B,
        git=subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                           capture_output=True, text=True).stdout.strip(),
        new_levers=sorted(NEW_LEVERS),
        started=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    )

    if args.mode == "ident":
        # Cold warmup both arms (compile caches)
        flip(False); run()
        flip(True); run()
        # Timed warm step breakdown + bit-exactness check: OFF, ON, ON, OFF
        flip(False)
        p_off1, st_off1 = _time_steps(T, B2, ttnn, run)
        c_off1, s_off1 = _coords_digest(p_off1)
        print("OFF1", json.dumps(st_off1), "sha0=", s_off1[0], flush=True)

        flip(True)
        p_on1, st_on1 = _time_steps(T, B2, ttnn, run)
        c_on1, s_on1 = _coords_digest(p_on1)
        eq1, ma1, rms1 = _compare(c_on1, c_off1)
        print("ON1 ", json.dumps(st_on1), f"eq={eq1} max_abs={ma1} rms={rms1}", flush=True)

        flip(True)
        p_on2, st_on2 = _time_steps(T, B2, ttnn, run)
        c_on2, s_on2 = _coords_digest(p_on2)
        eq2, ma2, rms2 = _compare(c_on2, c_off1)
        print("ON2 ", json.dumps(st_on2), f"eq={eq2} max_abs={ma2} rms={rms2}", flush=True)

        flip(False)
        p_off2, st_off2 = _time_steps(T, B2, ttnn, run)
        c_off2, s_off2 = _coords_digest(p_off2)
        eq3, ma3, rms3 = _compare(c_off2, c_off1)
        print("OFF2", json.dumps(st_off2), f"eq={eq3} max_abs={ma3} rms={rms3}", flush=True)

        d_step = round(statistics.mean([st_on1["step_ms_median"], st_on2["step_ms_median"]])
                       - statistics.mean([st_off1["step_ms_median"], st_off2["step_ms_median"]]), 3)
        d_sample = round((statistics.mean([st_on1["sample_s"], st_on2["sample_s"]])
                          - statistics.mean([st_off1["sample_s"], st_off2["sample_s"]])) / B, 4)
        res["ident"] = dict(
            off1=dict(steps=st_off1, sha=s_off1),
            on1=dict(steps=st_on1, sha=s_on1, eq=eq1, max_abs_A=ma1, rms_A=rms1),
            on2=dict(steps=st_on2, sha=s_on2, eq=eq2, max_abs_A=ma2, rms_A=rms2),
            off2=dict(steps=st_off2, sha=s_off2, eq=eq3, max_abs_A=ma3, rms_A=rms3),
            delta_step_ms=d_step,
            delta_diffusion_s_per_fold=d_sample,
            all_bit_exact=bool(eq1 and eq2 and eq3),
        )
        print("SUMMARY_IDENT", json.dumps({k: res["ident"][k] for k in ("delta_step_ms", "delta_diffusion_s_per_fold", "all_bit_exact")}), flush=True)

    elif args.mode == "b1":
        # 1. B=1 cfcb_512 bit-exact + non-regression
        flip(False); run()
        flip(True); run()
        flip(False)
        p_off, st_off = _time_steps(T, B2, ttnn, run)
        c_off, s_off = _coords_digest(p_off)
        flip(True)
        p_on, st_on = _time_steps(T, B2, ttnn, run)
        c_on, s_on = _coords_digest(p_on)
        eq, ma, rms = _compare(c_on, c_off)
        res["b1_cfcb512"] = dict(off=st_off, on=st_on, sha_off=s_off, sha_on=s_on,
                                 eq=eq, max_abs_A=ma, rms_A=rms,
                                 delta_step_ms=round(st_on["step_ms_median"] - st_off["step_ms_median"], 3))
        print("B1_CFCB512", json.dumps(res["b1_cfcb512"]), flush=True)

        # 2. Multi-size token DiT smoke across S=256, 384, 512, 768, 1024 at B=1 and B=8 (where fits)
        dm = next(m for m in model.modules() if isinstance(m, T.DiffusionModule))
        tdit = dm.module.token_transformer
        dev = T.get_device()
        smoke = []
        for batch_sz, seq_lens in ((1, (256, 384, 512, 768, 1024)), (8, (256, 384, 512, 768, 1024))):
            for S in seq_lens:
                torch.manual_seed(17 + S + batch_sz)
                a_h = torch.randn(batch_sz, S, 768, dtype=torch.bfloat16) * 0.2
                s_h = torch.randn(batch_sz, S, 768, dtype=torch.bfloat16) * 0.2
                # sdpa32_rows pads S to a chunk-divisible width (e.g. 384 -> 384, 256 -> 256)
                pad_S = T.sdpa32_rows(S)
                z_h = torch.randn(batch_sz, 16, pad_S, pad_S, dtype=torch.bfloat16) * 0.2
                try:
                    a_d = ttnn.from_torch(a_h, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
                    s_d = ttnn.from_torch(s_h, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
                    z_d = ttnn.from_torch(z_h, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
                    z_list = [z_d] * len(tdit.layers)
                    # Run with levers OFF then ON using under_lever_scope
                    base_l = B2.BH_LEVERS_NORMAL - NEW_LEVERS
                    on_l = B2.BH_LEVERS_NORMAL
                    with T.lever_scope(base_l):
                        o_off = tdit(a_d, s_d, z_list)
                        ttnn.synchronize_device(dev)
                        t_off = ttnn.to_torch(o_off).float()
                        ttnn.deallocate(o_off)
                    with T.lever_scope(on_l):
                        o_on = tdit(a_d, s_d, z_list)
                        ttnn.synchronize_device(dev)
                        t_on = ttnn.to_torch(o_on).float()
                        ttnn.deallocate(o_on)
                    ttnn.deallocate(a_d); ttnn.deallocate(s_d); ttnn.deallocate(z_d)
                    eq_s = bool(torch.equal(t_off, t_on))
                    ma_s = float((t_off - t_on).abs().max().item())
                    row = dict(B=batch_sz, S=S, pad_S=pad_S, ok=True, eq=eq_s, max_abs=round(ma_s, 6))
                except Exception as e:
                    row = dict(B=batch_sz, S=S, pad_S=pad_S, ok=False, err=str(e)[:200])
                smoke.append(row)
                print("SMOKE", json.dumps(row), flush=True)
        res["smoke"] = smoke

    elif args.mode == "abba":
        from clocksample import during
        # Cold + warm both arms OUTSIDE the timing lock
        flip(False); run(); run()
        flip(True); run(); run()

        pairs = []
        ref_sha = None
        lock_fd = open(args.lock, "w")
        print(f"acquiring {args.lock} ...", flush=True)
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        print(f"acquired {args.lock} loadavg={os.getloadavg()[0]:.2f}", flush=True)
        try:
            for pi in range(args.pairs):
                order = (False, True) if pi % 2 == 0 else (True, False)
                pair_rec = {}
                for on in order:
                    flip(on)
                    # One untimed recapture batch? No: reset_static_cache released trace, so the first step recaptures
                    # (~0.2 s) equally in BOTH arms (same as PIPET1 / ASTRA-TRUNK ABBA)!
                    # Even cleaner: keep one warm recapture batch? Wait: we want steady warm folds, and in both arms
                    # flipping resets the trace once; running 1 warm batch + 1 timed batch per leg removes recapture
                    # completely from the timed batch! Let's do that: 1 untimed recapture + 1 timed warm batch!
                    run()
                    la0 = os.getloadavg()[0]
                    with during(period=0.5) as clk:
                        t0 = time.perf_counter()
                        preds = run()
                        wall = time.perf_counter() - t0
                    _, shas = _coords_digest(preds)
                    if ref_sha is None:
                        ref_sha = shas
                    s_fold = wall / B
                    tag = "on" if on else "off"
                    pair_rec[tag] = dict(
                        s_per_fold=round(s_fold, 4),
                        wall_s=round(wall, 3),
                        sha=shas,
                        exact_match=(shas == ref_sha),
                        aiclk=clk.summary(),
                        clock_line=clk.line(),
                        loadavg=[round(la0, 2), round(os.getloadavg()[0], 2)],
                    )
                    print(f"pair {pi} {tag:3s} s/fold={s_fold:.4f} exact={shas == ref_sha} load={la0:.1f}->{os.getloadavg()[0]:.1f} {clk.line()}", flush=True)
                pair_rec["delta_s_per_fold"] = round(pair_rec["on"]["s_per_fold"] - pair_rec["off"]["s_per_fold"], 4)
                pairs.append(pair_rec)
        finally:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
            lock_fd.close()

        deltas = [p["delta_s_per_fold"] for p in pairs]
        offs = [p["off"]["s_per_fold"] for p in pairs]
        ons = [p["on"]["s_per_fold"] for p in pairs]
        all_exact = all(p["off"]["exact_match"] and p["on"]["exact_match"] for p in pairs)
        res["abba"] = dict(
            pairs=pairs,
            off_median=round(statistics.median(offs), 4),
            on_median=round(statistics.median(ons), 4),
            delta_median=round(statistics.median(deltas), 4),
            deltas=deltas,
            all_exact=all_exact,
        )
        print("SUMMARY_ABBA", json.dumps({k: res["abba"][k] for k in ("off_median", "on_median", "delta_median", "deltas", "all_exact")}), flush=True)

    res["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    out_path.write_text(json.dumps(res, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
