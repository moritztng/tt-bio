#!/usr/bin/env python3
"""Locked 4-pair ABBA and 300 s steady single-chip comparison of wider cross-fold batch B vs B=8.

Protocol: cfcb_512 (512 tokens, 4128 atoms, single sequence, 3 recycles / 4 passes, 200 steps,
1 sample, shipped Blackhole defaults, diffusion trace ON, OMP=2).
AICLK is sampled DURING every fold. Final timings hold flock /tmp/bzg-timing.lock on a quiet host.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import resource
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


def _sequence(path: Path) -> str:
    for line in path.read_text().splitlines():
        if line.strip().startswith("sequence:"):
            return line.split(":", 1)[1].strip()
    raise ValueError(f"no sequence in {path}")


def _make_row_draws_cls(torch, boltz2):
    class RowDraws:
        def __init__(self, seeds, device=None):
            self.gens = [torch.Generator(device=device or "cpu").manual_seed(int(s)) for s in seeds]

        def randn(self, shape, device=None, dtype=None):
            assert shape[0] == len(self.gens), f"row_draws={len(self.gens)} vs shape[0]={shape[0]}"
            return torch.cat(
                [torch.randn((1, *shape[1:]), generator=g, device=device, dtype=dtype) for g in self.gens]
            )

        def augmentation(self, s_trans=1.0, device=None, dtype=torch.float32):
            o = self.randn((len(self.gens), 4), device=device, dtype=dtype)
            o = o / boltz2._copysign(torch.sqrt((o * o).sum(1)), o[:, 0])[:, None]
            return boltz2.quaternion_to_matrix(o), self.randn((len(self.gens), 1, 3), device=device, dtype=dtype) * s_trans

    return RowDraws


def _install_row_draws_hook(torch, boltz2):
    orig_randn = torch.randn
    orig_aug = boltz2.compute_random_augmentation
    orig_sample = boltz2.AtomDiffusion.sample

    def wrapped_sample(self, *args, **kwargs):
        draws = getattr(self, "row_draws", None)
        if draws is None:
            return orig_sample(self, *args, **kwargs)
        n_rows = len(draws.gens)

        def patched_randn(size, *a, **kw):
            if (
                not a
                and "generator" not in kw
                and isinstance(size, (tuple, list))
                and len(size) >= 2
                and int(size[0]) == n_rows
            ):
                return draws.randn(tuple(int(d) for d in size), device=kw.get("device"), dtype=kw.get("dtype"))
            return orig_randn(size, *a, **kw)

        def patched_aug(mult, s_trans=1.0, device=None, dtype=torch.float32):
            if int(mult) == n_rows:
                return draws.augmentation(s_trans=s_trans, device=device, dtype=dtype)
            return orig_aug(mult, s_trans=s_trans, device=device, dtype=dtype)

        torch.randn = patched_randn
        boltz2.compute_random_augmentation = patched_aug
        try:
            return orig_sample(self, *args, **kwargs)
        finally:
            torch.randn = orig_randn
            boltz2.compute_random_augmentation = orig_aug

    boltz2.AtomDiffusion.sample = wrapped_sample


def _coords_info(preds):
    import numpy as np
    cs = [p["coords"].detach().float().cpu().numpy() for p in preds]
    shas = [hashlib.sha1(x.tobytes()).hexdigest()[:12] for x in cs]
    plddts = [round(float(p["complex_plddt"].detach().float().cpu().item()), 6) for p in preds]
    return cs, shas, plddts


def _compare_prefix(cs, ref, k: int):
    import numpy as np
    diffs = []
    for i in range(k):
        d = np.abs(cs[i] - ref[i])
        rms = float(np.sqrt(((cs[i] - ref[i]) ** 2).sum(-1).mean()))
        diffs.append({
            "row": i,
            "equal": bool(np.array_equal(cs[i], ref[i])),
            "max_abs": round(float(d.max()), 6),
            "rms_A": round(rms, 6),
        })
    return {
        "n_rows": k,
        "all_equal": all(x["equal"] for x in diffs),
        "max_abs": max(x["max_abs"] for x in diffs),
        "max_rms_A": max(x["rms_A"] for x in diffs),
        "rows": diffs,
    }


def _acquire_quiet_lock(lock_path: str, max_load: float, quiet_wait: float):
    """Wait until host loadavg[0] < max_load, then take flock(lock_path) and verify loadavg again."""
    t_start = time.monotonic()
    while True:
        la = os.getloadavg()[0]
        if la >= max_load and (time.monotonic() - t_start) < quiet_wait:
            time.sleep(5.0)
            continue
        fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o666)
        fcntl.flock(fd, fcntl.LOCK_EX)
        la2 = os.getloadavg()[0]
        if la2 >= max_load and (time.monotonic() - t_start) < quiet_wait:
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)
            time.sleep(5.0)
            continue
        return fd, round(time.monotonic() - t_start, 2), round(la2, 2)


def _release_lock(fd: int):
    try:
        fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("abba", "steady", "both"), default="both")
    ap.add_argument("--base", type=int, default=8)
    ap.add_argument("--wide", type=int, required=True)
    ap.add_argument("--pairs", type=int, default=4)
    ap.add_argument("--duration-s", type=float, default=300.0)
    ap.add_argument("--warm", type=int, default=2, help="warm blocks per width before locking")
    ap.add_argument("--timing-lock", default="/tmp/bzg-timing.lock")
    ap.add_argument("--max-load", type=float, default=10.0)
    ap.add_argument("--quiet-wait", type=float, default=1200.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    import torch
    torch.set_grad_enabled(False)
    torch.set_num_threads(2)
    import ttnn
    import clocksample
    from tt_bio import esmfold2 as _E
    import tt_bio.tenstorrent as T
    import tt_bio.boltz2 as B2
    from tt_bio.main import to_batch
    from tt_bio.worker import _WorkerState, _ensure_local_artifacts
    import tt_baseline
    from fold_ab_multi import patch_boltz2_cfg

    tt_baseline.RECYCLING_STEPS = 3
    tt_baseline.SAMPLING_STEPS = 200
    tt_baseline.DIFFUSION_SAMPLES = 1
    patch_boltz2_cfg(diffusion_trace=True)
    _E.set_progress(lambda *x, **k: None)
    dev = T.get_device(trace="diffusion")
    arch = T.arch_name()

    _install_row_draws_hook(torch, B2)
    RowDraws = _make_row_draws_cls(torch, B2)

    git_sha = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    if not git_sha and (ROOT / ".git_sha").exists():
        git_sha = (ROOT / ".git_sha").read_text().strip()

    work = Path(tempfile.mkdtemp(prefix=f"bzg-b{a.wide}-"))
    seq = _sequence(FIXTURE)
    nmax = max(a.base, a.wide)
    paths = []
    for i in range(nmax):
        k = (i * 37) % len(seq)
        p = work / f"v{i}.yaml"
        p.write_text(
            "version: 1\nsequences:\n  - protein:\n      id: A\n"
            f"      sequence: {seq[k:] + seq[:k]}\n      msa: empty\n"
        )
        paths.append(p)

    cfg = dict(
        model="boltz2", fast=False, output_format="cif", recycling_steps=3, sampling_steps=200,
        diffusion_samples=1, seed=0, trace=True, msa_dir=str(work / "msa"), struct_dir=str(work / "out"),
        use_msa_server=False, msa_db_path=None, use_envdb=False, msa_endpoint=None, single_sequence=True,
        msa_server_url=None, msa_pairing_strategy="greedy", msa_server_username=None,
        msa_server_password=None, api_key_value=None, max_msa_seqs=8192,
        write_pae=False, write_pde=False, write_embeddings=False, method=None,
    )
    _ensure_local_artifacts(cfg)
    state = _WorkerState("tenstorrent")
    state.load_model(cfg)
    state.bind_run(f"bzg-b{a.wide}", cfg)
    state.pfn = lambda *x, **k: None
    model = state.model
    batches = [to_batch(state.prepare(p, method=None, progress=state.pfn)[0], state.torch_device) for p in paths]

    step_rec: dict = {"sample_s": [], "step_ms": []}
    orig_sample = B2.AtomDiffusion.sample
    orig_ft = T.DiffusionModule.forward_traced

    def timed_sample(self, *args, **kw):
        ttnn.synchronize_device(dev)
        t0 = time.perf_counter()
        out = orig_sample(self, *args, **kw)
        ttnn.synchronize_device(dev)
        step_rec["sample_s"].append(time.perf_counter() - t0)
        return out

    def timed_ft(self, *args, **kw):
        ttnn.synchronize_device(dev)
        t0 = time.perf_counter()
        out = orig_ft(self, *args, **kw)
        ttnn.synchronize_device(dev)
        step_rec["step_ms"].append((time.perf_counter() - t0) * 1000.0)
        return out

    B2.AtomDiffusion.sample = timed_sample
    T.DiffusionModule.forward_traced = timed_ft

    def run_block(B: int, tag: str, row_draws=None) -> tuple[dict, list]:
        step_rec["sample_s"].clear()
        step_rec["step_ms"].clear()
        model.structure_module.row_draws = row_draws
        torch.manual_seed(0)
        sub = batches[:B]
        with clocksample.during(period=0.5) as clk:
            t0 = time.perf_counter()
            with state._maybe_ref_bf16():
                preds = model.predict_many(sub)
            ttnn.synchronize_device(dev)
            wall_s = time.perf_counter() - t0
        model.structure_module.row_draws = None
        cs, shas, plddts = _coords_info(preds)
        s_clk = clk.summary()
        med_clk = min((v["median"] for v in s_clk.values()), default=None)
        min_clk = min((v["min"] for v in s_clk.values()), default=None)
        max_clk = max((v["max"] for v in s_clk.values()), default=None)
        n_clk = sum(v.get("n", 0) for v in s_clk.values())
        samp_s = step_rec["sample_s"][-1] if step_rec["sample_s"] else None
        st_ms = list(step_rec["step_ms"])
        steady_steps = st_ms[2:] if len(st_ms) > 4 else st_ms
        info = {
            "tag": tag,
            "B": B,
            "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "wall_s": round(wall_s, 4),
            "s_per_fold": round(wall_s / B, 4),
            "first_fold_latency_s": round(wall_s, 4),
            "sample_s": round(samp_s, 4) if samp_s is not None else None,
            "sample_s_per_fold": round(samp_s / B, 4) if samp_s is not None else None,
            "non_diff_s_per_fold": round((wall_s - samp_s) / B, 4) if samp_s is not None else None,
            "step_ms_median": round(statistics.median(steady_steps), 3) if steady_steps else None,
            "step_ms_per_fold": round(statistics.median(steady_steps) / B, 3) if steady_steps else None,
            "aiclk_median": med_clk,
            "aiclk_min": min_clk,
            "aiclk_max": max_clk,
            "aiclk_samples": n_clk,
            "clock_artifact": med_clk is None or clocksample.is_clock_artifact(med_clk, arch),
            "loadavg": [round(x, 2) for x in os.getloadavg()],
            "maxrss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
            "shas": shas,
            "plddts": plddts,
        }
        print(
            f"  [{tag} B={B}] s/fold={info['s_per_fold']:.4f}  wall={info['wall_s']:.2f}s  "
            f"diff={info['sample_s_per_fold']}  nondiff={info['non_diff_s_per_fold']}  "
            f"step={info['step_ms_median']}({info['step_ms_per_fold']}/f)  "
            f"clk={med_clk}({min_clk}-{max_clk},n={n_clk})  load={info['loadavg'][0]}",
            flush=True,
        )
        return info, cs

    rec: dict = {
        "host": socket.gethostname(),
        "chip": os.environ.get("TT_VISIBLE_DEVICES"),
        "git": git_sha,
        "arch": arch,
        "mode": a.mode,
        "base_B": a.base,
        "wide_B": a.wide,
        "pairs": a.pairs,
        "duration_s": a.duration_s,
        "max_load": a.max_load,
        "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "warmup": [],
        "rowdraws": None,
        "abba": None,
        "steady": None,
    }

    def dump():
        tmp = out_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec, indent=1) + "\n")
        os.replace(tmp, out_path)

    dump()

    # 1. Warmup both widths outside lock
    print(f"=== Warmup B={a.base} and B={a.wide} ({a.warm} rounds each, outside lock) ===", flush=True)
    for B in (a.base, a.wide):
        for w in range(a.warm):
            info, _ = run_block(B, f"warm{w}")
            rec["warmup"].append(info)
            dump()

    # 2. RowDraws parity check outside lock
    print(f"=== RowDraws parity B={a.wide} vs B={a.base} ===", flush=True)
    base_rd_info, base_rd_cs = run_block(a.base, "rowdraws_base", RowDraws([100 + i for i in range(a.base)], "cpu"))
    wide_rd_info, wide_rd_cs = run_block(a.wide, "rowdraws_wide", RowDraws([100 + i for i in range(a.wide)], "cpu"))
    k = min(a.base, a.wide)
    rd_cmp = _compare_prefix(wide_rd_cs, base_rd_cs, k)
    rd_cmp["plddt_max_abs"] = round(
        max(abs(wide_rd_info["plddts"][i] - base_rd_info["plddts"][i]) for i in range(k)), 6
    )
    rec["rowdraws"] = {"base_shas": base_rd_info["shas"], "wide_shas": wide_rd_info["shas"], "vs_base": rd_cmp}
    print(
        f"  [RowDraws B={a.wide} vs B={a.base}] all_equal={rd_cmp['all_equal']}  "
        f"max_abs={rd_cmp['max_abs']}  max_rms_A={rd_cmp['max_rms_A']}  plddt_max_abs={rd_cmp['plddt_max_abs']}",
        flush=True,
    )
    dump()

    # 3. Locked 4-pair ABBA
    if a.mode in ("abba", "both"):
        print(f"=== Locked {a.pairs}-pair ABBA B={a.base} vs B={a.wide} ===", flush=True)
        # Balanced ABBA schedule: pair 0 (base, wide), pair 1 (wide, base), pair 2 (wide, base), pair 3 (base, wide)
        orders = [(a.base, a.wide), (a.wide, a.base), (a.wide, a.base), (a.base, a.wide)]
        pair_rows = []
        for pidx in range(a.pairs):
            ord_pair = orders[pidx % len(orders)]
            fd, wait_s, take_la = _acquire_quiet_lock(a.timing_lock, a.max_load, a.quiet_wait)
            lock_taken = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            try:
                legs = {}
                for leg_i, B in enumerate(ord_pair):
                    info, _ = run_block(B, f"abba_p{pidx}_{'base' if B == a.base else 'wide'}")
                    legs[B] = info
            finally:
                lock_released = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                _release_lock(fd)
            b_leg, w_leg = legs[a.base], legs[a.wide]
            delta = round(w_leg["s_per_fold"] - b_leg["s_per_fold"], 4)
            pair_rows.append({
                "pair": pidx,
                "order": list(ord_pair),
                "lock_wait_s": wait_s,
                "take_loadavg": take_la,
                "lock_taken": lock_taken,
                "lock_released": lock_released,
                "base": b_leg,
                "wide": w_leg,
                "delta_s_per_fold": delta,
                "diff_delta_s_per_fold": round(w_leg["sample_s_per_fold"] - b_leg["sample_s_per_fold"], 4),
            })
            rec["abba"] = {"pairs": pair_rows}
            dump()

        b_vals = [p["base"]["s_per_fold"] for p in pair_rows]
        w_vals = [p["wide"]["s_per_fold"] for p in pair_rows]
        d_vals = [p["delta_s_per_fold"] for p in pair_rows]
        b_med = round(statistics.median(b_vals), 4)
        w_med = round(statistics.median(w_vals), 4)
        d_med = round(statistics.median(d_vals), 4)
        b_lat = round(statistics.median(p["base"]["first_fold_latency_s"] for p in pair_rows), 3)
        w_lat = round(statistics.median(p["wide"]["first_fold_latency_s"] for p in pair_rows), 3)
        rec["abba"]["summary"] = {
            "base_s_per_fold_median": b_med,
            "wide_s_per_fold_median": w_med,
            "paired_delta_median": d_med,
            "paired_delta_mean": round(statistics.mean(d_vals), 4),
            "wide_wins_pairs": sum(1 for d in d_vals if d < 0),
            "base_first_fold_latency_s": b_lat,
            "wide_first_fold_latency_s": w_lat,
            "latency_ratio": round(w_lat / b_lat, 3),
            "base_32chip_fph_linear": round(32 * 3600 / b_med, 1),
            "wide_32chip_fph_linear": round(32 * 3600 / w_med, 1),
            "base_self_identical": len({tuple(p["base"]["shas"]) for p in pair_rows}) == 1,
            "wide_self_identical": len({tuple(p["wide"]["shas"]) for p in pair_rows}) == 1,
            "any_clock_artifact": any(p["base"]["clock_artifact"] or p["wide"]["clock_artifact"] for p in pair_rows),
        }
        print(f"=== ABBA Summary: {rec['abba']['summary']} ===", flush=True)
        dump()

    # 4. 300 s steady single-chip windows for both widths on the same chip
    if a.mode in ("steady", "both"):
        rec["steady"] = {}
        for B in (a.base, a.wide):
            print(f"=== {a.duration_s:.0f} s steady window B={B} ===", flush=True)
            fd, wait_s, take_la = _acquire_quiet_lock(a.timing_lock, a.max_load, a.quiet_wait)
            lock_taken = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            blocks = []
            try:
                t_win0 = time.perf_counter()
                bidx = 0
                while True:
                    info, _ = run_block(B, f"steady_B{B}_blk{bidx}")
                    blocks.append(info)
                    bidx += 1
                    elapsed = time.perf_counter() - t_win0
                    if elapsed >= a.duration_s:
                        break
                steady_wall = time.perf_counter() - t_win0
            finally:
                lock_released = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                _release_lock(fd)

            total_folds = len(blocks) * B
            eff_spf = round(steady_wall / total_folds, 4)
            blk_spfs = [x["s_per_fold"] for x in blocks]
            blk_mean = statistics.mean(blk_spfs)
            blk_sd = statistics.stdev(blk_spfs) if len(blk_spfs) > 1 else 0.0
            clks = [x["aiclk_median"] for x in blocks if x["aiclk_median"] is not None]
            min_clks = [x["aiclk_min"] for x in blocks if x["aiclk_min"] is not None]
            max_clks = [x["aiclk_max"] for x in blocks if x["aiclk_max"] is not None]
            rec["steady"][str(B)] = {
                "B": B,
                "lock_wait_s": wait_s,
                "take_loadavg": take_la,
                "lock_taken": lock_taken,
                "lock_released": lock_released,
                "steady_wall_s": round(steady_wall, 3),
                "steady_blocks": len(blocks),
                "steady_folds": total_folds,
                "effective_s_per_fold": eff_spf,
                "block_s_per_fold_mean": round(blk_mean, 4),
                "block_s_per_fold_median": round(statistics.median(blk_spfs), 4),
                "cv_pct": round(100.0 * blk_sd / blk_mean, 3) if blk_mean else 0.0,
                "first_fold_latency_median_s": round(statistics.median(x["first_fold_latency_s"] for x in blocks), 3),
                "sample_s_per_fold_median": round(statistics.median(x["sample_s_per_fold"] for x in blocks), 4),
                "step_ms_median": round(statistics.median(x["step_ms_median"] for x in blocks), 3),
                "step_ms_per_fold_median": round(statistics.median(x["step_ms_per_fold"] for x in blocks), 3),
                "aiclk_median": round(statistics.median(clks), 1) if clks else None,
                "aiclk_min": min(min_clks) if min_clks else None,
                "aiclk_max": max(max_clks) if max_clks else None,
                "clock_artifacts": sum(1 for x in blocks if x["clock_artifact"]),
                "folds_per_h_32_linear": round(32 * 3600 / eff_spf, 1),
                "all_blocks_identical": len({tuple(x["shas"]) for x in blocks}) == 1,
                "blocks": blocks,
            }
            print(f"=== Steady B={B} Summary: eff={eff_spf} s/fold ({total_folds} folds in {steady_wall:.1f}s), "
                  f"32-chip linear={rec['steady'][str(B)]['folds_per_h_32_linear']} f/h ===", flush=True)
            dump()

        b_eff = rec["steady"][str(a.base)]["effective_s_per_fold"]
        w_eff = rec["steady"][str(a.wide)]["effective_s_per_fold"]
        rec["steady"]["delta_wide_minus_base"] = round(w_eff - b_eff, 4)

    rec["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    dump()
    print("\nDONE", out_path, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
