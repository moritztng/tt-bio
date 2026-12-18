#!/usr/bin/env python3
"""Decompose 16-fold diff_lanes diffusion (two lockstep B=8 traces) with GIL-free 20 Hz AICLK/W sampling.

Measures on the shippable stack (cfcb_512, B=16, 3 recycles, 200 steps, 1 sample, diff_lanes ON):
  - Total AtomDiffusion.sample_lanes wall time and its breakdown:
      prime_traced (conditioning + buffer setup for both lanes)
      step 0 capture (both B=8 traces)
      steady steps 1..199: per-pair wall ms, per-lane-step wall ms, launch_traced (H2D + exec/read/event),
        collect_traced (event_sync + to_torch), host work between collect and next launch (align/update + aug/noise)
      drain (final finish + teardown)
  - In-context pure-device trace replays right after step 199 finishes and before lane 1's trace is released:
      single_lane_replay: 200x lane-0 execute_trace back-to-back, CLOCKED via subprocess 20 Hz sysfs sampler
      alt_lanes_replay:   100x alternating (lane 0, lane 1) = 200 execute_trace calls, CLOCKED
      d2h_ms / h2d_ms:    50x live buffer transfers
  - Residual bubble under diff_lanes = (steady_pair_ms / 2) - alt_lanes_replay_ms.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "bzg_power"))
import opburn as O  # noqa: E402


class SubprocessSampler:
    """20 Hz sysfs telemetry in a child process so ttnn.synchronize_device's GIL hold never starves AICLK."""

    def __init__(self, node: int, hz: float = 20.0):
        d = f"/sys/class/tenstorrent/tenstorrent!{node}"
        h = glob.glob(f"{d}/device/hwmon/hwmon*")[0]
        self.paths = [f"{d}/tt_aiclk", f"{h}/power1_input", f"{h}/curr1_input", f"{h}/temp1_input", f"{h}/in0_input"]
        self.pmax = int(open(f"{h}/power1_max").read()) / 1e6
        self.hz = hz
        self.tmp = Path(tempfile.mkstemp(prefix="bzg-clk-", suffix=".jsonl")[1])
        self.proc = None
        self.rows: list[tuple] = []

    def start(self):
        code = (
            "import json, sys, time\n"
            "paths = json.loads(sys.argv[1]); period = 1.0 / float(sys.argv[2]); out = open(sys.argv[3], 'w', buffering=1)\n"
            "nxt = time.clock_gettime(time.CLOCK_MONOTONIC)\n"
            "while True:\n"
            "    try:\n"
            "        v = [int(open(p).read()) for p in paths]\n"
            "        t = time.clock_gettime(time.CLOCK_MONOTONIC)\n"
            "        out.write(f'{t:.6f} {v[0]} {v[1]/1e6:.3f} {v[2]/1e3:.3f} {v[3]/1e3:.3f} {v[4]}\\n')\n"
            "    except Exception:\n"
            "        pass\n"
            "    nxt += period\n"
            "    dt = nxt - time.clock_gettime(time.CLOCK_MONOTONIC)\n"
            "    if dt > 0: time.sleep(dt)\n"
            "    else: nxt = time.clock_gettime(time.CLOCK_MONOTONIC)\n"
        )
        self.proc = subprocess.Popen(
            [sys.executable, "-c", code, json.dumps(self.paths), str(self.hz), str(self.tmp)],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        time.sleep(0.2)
        return self

    def stop(self):
        if self.proc is not None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.rows = []
        for line in self.tmp.read_text().splitlines():
            p = line.split()
            if len(p) == 6:
                self.rows.append((float(p[0]), int(p[1]), float(p[2]), float(p[3]), float(p[4]), int(p[5])))
        try:
            self.tmp.unlink()
        except OSError:
            pass

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()
        return False

    def summary(self):
        if not self.rows:
            return {}
        return {
            "n": len(self.rows),
            "aiclk_med": round(statistics.median(r[1] for r in self.rows), 1),
            "W_mean": round(sum(r[2] for r in self.rows) / len(self.rows), 2),
            "T_max": round(max(r[4] for r in self.rows), 1),
        }

    def window(self, t0: float, t1: float):
        return [r for r in self.rows if t0 <= r[0] < t1]


def mono() -> float:
    return time.clock_gettime(time.CLOCK_MONOTONIC)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--replays", type=int, default=200)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import torch
    torch.set_grad_enabled(False)
    import ttnn
    from tt_bio import boltz2 as B2
    from tt_bio import esmfold2 as _E
    import tt_bio.tenstorrent as T
    from tt_bio.main import to_batch
    from tt_bio.runtime import umd_index_to_dev_node
    from tt_bio.worker import _WorkerState, _ensure_local_artifacts
    import tt_baseline
    from fold_ab_multi import patch_boltz2_cfg

    chip = int(os.environ["TT_VISIBLE_DEVICES"])
    S = SubprocessSampler(umd_index_to_dev_node()[chip]).start()
    tt_baseline.RECYCLING_STEPS, tt_baseline.SAMPLING_STEPS, tt_baseline.DIFFUSION_SAMPLES = 3, 200, 1
    patch_boltz2_cfg(diffusion_trace=True)
    _E.set_progress(lambda *x, **k: None)
    T.get_device(trace="diffusion")

    work = Path(tempfile.mkdtemp(prefix="bzg-lanes-bub-"))
    seq = O._sequence(O.FIXTURE)
    paths = []
    for i in range(a.batch):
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
    state.bind_run("bzg-lanes-bub", cfg)
    state.pfn = lambda *x, **k: None
    batches = [to_batch(state.prepare(p, method=None, progress=state.pfn)[0], state.torch_device) for p in paths]

    def run():
        torch.manual_seed(0)
        with state._maybe_ref_bf16():
            return state.model.predict_many(batches)

    dev = T.get_device()
    out = dict(
        chip=chip, B=a.batch, levers=os.environ.get("TT_BIO_LEVERS"),
        started=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    )

    t0 = mono(); run(); out["cold_s"] = round(mono() - t0, 3)
    t0 = mono(); run(); out["warm_s"] = round(mono() - t0, 3)

    # Instrumentation state for the 3rd batch (warm steady state).
    prime_stamps: list[tuple[float, float]] = []
    cap_stamps: list[tuple[float, float]] = []
    launch_events: list[dict] = []
    collect_events: list[dict] = []
    lane_mods: list = []
    in_lanes = {"on": False, "replayed": False}
    lanes_win = [0.0, 0.0]
    replay_win: list[tuple[str, float, float, int]] = []
    xfer_stats: dict = {}

    orig_sample_lanes = B2.AtomDiffusion.sample_lanes
    orig_prime = T.DiffusionModule.prime_traced
    orig_launch = T.DiffusionModule.launch_traced
    orig_collect = T.DiffusionModule.collect_traced
    orig_reset = T.DiffusionModule.reset_static_cache

    def wrap_sample_lanes(self, *args, **kw):
        in_lanes["on"] = True
        lanes_win[0] = mono()
        try:
            return orig_sample_lanes(self, *args, **kw)
        finally:
            lanes_win[1] = mono()
            in_lanes["on"] = False

    def wrap_prime(self, *args, **kw):
        t0 = mono()
        r = orig_prime(self, *args, **kw)
        prime_stamps.append((t0, mono()))
        if self not in lane_mods:
            lane_mods.append(self)
        return r

    def wrap_launch(self, r, times, *cond, **kw):
        if self not in lane_mods:
            lane_mods.append(self)
        lid = lane_mods.index(self)
        tr = getattr(self, "_diff_trace", None)
        if tr is None or tr.get("tid") is None:
            t0 = mono()
            h = orig_launch(self, r, times, *cond, **kw)
            cap_stamps.append((t0, mono()))
            launch_events.append(dict(lid=lid, cap=True, t0=t0, t1=cap_stamps[-1][1]))
            return h
        # Steady step: replicate _execute_traced + launch_traced to split H2D vs execute/read/event.
        N = r.shape[1]
        t0 = mono()
        atom_pad_cached = self._cache_get("atom_pad", 0)
        r_pad = torch.nn.functional.pad(r, (0, 0, 0, atom_pad_cached)) if atom_pad_cached else r
        ttnn.copy_host_to_device_tensor(self._host_tt_rm(r_pad) if tr["rm_in"] else self._host_tt(r_pad), tr["in_r"])
        ttnn.copy_host_to_device_tensor(self._host_tt(times), tr["in_times"])
        t_h2d = mono()
        ttnn.execute_trace(self.tt_device, tr["tid"], cq_id=0, blocking=False)
        host = ttnn.from_device(tr["out"], blocking=False)
        ev = ttnn.record_event(self.tt_device)
        t1 = mono()
        launch_events.append(dict(lid=lid, cap=False, t0=t0, t_h2d=t_h2d, t1=t1))
        return host, ev, N

    @staticmethod
    def wrap_collect(handle):
        host, event, N = handle
        t0 = mono()
        ttnn.event_synchronize(event)
        t_sync = mono()
        res = torch.Tensor(ttnn.to_torch(host)).to(torch.float32)[:, :N, :]
        t1 = mono()
        collect_events.append(dict(t0=t0, t_sync=t_sync, t1=t1))
        return res

    def _run_replays():
        # Both lanes finished all 200 steps cleanly and both traces are still live!
        trs = [m._diff_trace for m in lane_mods if getattr(m, "_diff_trace", None) is not None]
        if len(trs) < 2:
            out["replay_error"] = f"expected 2 live traces, found {len(trs)}"
            return
        ttnn.synchronize_device(dev)
        time.sleep(1.0)
        # 1) Single-lane pure replay (200x lane 0)
        t0 = mono()
        for _ in range(a.replays):
            ttnn.execute_trace(dev, trs[0]["tid"], cq_id=0, blocking=False)
        ttnn.synchronize_device(dev)
        t1 = mono()
        replay_win.append(("single_lane", t0, t1, a.replays))

        time.sleep(1.0)
        # 2) Alternating two-lane pure replay (100x lane 0 + lane 1 = 200 lane replays)
        pairs = a.replays // 2
        t0 = mono()
        for _ in range(pairs):
            ttnn.execute_trace(dev, trs[0]["tid"], cq_id=0, blocking=False)
            ttnn.execute_trace(dev, trs[1]["tid"], cq_id=0, blocking=False)
        ttnn.synchronize_device(dev)
        t1 = mono()
        replay_win.append(("alt_lanes", t0, t1, pairs * 2))

        # 3) Isolated live D2H and H2D transfer timings (synced)
        def timeit(fn, n=50):
            ttnn.synchronize_device(dev)
            xs = []
            for _ in range(n):
                s0 = mono(); fn(); ttnn.synchronize_device(dev); xs.append(1e3 * (mono() - s0))
            return round(statistics.median(xs), 3)

        tr0 = trs[0]
        m0 = lane_mods[0]
        r_dummy = torch.zeros(list(tr0["in_r"].shape), dtype=torch.float32)
        t_dummy = torch.zeros(list(tr0["in_times"].shape), dtype=torch.float32)
        xfer_stats["d2h_from_device_ms"] = timeit(lambda: ttnn.from_device(tr0["out"], blocking=True))
        xfer_stats["d2h_to_torch_ms"] = timeit(lambda: ttnn.to_torch(tr0["out"]))
        xfer_stats["h2d_r_ms"] = timeit(
            lambda: ttnn.copy_host_to_device_tensor(m0._host_tt_rm(r_dummy) if tr0["rm_in"] else m0._host_tt(r_dummy), tr0["in_r"])
        )
        xfer_stats["h2d_times_ms"] = timeit(
            lambda: ttnn.copy_host_to_device_tensor(m0._host_tt(t_dummy), tr0["in_times"])
        )
        xfer_stats["shapes"] = dict(out=list(tr0["out"].shape), in_r=list(tr0["in_r"].shape), rm_in=bool(tr0.get("rm_in")))

    def wrap_reset(self):
        if in_lanes["on"] and not in_lanes["replayed"] and len(lane_mods) >= 2 and self is lane_mods[1]:
            in_lanes["replayed"] = True
            t_r0 = mono()
            try:
                _run_replays()
            except Exception as e:
                out["replay_error"] = f"{type(e).__name__}: {e}"[:300]
            out["replay_overhead_s"] = round(mono() - t_r0, 3)
        return orig_reset(self)

    B2.AtomDiffusion.sample_lanes = wrap_sample_lanes
    T.DiffusionModule.prime_traced = wrap_prime
    T.DiffusionModule.launch_traced = wrap_launch
    T.DiffusionModule.collect_traced = wrap_collect
    T.DiffusionModule.reset_static_cache = wrap_reset
    try:
        t_f0 = mono()
        run()
        t_f1 = mono()
    finally:
        B2.AtomDiffusion.sample_lanes = orig_sample_lanes
        T.DiffusionModule.prime_traced = orig_prime
        T.DiffusionModule.launch_traced = orig_launch
        T.DiffusionModule.collect_traced = orig_collect
        T.DiffusionModule.reset_static_cache = orig_reset

    S.stop()

    # Summarize fold and diffusion stage (excluding replay_overhead_s).
    rep_ov = out.get("replay_overhead_s", 0.0)
    fold_wall = (t_f1 - t_f0) - rep_ov
    diff_wall = (lanes_win[1] - lanes_win[0]) - rep_ov
    steady = [e for e in launch_events if not e["cap"]]
    # Pair step wall: launch_events go (L0, L1, L0, L1, ...); measure L0[i] -> L0[i+1] on steady steps
    l0 = [e for e in steady if e["lid"] == 0]
    l1 = [e for e in steady if e["lid"] == 1]
    pair_steps_ms = [1e3 * (l0[i + 1]["t0"] - l0[i]["t0"]) for i in range(len(l0) - 1)]
    lane_steps_ms = [1e3 * (steady[i + 1]["t0"] - steady[i]["t0"]) for i in range(len(steady) - 1)]
    h2d_ms = [1e3 * (e["t_h2d"] - e["t0"]) for e in steady]
    exec_ms = [1e3 * (e["t1"] - e["t_h2d"]) for e in steady]
    launch_ms = [1e3 * (e["t1"] - e["t0"]) for e in steady]
    # Collect events: first 2 are for step 0 capture, next 396 are steady, last 2 are drain.
    c_steady = collect_events[2:-2] if len(collect_events) > 4 else collect_events
    sync_ms = [1e3 * (e["t_sync"] - e["t0"]) for e in c_steady]
    totorch_ms = [1e3 * (e["t1"] - e["t_sync"]) for e in c_steady]
    collect_ms = [1e3 * (e["t1"] - e["t0"]) for e in c_steady]
    # Host work between collect_traced end and the very next launch_traced start (align/update + aug/noise + precond)
    # collect_events[k] runs right before launch_events[k + 2] (step 0 has 2 captures with no prior collect).
    host_after_collect_ms = []
    for k in range(2, min(len(collect_events) - 2, len(launch_events) - 2)):
        dt = 1e3 * (launch_events[k + 2]["t0"] - collect_events[k]["t1"])
        if 0 <= dt < 50.0:
            host_after_collect_ms.append(dt)
    # Gap between launch_traced end and next lane's collect_traced start (Python loop overhead)
    loop_gap_ms = []
    for k in range(2, min(len(collect_events) - 3, len(launch_events) - 2)):
        dt = 1e3 * (collect_events[k + 1]["t0"] - launch_events[k + 2]["t1"])
        if 0 <= dt < 50.0:
            loop_gap_ms.append(dt)

    # Clock window for steady diffusion (between first steady launch and last steady launch)
    diff_clk = O.summ(S.window(steady[0]["t0"], steady[-1]["t1"]), S.pmax) if steady else {"n": 0}
    prime_s = sum(b - a_ for a_, b in prime_stamps)
    cap_s = sum(b - a_ for a_, b in cap_stamps)
    steady_s = (steady[-1]["t1"] - steady[0]["t0"]) if steady else 0.0

    out["fold"] = dict(
        wall_s_excl_replay=round(fold_wall, 3),
        s_per_fold=round(fold_wall / a.batch, 4),
        sample_lanes_s=round(diff_wall, 3),
        sample_lanes_s_per_fold=round(diff_wall / a.batch, 4),
        prime_s=round(prime_s, 3),
        prime_s_per_fold=round(prime_s / a.batch, 4),
        capture_s=round(cap_s, 3),
        capture_s_per_fold=round(cap_s / a.batch, 4),
        steady_s=round(steady_s, 3),
        steady_s_per_fold=round(steady_s / a.batch, 4),
        drain_and_other_s=round(diff_wall - prime_s - cap_s - steady_s, 3),
        n_lanes=len(lane_mods),
        n_launches=len(launch_events),
        n_steady_launches=len(steady),
        pair_step_ms_med=round(statistics.median(pair_steps_ms), 3) if pair_steps_ms else None,
        lane_step_ms_med=round(statistics.median(lane_steps_ms), 3) if lane_steps_ms else None,
        launch_ms_med=round(statistics.median(launch_ms), 3) if launch_ms else None,
        launch_h2d_ms_med=round(statistics.median(h2d_ms), 3) if h2d_ms else None,
        launch_exec_ms_med=round(statistics.median(exec_ms), 3) if exec_ms else None,
        collect_ms_med=round(statistics.median(collect_ms), 3) if collect_ms else None,
        collect_sync_ms_med=round(statistics.median(sync_ms), 3) if sync_ms else None,
        collect_totorch_ms_med=round(statistics.median(totorch_ms), 3) if totorch_ms else None,
        host_after_collect_ms_med=round(statistics.median(host_after_collect_ms), 3) if host_after_collect_ms else None,
        loop_gap_ms_med=round(statistics.median(loop_gap_ms), 3) if loop_gap_ms else None,
        **{f"clk_{k}": v for k, v in diff_clk.items()},
    )

    out["replays"] = {}
    for name, r0, r1, n in replay_win:
        rc = O.summ(S.window(r0 + 0.5, r1), S.pmax)
        out["replays"][name] = dict(
            n=n,
            ms_per_step=round(1e3 * (r1 - r0) / n, 3),
            **{f"clk_{k}": v for k, v in rc.items()},
        )
    out["xfer"] = xfer_stats

    if "alt_lanes" in out["replays"] and out["fold"]["pair_step_ms_med"] is not None:
        lane_wall = out["fold"]["pair_step_ms_med"] / 2.0
        alt_rep = out["replays"]["alt_lanes"]["ms_per_step"]
        sng_rep = out["replays"]["single_lane"]["ms_per_step"]
        # 200 steps x 2 lanes / 16 folds = 25 lane-steps per fold
        out["residual_bubble_vs_alt_ms"] = round(lane_wall - alt_rep, 3)
        out["residual_bubble_vs_alt_s_per_fold"] = round((lane_wall - alt_rep) * 25.0 / 1e3, 4)
        out["residual_bubble_vs_single_ms"] = round(lane_wall - sng_rep, 3)
        out["residual_bubble_vs_single_s_per_fold"] = round((lane_wall - sng_rep) * 25.0 / 1e3, 4)

    out["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
