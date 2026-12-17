#!/usr/bin/env python3
"""bzg-power-floor: what an attached Blackhole chip draws when no kernel runs, and whether cutting it buys clock.

One chip (TT_VISIBLE_DEVICES, a UMD index; sysfs is read on its /dev node via tt_bio.runtime).

  --mode floor --arm closed|bare|fw|ttbio|warm [--fw] --secs S --out X.json
      closed  nothing opened, telemetry only
      bare    ttnn.open_device(0), no tt_bio import (the wheel's precompiled firmware)
      fw      bare open through the tt_bio overlay with fw_clock_gating, firmware JIT-built
      ttbio   tt_bio.tenstorrent.get_device(trace="diffusion"), the open every fold uses
      warm    ttbio + Boltz-2 loaded + one B=8 cfcb_512 batch run, then idle (--fw: with fw_clock_gating)
  --mode single [--fw] --out X.json         one B=8 leg: cold + warm untimed, then a timed batch under
                                           /tmp/bzg-timing.lock with board power / AICLK / Vcore sampled inside it
  --mode abba --pairs 4 --chip C --cores a,b --out X.json
      A = main (precompiled firmware), B = main + fw_clock_gating; A B B A ..., own TT_METAL_CACHE per arm,
      pod guard before every leg.
Telemetry is read-only sysfs. Nothing here writes a limit, a clock or firmware to flash.
"""
from __future__ import annotations

import argparse
import fcntl
import glob
import hashlib
import json
import os
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
LOCK_PATH = "/tmp/bzg-timing.lock"


NODE: int | None = None  # --node; resolving it imports tt_bio, which the bare arm must not do before ttnn


def _node() -> int:
    if NODE is not None:
        return NODE
    from tt_bio.runtime import umd_index_to_dev_node
    return umd_index_to_dev_node()[int(os.environ["TT_VISIBLE_DEVICES"])]


class Sampler:
    """10 Hz sysfs telemetry of one chip: (t, aiclk MHz, board W, Vcore mV, ASIC C)."""

    def __init__(self, node: int, hz: float = 10.0):
        d = f"/sys/class/tenstorrent/tenstorrent!{node}"
        h = glob.glob(f"{d}/device/hwmon/hwmon*")[0]
        self.paths = [f"{d}/tt_aiclk", f"{h}/power1_input", f"{h}/in0_input", f"{h}/temp1_input"]
        self.rows: list[tuple] = []
        self.period = 1.0 / hz
        self._stop = threading.Event()

    def _read(self):
        v = []
        for p in self.paths:
            with open(p) as f:
                v.append(int(f.read()))
        return (time.time(), v[0], v[1] / 1e6, v[2], v[3] / 1e3)

    def _loop(self):
        while not self._stop.is_set():
            try:
                self.rows.append(self._read())
            except (OSError, ValueError):
                pass
            self._stop.wait(self.period)

    def __enter__(self):
        self._t = threading.Thread(target=self._loop, daemon=True)
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join(timeout=5)
        return False

    def summary(self, t0=None, t1=None) -> dict:
        r = [x for x in self.rows if (t0 is None or x[0] >= t0) and (t1 is None or x[0] <= t1)]
        if not r:
            return {"n": 0}
        clk, w, v, c = (sorted(x[i] for x in r) for i in (1, 2, 3, 4))
        q = lambda s, p: s[min(len(s) - 1, int(p * len(s)))]  # noqa: E731
        # 1 s bins: the brief asks for 1 s power; the mean of 1 s means is the same mean, the spread is the bins'
        bins: dict[int, list[float]] = {}
        for x in r:
            bins.setdefault(int(x[0]), []).append(x[2])
        b = sorted(statistics.fmean(v_) for v_ in bins.values())
        return {
            "n": len(r), "secs": round(r[-1][0] - r[0][0], 1),
            "W_mean": round(statistics.fmean(w), 2), "W_med": round(q(w, 0.5), 2),
            "W_1s_min": round(b[0], 2), "W_1s_max": round(b[-1], 2), "W_p90": round(q(w, 0.9), 1),
            "aiclk_med": q(clk, 0.5), "aiclk_p10": q(clk, 0.1), "aiclk_mean": round(statistics.fmean(clk), 1),
            "share_1350": round(sum(1 for x in clk if x >= 1350) / len(clk), 3),
            "V_mean": round(statistics.fmean(v), 1), "T_max": round(c[-1], 1),
            "above_130W": round(sum(1 for x in w if x > 130) / len(w), 3),
        }


def _fw_overlay():
    """Point this process at an overlay with fw_clock_gating; must run before ttnn is imported."""
    from tt_bio import metal_overlay as M
    return M.enable(("fw_clock_gating",))


def _digest(tensors) -> str:
    h = hashlib.sha256()
    for t in tensors:
        h.update(t.detach().cpu().float().contiguous().numpy().tobytes())
    return h.hexdigest()[:16]


def _setup_model(batch_n: int, tag: str):
    """The bzg B=8 cfcb_512 cell protocol (bzg-kl-sdpa2 ab_b8_fold.py): 8 rotations of the 512-token sequence,
    single sequence, 3 recycles, 200 steps, 1 sample, diffusion trace. Returns run_once()."""
    for p in (REPO, REPO / "perf", REPO / "perf" / "other512", REPO / "scripts" / "gpu_vs_tt"):
        sys.path.insert(0, str(p))
    from tt_bio.main import ensure_p300_mesh_descriptor
    ensure_p300_mesh_descriptor()
    import torch
    torch.set_grad_enabled(False)
    import ttnn
    from tt_bio import esmfold2 as _E
    import tt_bio.tenstorrent as T
    from tt_bio.main import to_batch
    from tt_bio.worker import _WorkerState, _ensure_local_artifacts
    from tt_bio.runtime import seed_everything
    import tt_baseline
    from fold_ab_multi import patch_boltz2_cfg

    tt_baseline.RECYCLING_STEPS, tt_baseline.SAMPLING_STEPS, tt_baseline.DIFFUSION_SAMPLES = 3, 200, 1
    patch_boltz2_cfg(diffusion_trace=True)
    _E.set_progress(lambda *x, **k: None)
    T.get_device(trace="diffusion")
    fixture = REPO / "perf" / "size512" / "fixtures" / "cfcb_512.yaml"
    seq = next(line.split(":", 1)[1].strip() for line in fixture.read_text().splitlines()
               if line.strip().startswith("sequence:"))
    work = Path(tempfile.mkdtemp(prefix=f"bzg-floor-{tag}-"))
    paths = []
    for i in range(batch_n):
        k = (i * 37) % len(seq)
        p = work / f"v{i}.yaml"
        p.write_text("version: 1\nsequences:\n  - protein:\n      id: A\n"
                     f"      sequence: {seq[k:] + seq[:k]}\n      msa: empty\n")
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
    state.bind_run(f"bzg-floor-{tag}", cfg)
    state.pfn = lambda *x, **k: None
    model = state.model
    batches = [to_batch(state.prepare(p, method=None, progress=state.pfn)[0], state.torch_device) for p in paths]

    def run_once():
        seed_everything(0)
        with state._maybe_ref_bf16():
            preds = model.predict_many(batches)
        ttnn.synchronize_device(T.get_device())
        return preds

    return run_once


def _rev() -> str:
    """The tree's commit: git when it is a checkout, else the REV file a `git archive` deploy writes."""
    r = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    return r.stdout.strip() or (REPO / "REV").read_text().strip()


def _env_facts() -> dict:
    return {k: os.environ.get(k) for k in ("TT_VISIBLE_DEVICES", "TT_METAL_RUNTIME_ROOT", "TT_METAL_CACHE",
                                           "TT_METAL_DISABLE_PRECOMPILED_FW", "TT_METAL_SLOW_DISPATCH_MODE",
                                           "TT_BIO_METAL_OVERLAY")}


def run_floor(a) -> int:
    node = _node()
    res = {"arm": a.arm, "label": a.label, "fw": a.fw, "node": node, "secs": a.secs}
    t_open = time.time()
    dev = None
    if a.arm == "fw" or (a.arm == "warm" and a.fw):
        res["overlay"] = str(_fw_overlay())
    if a.arm == "bare" or a.arm == "fw":
        import ttnn
        dev = ttnn.open_device(device_id=0)
        close = lambda: ttnn.close_device(dev)  # noqa: E731
    elif a.arm == "ttbio":
        import tt_bio.tenstorrent as T
        dev = T.get_device(trace="diffusion")
        close = T.cleanup
    elif a.arm == "warm":
        run_once = _setup_model(8, "warm")
        t = time.time()
        preds = run_once()
        res["first_batch_s"] = round(time.time() - t, 2)
        res["coords_digest"] = _digest([p["coords"] for p in preds])
        import tt_bio.tenstorrent as T
        close = T.cleanup
    else:
        close = lambda: None  # noqa: E731
    res["open_s"] = round(time.time() - t_open, 2)
    res["env"] = _env_facts()
    time.sleep(a.settle)
    with Sampler(node) as s:
        time.sleep(a.secs)
    res["idle"] = s.summary()
    close()
    Path(a.out).write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res), flush=True)
    return 0


def run_single(a) -> int:
    node = _node()
    if a.fw:
        _fw_overlay()
    run_once = _setup_model(a.batch, f"leg{'B' if a.fw else 'A'}")
    _ = run_once()
    warm = run_once()
    # warm idle power records the leg's gating state: the clock-gating registers outlive a device close, so an
    # A leg that inherits them from a B leg reads ~40 W here instead of ~58 W (cg1 jitfw1, 2026-12-17)
    time.sleep(3)
    with Sampler(node) as si:
        time.sleep(10)
    t_wait = time.time()
    with open(LOCK_PATH, "a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)  # one timed region on the box at a time (bzg rows share it)
        taken = time.time()
        load0 = os.getloadavg()[0]
        with Sampler(node) as s:
            t0, p0 = time.time(), time.perf_counter()
            preds = run_once()
            dt, t1 = time.perf_counter() - p0, time.time()
        load1 = os.getloadavg()[0]
        fcntl.flock(lock, fcntl.LOCK_UN)
    res = dict(
        arm="B" if a.fw else "A", node=node, B=a.batch,
        git=_rev(),
        wall_s=round(dt, 4), s_per_fold=round(dt / a.batch, 4),
        tele=s.summary(t0, t1), idle_W=si.summary()["W_mean"], J_per_fold=None,
        lock_wait_s=round(taken - t_wait, 1), load=[round(load0, 1), round(load1, 1)],
        warm_digest=_digest([p["coords"] for p in warm]),
        coords_digest=_digest([p["coords"] for p in preds]),
        plddt_digest=_digest([p["plddt"] for p in preds]),
        env=_env_facts(),
    )
    if res["tele"]["n"]:
        res["J_per_fold"] = round(res["tele"]["W_mean"] * dt / a.batch, 1)
    Path(a.out).write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res), flush=True)
    return 0


def run_abba(a) -> int:
    out = Path(a.out).resolve()
    legs_dir = out.parent / f"{out.stem}_legs"
    legs_dir.mkdir(parents=True, exist_ok=True)
    sched = []
    for p in range(a.pairs):
        sched += [("A", p), ("B", p)] if p % 2 == 0 else [("B", p), ("A", p)]
    legs = []
    for i, (arm, p) in enumerate(sched):
        g = subprocess.run(["bash", a.guard], capture_output=True, text=True)
        if g.returncode != 0:
            print(f"GUARD FAILED before leg {i}: {g.stdout} {g.stderr}", file=sys.stderr, flush=True)
            return 4
        # reset before every leg, both arms: the gating registers survive a close, so without it every A leg after
        # the first B leg runs gated too
        rr = subprocess.run(["flock", "-w", "300", "/tmp/bzg-reset.lock", "tt-smi", "-r", str(a.chip)],
                            env={k: v for k, v in os.environ.items() if k != "TT_VISIBLE_DEVICES"},
                            capture_output=True, text=True)
        # on .33 tt-smi resets the chip, then exits 1 re-discovering the box (dead chip 8 reads 0xffffffff); the
        # leg's idle_W shows whether the reset took
        print(f"reset chip {a.chip} before leg {i}: rc={rr.returncode}", flush=True)
        cache = out.parent / f"metal-cache-{arm}-c{a.chip}"
        cache.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, TT_VISIBLE_DEVICES=str(a.chip), TT_BIO_LEASE_CARDS=str(a.chip),
                   TT_BIO_LEASE_HOLDER="worker:bzg-power-floor", TT_METAL_CACHE=str(cache),
                   OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2", PYTHONPATH=str(REPO),
                   TT_BIO_BH_CLOCK_GATING="1" if arm == "B" else "0")  # explicit: gating is default-on on the branch
        leg = legs_dir / f"leg{i}_p{p}_{arm}.json"
        cmd = ["flock", f"/tmp/bzg-chip-{a.chip}.lock", "taskset", "-c", a.cores, sys.executable, __file__,
               "--mode", "single", "--batch", str(a.batch), "--out", str(leg)]
        if arm == "B":
            cmd += ["--fw"]
        print(f"=== LEG {i} pair={p} arm={arm} {time.strftime('%H:%M:%SZ', time.gmtime())} ===", flush=True)
        r = subprocess.run(cmd, env=env)
        if r.returncode != 0:
            print(f"LEG {i} failed rc={r.returncode}", file=sys.stderr, flush=True)
            return r.returncode
        legs.append(json.loads(leg.read_text()))
    by = {(l["arm"], p): l for l, (_, p) in zip(legs, sched)}
    rows = []
    for p in range(a.pairs):
        la, lb = by[("A", p)], by[("B", p)]
        rows.append(dict(pair=p, A=la["s_per_fold"], B=lb["s_per_fold"], d=round(lb["s_per_fold"] - la["s_per_fold"], 4),
                         A_clk=la["tele"].get("aiclk_med"), B_clk=lb["tele"].get("aiclk_med"),
                         A_W=la["tele"].get("W_mean"), B_W=lb["tele"].get("W_mean"),
                         A_idle_W=la.get("idle_W"), B_idle_W=lb.get("idle_W"),
                         A_J=la["J_per_fold"], B_J=lb["J_per_fold"]))
    med = lambda k: round(statistics.median(r[k] for r in rows), 4)  # noqa: E731
    summ = dict(finished=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), chip=a.chip, B=a.batch, B_patch="fw_clock_gating",
                A_med=med("A"), B_med=med("B"), d_med=med("d"), deltas=[r["d"] for r in rows],
                A_clk_med=med("A_clk"), B_clk_med=med("B_clk"), A_W_med=med("A_W"), B_W_med=med("B_W"),
                A_idle_W_med=med("A_idle_W"), B_idle_W_med=med("B_idle_W"),
                A_digests=sorted({l["coords_digest"] for l in legs if l["arm"] == "A"}),
                B_digests=sorted({l["coords_digest"] for l in legs if l["arm"] == "B"}),
                pairs=rows, legs=legs)
    out.write_text(json.dumps(summ, indent=2) + "\n")
    print("SUMMARY " + json.dumps({k: v for k, v in summ.items() if k != "legs"}), flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("floor", "single", "abba"), required=True)
    ap.add_argument("--arm", choices=("closed", "bare", "fw", "ttbio", "warm"))
    ap.add_argument("--fw", action="store_true", help="add the fw_clock_gating firmware overlay patch")
    ap.add_argument("--secs", type=float, default=60.0)
    ap.add_argument("--settle", type=float, default=5.0)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--pairs", type=int, default=4)
    ap.add_argument("--chip", type=int, default=24)
    ap.add_argument("--cores", default="24,56")
    ap.add_argument("--guard", default="/home/ttuser/bzg/census/guard.sh")
    ap.add_argument("--node", type=int, default=None, help="/dev/tenstorrent node of the chip (else resolved)")
    ap.add_argument("--label", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    global NODE
    NODE = a.node
    return {"floor": run_floor, "single": run_single, "abba": run_abba}[a.mode](a)


if __name__ == "__main__":
    sys.exit(main())
