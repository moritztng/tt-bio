#!/usr/bin/env python3
"""BZG power attribution on the B=8 cfcb_512 fold (census protocol) with a 20 Hz sysfs sampler.

Arms, one process, after 1 cold + 1 warm B=8 batch:
  fold    --reps warm B=8 batches, top stages wrapped in device sync (a handful per fold), every
          20 Hz telemetry sample joined to the stage running at that instant: per stage mean W,
          AICLK, share of samples above power1_max.
  ops     1 B=8 batch with every ttnn op outside trace capture synced (census_main61 protocol):
          per op site ms/fold, used to rank sites.
  burn    the top --top sites by synced ms/fold (Pairformer only, or all with --scope all), each
          re-run back to back on its live args at its 3rd Pairformer call for --burn-s seconds
          (sync every 16 calls) with the sampler on: steady W, AICLK, ms/call, mJ/call. An in-place
          op drifts its own values, so this fold's output is discarded; power is what is read.
Telemetry is read-only sysfs (tt_aiclk, hwmon power1/curr1/temp1/in0). No limit is written.
"""
from __future__ import annotations

import argparse
import glob
import importlib
import inspect
import json
import os
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
for p in (ROOT, ROOT / "perf", ROOT / "perf" / "other512", ROOT / "scripts" / "gpu_vs_tt"):
    sys.path.insert(0, str(p))

FIXTURE = ROOT / "perf" / "size512" / "fixtures" / "cfcb_512.yaml"
B2, TT = "tt_bio.boltz2", "tt_bio.tenstorrent"
STAGES = [
    f"{TT}:InputAtomEncoderDevice.__call__",
    f"{B2}:InputEmbedder.forward",
    f"{TT}:MSA.__call__",
    f"{TT}:Pairformer.__call__",
    f"{B2}:DistogramModule.forward",
    f"{B2}:DiffusionConditioning.forward",
    f"{B2}:AtomDiffusion.sample",
    f"{B2}:AtomDiffusion.sample_lanes",
    f"{B2}:ConfidenceModule.forward",
]


class Sampler:
    """20 Hz read of one chip's sysfs telemetry into memory: (t, aiclk, W, A, C, mV)."""

    def __init__(self, node: int, hz: float = 20.0):
        d = f"/sys/class/tenstorrent/tenstorrent!{node}"
        h = glob.glob(f"{d}/device/hwmon/hwmon*")[0]
        self.paths = [f"{d}/tt_aiclk", f"{h}/power1_input", f"{h}/curr1_input", f"{h}/temp1_input", f"{h}/in0_input"]
        self.pmax = int(open(f"{h}/power1_max").read()) / 1e6
        self.imax = int(open(f"{h}/curr1_max").read()) / 1e3
        self.tmax = int(open(f"{h}/temp1_max").read()) / 1e3
        self.period = 1.0 / hz
        self.rows: list[tuple] = []
        self._stop = threading.Event()
        self._th = threading.Thread(target=self._run, daemon=True)

    def read(self):
        v = []
        for p in self.paths:
            with open(p) as f:
                v.append(int(f.read()))
        return (time.perf_counter(), v[0], v[1] / 1e6, v[2] / 1e3, v[3] / 1e3, v[4])

    def _run(self):
        nxt = time.perf_counter()
        while not self._stop.is_set():
            try:
                self.rows.append(self.read())
            except (OSError, ValueError):
                pass
            nxt += self.period
            dt = nxt - time.perf_counter()
            if dt > 0:
                self._stop.wait(dt)
            else:
                nxt = time.perf_counter()

    def start(self):
        self._th.start()
        return self

    def stop(self):
        self._stop.set()
        self._th.join()

    def window(self, t0, t1):
        return [r for r in self.rows if t0 <= r[0] < t1]


def summ(rows, pmax, t_s=None):
    if not rows:
        return {"n": 0}
    W = [r[2] for r in rows]
    A = [r[1] for r in rows]
    out = dict(
        n=len(rows),
        W_mean=round(statistics.fmean(W), 1),
        W_p90=round(sorted(W)[int(0.9 * (len(W) - 1))], 1),
        W_max=round(max(W), 1),
        frac_above_pmax=round(sum(w > pmax for w in W) / len(W), 3),
        frac_above_160w=round(sum(w > 160.0 for w in W) / len(W), 3),
        aiclk_med=statistics.median(A),
        aiclk_mean=round(statistics.fmean(A), 1),
        aiclk_min=min(A),
        I_mean=round(statistics.fmean(r[3] for r in rows), 1),
        T_max=round(max(r[4] for r in rows), 1),
        V_mean=round(statistics.fmean(r[5] for r in rows), 1),
    )
    if t_s is not None:
        out["J"] = round(out["W_mean"] * t_s, 2)
    return out


def _sequence(path: Path) -> str:
    for line in path.read_text().splitlines():
        if line.strip().startswith("sequence:"):
            return line.split(":", 1)[1].strip()
    raise ValueError(path)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--arms", default="fold,ops,burn")
    ap.add_argument("--top", type=int, default=14)
    ap.add_argument("--burn-s", type=float, default=4.0)
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--scope", choices=["pf", "all"], default="pf",
                    help="burn Pairformer sites only (pf) or every untraced site with >= 3 calls (all)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    arms = set(a.arms.split(","))
    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    import torch
    torch.set_grad_enabled(False)
    import ttnn
    from tt_bio import esmfold2 as _E
    import tt_bio.tenstorrent as T
    from tt_bio.main import to_batch
    from tt_bio.runtime import umd_index_to_dev_node
    from tt_bio.worker import _WorkerState, _ensure_local_artifacts
    import tt_baseline
    from fold_ab_multi import patch_boltz2_cfg

    chip = int(os.environ["TT_VISIBLE_DEVICES"])
    node = umd_index_to_dev_node()[chip]
    S = Sampler(node).start()

    tt_baseline.RECYCLING_STEPS, tt_baseline.SAMPLING_STEPS, tt_baseline.DIFFUSION_SAMPLES = 3, 200, 1
    patch_boltz2_cfg(diffusion_trace=True)
    _E.set_progress(lambda *x, **k: None)
    T.get_device(trace="diffusion")

    work = Path(tempfile.mkdtemp(prefix="bzg-power-"))
    seq = _sequence(FIXTURE)
    paths = []
    for i in range(a.batch):
        k = (i * 37) % len(seq)
        p = work / f"v{i}.yaml"
        p.write_text("version: 1\nsequences:\n  - protein:\n      id: A\n"
                     f"      sequence: {seq[k:] + seq[:k]}\n      msa: empty\n")
        paths.append(p)
    cfg = dict(
        model="boltz2", fast=a.fast, output_format="cif", recycling_steps=3, sampling_steps=200,
        diffusion_samples=1, seed=0, trace=True, msa_dir=str(work / "msa"), struct_dir=str(work / "out"),
        use_msa_server=False, msa_db_path=None, use_envdb=False, msa_endpoint=None, single_sequence=True,
        msa_server_url=None, msa_pairing_strategy="greedy", msa_server_username=None,
        msa_server_password=None, api_key_value=None, max_msa_seqs=8192,
        write_pae=False, write_pde=False, write_embeddings=False, method=None,
    )
    _ensure_local_artifacts(cfg)
    state = _WorkerState("tenstorrent")
    state.load_model(cfg)
    state.bind_run("bzg-power", cfg)
    state.pfn = lambda *x, **k: None
    model = state.model
    batches = [to_batch(state.prepare(p, method=None, progress=state.pfn)[0], state.torch_device) for p in paths]

    def run():
        torch.manual_seed(0)
        with state._maybe_ref_bf16():
            return model.predict_many(batches)

    dev = T.get_device()

    def sync():
        ttnn.synchronize_device(dev)

    out = dict(
        machine=socket.gethostname(), chip=chip, node=node, B=a.batch, fast=a.fast,
        git=(subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
             or ((ROOT / ".commit").read_text().strip()[:10] if (ROOT / ".commit").exists() else "")),
        limits=dict(power1_max_W=S.pmax, curr1_max_A=S.imax, temp1_max_C=S.tmax),
        omp=os.environ.get("OMP_NUM_THREADS"),
        started=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    )

    def flush():
        out_path.write_text(json.dumps(out, indent=1) + "\n")

    sync(); time.sleep(2.0)
    t = time.perf_counter(); time.sleep(2.0)
    out["idle"] = summ(S.window(t, time.perf_counter()), S.pmax)
    t0 = time.perf_counter(); run(); out["cold_s"] = round(time.perf_counter() - t0, 3)
    t0 = time.perf_counter(); run(); out["warm_s"] = round(time.perf_counter() - t0, 3)
    print(f"idle {out['idle']} cold={out['cold_s']} warm={out['warm_s']}", flush=True)
    out["stats_after_warm"] = {k: getattr(T, k) for k in (
        "DIT_GRES_STATS", "DIT_MMGATE_STATS", "DIT_QKVF_STATS",
        "B2_TOKEN_DIT_SDPA_STATS", "APB_SDPA_STATS", "APB_CONCAT_HEADS_STATS",
        "DIT_BIAS8_STATS", "ATOM_KVW_STATS", "TRIMUL_TAIL_L1_STATS",
        "TRIMUL_GOUT_STATS", "TRIMUL_TAIL_ROWS_STATS", "TRIMUL_CONCAT_FROM_L1_STATS",
        "TRANSITION_H_CHUNK_STATS", "TRANSITION_ADD_ROWS_STATS", "PAIR_INPLACE_STATS",
        "PAIR_BIAS_STATS", "RESIDUAL_L1_STATS", "ATOM_L1_STATS", "MASK_TRANS_STATS",
        "ATOM_AXIS_BUCKET_STATS", "TRIMUL_MASK_L1_STATS",
    ) if hasattr(T, k)}
    import tt_bio.dit_mcast as _dm
    out["dit_mcast_stats"] = {k: getattr(_dm, k) for k in dir(_dm) if k.endswith("_STATS")}
    print("stats", json.dumps(out["stats_after_warm"]), flush=True)
    flush()

    capturing = {"on": False}
    _cap = T.capture_trace

    def cap(*args, **kw):
        capturing["on"] = True
        try:
            return _cap(*args, **kw)
        finally:
            capturing["on"] = False

    T.capture_trace = cap
    stack: list[str] = []

    sites = []
    for spec in STAGES:
        mod, path = spec.split(":")
        owner = importlib.import_module(mod)
        *cls, attr = path.split(".")
        try:
            for c in cls:
                owner = getattr(owner, c)
            sites.append((owner, attr, getattr(owner, attr), spec.split(":")[-1]))
        except AttributeError:
            out.setdefault("missing", []).append(spec)

    if "fold" in arms:
        wins: list[tuple] = []

        def swrap(key, fn):
            def w(*args, **kw):
                if capturing["on"] or stack:
                    return fn(*args, **kw)
                sync()
                t0 = time.perf_counter()
                stack.append(key)
                try:
                    return fn(*args, **kw)
                finally:
                    stack.pop()
                    sync()
                    wins.append((key, t0, time.perf_counter()))
            return w

        for owner, attr, fn, key in sites:
            setattr(owner, attr, swrap(key, fn))
        walls = []
        tf0 = time.perf_counter()
        for _ in range(a.reps):
            t0 = time.perf_counter(); run(); walls.append(time.perf_counter() - t0)
        tf1 = time.perf_counter()
        for owner, attr, fn, key in sites:
            setattr(owner, attr, fn)
        allrows = S.window(tf0, tf1)
        st = {}
        for key in sorted({w[0] for w in wins}):
            ws = [w for w in wins if w[0] == key]
            rows = [r for w in ws for r in S.window(w[1], w[2])]
            dur = sum(w[2] - w[1] for w in ws)
            st[key] = dict(s_per_fold=round(dur / (a.reps * a.batch), 4), **summ(rows, S.pmax, dur / (a.reps * a.batch)))
        inwin = {round(r[0], 4) for w in wins for r in S.window(w[1], w[2])}
        gaps = [r for r in allrows if round(r[0], 4) not in inwin]
        st["host/other"] = summ(gaps, S.pmax)
        out["fold"] = dict(s_per_fold=round(sum(walls) / (a.reps * a.batch), 4),
                           all=summ(allrows, S.pmax, sum(walls) / (a.reps * a.batch)), stages=st)
        print("fold", json.dumps(out["fold"]["all"]), flush=True)
        for k, v in st.items():
            print("  ", k, json.dumps(v), flush=True)
        flush()

    opstack: list[int] = []
    saved = []
    for mod in (ttnn, ttnn.experimental, ttnn.transformer):
        for name in dir(mod):
            fn = getattr(mod, name, None)
            if (name.startswith("_") or not callable(fn) or isinstance(fn, type) or name in (
                    "synchronize_device", "deallocate", "to_torch", "from_torch", "get_device_tensors",
                    "begin_trace_capture", "end_trace_capture", "execute_trace", "release_trace", "clone",
                    "allocate_tensor_on_device", "get_memory_view")):
                continue
            if not (type(fn).__name__ in ("FastOperation", "Operation")
                    or str(getattr(fn, "__module__", "")).startswith("ttnn")):
                continue
            saved.append((mod, name, fn))

    def site_of():
        f = inspect.currentframe().f_back.f_back
        while f is not None and "/tt_bio/" not in f.f_code.co_filename:
            f = f.f_back
        return f"{Path(f.f_code.co_filename).stem}.{f.f_code.co_name}:{f.f_lineno}" if f else "?"

    def in_pairformer():
        return "Pairformer.__call__" in stack

    pf_wrap = [(o, at, fn, k) for o, at, fn, k in sites if k == "Pairformer.__call__"]

    def mark(key, fn):
        def w(*args, **kw):
            stack.append(key)
            try:
                return fn(*args, **kw)
            finally:
                stack.pop()
        return w

    def patch_ops(factory):
        for mod, name, fn in saved:
            try:
                setattr(mod, name, factory(name, fn))
            except Exception:
                pass
        for owner, attr, fn, key in pf_wrap:
            setattr(owner, attr, mark(key, fn))

    def unpatch_ops():
        for mod, name, fn in saved:
            try:
                setattr(mod, name, fn)
            except Exception:
                pass
        for owner, attr, fn, key in pf_wrap:
            setattr(owner, attr, fn)

    rank = []
    if "ops" in arms or "burn" in arms:
        ops: dict = {}

        def owrap(name, fn):
            def w(*args, **kw):
                if capturing["on"] or opstack:
                    return fn(*args, **kw)
                key = f"{site_of()} {name}"
                sync(); t0 = time.perf_counter()
                opstack.append(1)
                try:
                    return fn(*args, **kw)
                finally:
                    opstack.pop()
                    sync()
                    r = ops.setdefault(key, [0.0, 0, 0])
                    r[0] += time.perf_counter() - t0
                    r[1] += 1
                    r[2] += in_pairformer()
            return w

        patch_ops(owrap)
        t0 = time.perf_counter(); run(); wall = time.perf_counter() - t0
        unpatch_ops()
        rows = sorted(({"op": k, "ms_per_fold": round(1e3 * v[0] / a.batch, 2), "n_per_fold": v[1] / a.batch,
                        "ms_per_call": round(1e3 * v[0] / v[1], 4), "pf_calls": v[2]} for k, v in ops.items()),
                      key=lambda r: -r["ms_per_fold"])
        out["ops"] = dict(wall_s=round(wall, 3), total_ms_per_fold=round(sum(r["ms_per_fold"] for r in rows), 1),
                          rows=rows[:200])
        rank = [r for r in rows if (r["pf_calls"] > 4 if a.scope == "pf" else r["n_per_fold"] * a.batch >= 3)
                and not r["op"].endswith((" from_device", " copy_host_to_device_tensor", " record_event", " event_synchronize"))][: a.top]
        print("ops", out["ops"]["total_ms_per_fold"], "ms/fold synced", flush=True)
        flush()

    if "burn" in arms and rank:
        want = {r["op"]: r for r in rank}
        cnt: dict = {}
        burns: list = []

        def addrs(v, acc):
            if isinstance(v, ttnn.Tensor):
                try:
                    acc.add(v.buffer_address())
                except Exception:
                    pass
            elif isinstance(v, (list, tuple)):
                for x in v:
                    addrs(x, acc)
            elif isinstance(v, dict):
                for x in v.values():
                    addrs(x, acc)
            return acc

        def free_new(r, keep):
            if isinstance(r, ttnn.Tensor):
                try:
                    if r.is_allocated() and r.buffer_address() not in keep:
                        ttnn.deallocate(r)
                except Exception:
                    pass
            elif isinstance(r, (list, tuple)):
                for x in r:
                    free_new(x, keep)

        def burn(key, fn, args, kw):
            # In context, on the live args: a replay on cloned args would run a generic_op whose
            # runtime args still point at the original (by then freed) buffers.
            r0 = want[key]
            keep = addrs(list(args), set()) | addrs(kw, set())
            try:
                sync(); time.sleep(1.0)
                n = 0
                t0 = time.perf_counter()
                while time.perf_counter() - t0 < a.burn_s:
                    for _ in range(16):
                        free_new(fn(*args, **kw), keep)
                    n += 16
                    sync()
                t1 = time.perf_counter()
                ms = 1e3 * (t1 - t0) / n
                s = summ(S.window(t0 + 1.0, t1), S.pmax)
                cell = dict(op=key, calls=n, ms_per_call=round(ms, 4), ms_per_call_synced=r0["ms_per_call"],
                            ms_per_fold_synced=r0["ms_per_fold"], **s)
                if s.get("n"):
                    cell["mJ_per_call"] = round(s["W_mean"] * ms, 2)
                    cell["throttle_ms_per_fold"] = round(r0["ms_per_fold"] * (1 - s["aiclk_med"] / 1350), 2)
                    # Device truth: burned ms/call x calls/fold (the synced column is part host dispatch).
                    cell["n_per_fold"] = r0["n_per_fold"]
                    cell["ms_per_fold_burn"] = round(ms * r0["n_per_fold"], 2)
                    cell["throttle_ms_per_fold_burn"] = round(ms * r0["n_per_fold"] * (1 - s["aiclk_med"] / 1350), 2)
                print("burn", json.dumps(cell), flush=True)
            except Exception as e:
                cell = dict(op=key, error=f"{type(e).__name__}: {e}"[:300])
                print("burn-error", key, e, flush=True)
            burns.append(cell)
            out["burn"] = burns
            flush()

        def bwrap(name, fn):
            def w(*args, **kw):
                if capturing["on"] or opstack or (a.scope == "pf" and not in_pairformer()):
                    return fn(*args, **kw)
                key = f"{site_of()} {name}"
                if key in want:
                    cnt[key] = cnt.get(key, 0) + 1
                    if cnt[key] == 3:
                        opstack.append(1)
                        try:
                            burn(key, fn, args, kw)
                        finally:
                            opstack.pop()
                opstack.append(1)
                try:
                    return fn(*args, **kw)
                finally:
                    opstack.pop()
            return w

        patch_ops(bwrap)
        try:
            run()
        except Exception as e:
            out["burn_fold_error"] = f"{type(e).__name__}: {e}"[:300]
        unpatch_ops()
        sync()
        missed = [k for k in want if k not in {c["op"] for c in burns}]
        out["burn_missed"] = missed
        flush()

    S.stop()
    out["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
