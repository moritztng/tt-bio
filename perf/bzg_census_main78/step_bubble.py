#!/usr/bin/env python3
"""How much of a B=8 diffusion step is device time, and how much is the per-step host round trip.

Same fold as opburn.py (cfcb_512, B=8, 3 recycles, 200 steps, 1 sample, trace on). After a cold and a warm
batch, one more batch runs with `DiffusionModule.forward_traced` timestamped at entry and exit:
  in_call  = entry -> exit: H2D of r and times, execute_trace, device run, D2H read of the output
  between  = exit -> next entry: the host sampler (noise, rigid align, update) with the device idle
Then the captured trace is replayed back to back (--replays, non-blocking, one sync at the end) for the pure
device ms/step, and H2D / D2H are each timed alone on the live buffers. AICLK is sampled at 20 Hz during
both the fold and the replay. bubble = step wall - pure replay = what the device waits on the host per step.
"""
from __future__ import annotations

import argparse, json, os, statistics, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "bzg_power"))
import opburn as O  # noqa: E402  (sets sys.path for tt_baseline / fold_ab_multi)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--replays", type=int, default=200)
    ap.add_argument("--replay-at", type=int, default=100, help="step at which the in-context replay runs")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import torch
    torch.set_grad_enabled(False)
    import ttnn
    from tt_bio import esmfold2 as _E
    import tt_bio.tenstorrent as T
    from tt_bio.main import to_batch
    from tt_bio.runtime import umd_index_to_dev_node
    from tt_bio.worker import _WorkerState, _ensure_local_artifacts
    import tempfile
    import tt_baseline
    from fold_ab_multi import patch_boltz2_cfg

    chip = int(os.environ["TT_VISIBLE_DEVICES"])
    S = O.Sampler(umd_index_to_dev_node()[chip]).start()
    tt_baseline.RECYCLING_STEPS, tt_baseline.SAMPLING_STEPS, tt_baseline.DIFFUSION_SAMPLES = 3, 200, 1
    patch_boltz2_cfg(diffusion_trace=True)
    _E.set_progress(lambda *x, **k: None)
    T.get_device(trace="diffusion")
    work = Path(tempfile.mkdtemp(prefix="bzg-bubble-"))
    seq = O._sequence(O.FIXTURE)
    paths = []
    for i in range(a.batch):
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
    state.bind_run("bzg-bubble", cfg)
    state.pfn = lambda *x, **k: None
    batches = [to_batch(state.prepare(p, method=None, progress=state.pfn)[0], state.torch_device) for p in paths]

    def run():
        torch.manual_seed(0)
        with state._maybe_ref_bf16():
            return state.model.predict_many(batches)

    dev = T.get_device()
    out = dict(chip=chip, B=a.batch, levers=os.environ.get("TT_BIO_LEVERS"),
               started=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    t0 = time.perf_counter(); run(); out["cold_s"] = round(time.perf_counter() - t0, 2)
    t0 = time.perf_counter(); run(); out["warm_s"] = round(time.perf_counter() - t0, 2)

    stamps, mods = [], []
    orig = T.DiffusionModule.forward_traced

    def timed(self, *args, **kw):
        t_in = time.perf_counter()
        r = orig(self, *args, **kw)
        stamps.append((t_in, time.perf_counter()))
        # The trace is released when the batch ends, so the pure-device replay has to happen while it
        # is alive: at step `--replay-at`, in context, on the buffers the fold itself just used.
        if len(stamps) == a.replay_at and "replay" not in out:
            try:
                _replay(out, self._diff_trace, dev=dev, ttnn=ttnn, S=S, O=O, a=a, n_steps=0)
            except Exception as e:
                out["replay_error"] = f"{type(e).__name__}: {e}"[:300]
            mods.append(self)
        return r

    T.DiffusionModule.forward_traced = timed
    t0 = time.perf_counter(); run(); wall = time.perf_counter() - t0
    T.DiffusionModule.forward_traced = orig
    ins = [1e3 * (b - a_) for a_, b in stamps]
    btw = [1e3 * (stamps[i + 1][0] - stamps[i][1]) for i in range(len(stamps) - 1)]
    btw = [x for x in btw if x < 50.0]          # drop the gap between sample batches / stages
    step = [1e3 * (stamps[i + 1][0] - stamps[i][0]) for i in range(len(stamps) - 1)]
    step = [x for x in step if x < 200.0]
    fold_clk = O.summ(S.window(stamps[0][0], stamps[-1][1]), S.pmax)
    out["fold"] = dict(wall_s=round(wall, 3), s_per_fold=round(wall / a.batch, 4), steps=len(stamps),
                       in_call_ms_med=round(statistics.median(ins), 3), between_ms_med=round(statistics.median(btw), 3),
                       step_ms_med=round(statistics.median(step), 3), diffusion_s=round(stamps[-1][1] - stamps[0][0], 3),
                       **{f"clk_{k}": v for k, v in fold_clk.items()})

    if "replay" in out:
        st, rp = out["fold"]["step_ms_med"], out["replay"]["ms_per_step"]
        out["bubble_ms_per_step"] = round(st - rp, 3)
        out["bubble_s_per_fold"] = round((st - rp) * len(stamps) / a.batch / 1e3, 4)
    S.stop()
    out["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out), flush=True)
    return 0


def _replay(out, tr, *, dev, ttnn, S, O, a, n_steps):
    ttnn.synchronize_device(dev)
    time.sleep(1.0)
    t0 = time.perf_counter()
    for _ in range(a.replays):
        ttnn.execute_trace(dev, tr["tid"], cq_id=0, blocking=False)
    ttnn.synchronize_device(dev)
    t1 = time.perf_counter()
    rep_clk = O.summ(S.window(t0, t1), S.pmax)
    out["replay"] = dict(n=a.replays, ms_per_step=round(1e3 * (t1 - t0) / a.replays, 3),
                         **{f"clk_{k}": v for k, v in rep_clk.items()})

    def timeit(fn, n=50):
        ttnn.synchronize_device(dev)
        xs = []
        for _ in range(n):
            t = time.perf_counter(); fn(); ttnn.synchronize_device(dev); xs.append(1e3 * (time.perf_counter() - t))
        return round(statistics.median(xs), 3)

    out["d2h_ms"] = timeit(lambda: ttnn.to_torch(tr["out"]))
    out["shapes"] = dict(out=list(tr["out"].shape), in_r=list(tr["in_r"].shape), rm_in=bool(tr.get("rm_in")))


if __name__ == "__main__":
    sys.exit(main())
