#!/usr/bin/env python3
"""B=8 fold-level ABBA for a module-global knob: wall per fold, AICLK during, coordinates compared bit for bit.

Eight circular shifts of cfcb_512's chain through `predict_many` (census_b8's batch), one cold and one warm batch per
arm, then --pairs ABBA pairs of warm batches. Arm B sets MODULE.NAME=VALUE (and clears that module's program cache).

    TT_VISIBLE_DEVICES=28 python3 perf/bzg_pipe_sdpa/ab_b8.py --set tt_bio.triatt_sdpa_tail.FILL_ODD_COLUMN=1 --out o.json
"""
from __future__ import annotations

import argparse, importlib, json, os, socket, statistics, subprocess, sys, tempfile, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
for p in (ROOT, ROOT / "perf", ROOT / "perf" / "other512", ROOT / "scripts" / "gpu_vs_tt"):
    sys.path.insert(0, str(p))
FIXTURE = ROOT / "perf" / "size512" / "fixtures" / "cfcb_512.yaml"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--pairs", type=int, default=4)
    ap.add_argument("--tokens", type=int, default=0, help="crop cfcb_512's chain to this many residues (0: all 512)")
    ap.add_argument("--set", action="append", required=True, help="module.NAME=int value for arm B (repeatable)")
    ap.add_argument("--quiet-wait", type=int, default=900)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import torch
    torch.set_grad_enabled(False)
    import ttnn
    from clocksample import during
    from tt_bio import esmfold2 as _E
    import tt_bio.tenstorrent as T
    from tt_bio.main import to_batch
    from tt_bio.worker import _WorkerState, _ensure_local_artifacts
    import tt_baseline
    from fold_ab_multi import patch_boltz2_cfg
    tt_baseline.RECYCLING_STEPS, tt_baseline.SAMPLING_STEPS, tt_baseline.DIFFUSION_SAMPLES = 3, 200, 1
    patch_boltz2_cfg(diffusion_trace=True)
    _E.set_progress(lambda *x, **k: None)
    T.get_device(trace="diffusion")
    sets = []
    for s in a.set:
        k, v = s.split("=")
        mod, name = k.rsplit(".", 1)
        m = importlib.import_module(mod)
        sets.append((m, name, type(getattr(m, name))(int(v)), getattr(m, name)))
    work = Path(tempfile.mkdtemp(prefix="bzg-pipe-ab-"))
    seq = next(l.split(":", 1)[1].strip() for l in FIXTURE.read_text().splitlines() if l.strip().startswith("sequence:"))[:a.tokens or None]
    paths = []
    for i in range(a.batch):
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
    state.bind_run("bzg-pipe-ab", cfg)
    state.pfn = lambda *x, **k: None
    model = state.model
    batches = [to_batch(state.prepare(p, method=None, progress=state.pfn)[0], state.torch_device) for p in paths]

    def arm(b):
        for m, name, vb, va in sets:
            setattr(m, name, vb if b else va)
            if hasattr(m, "_CACHE"):
                m._CACHE.clear()

    def run():
        torch.manual_seed(0)
        with state._maybe_ref_bf16():
            preds = model.predict_many(batches)
        return [t.float().clone() for p in preds for t in (p["coords"], p["z"])]

    out = dict(machine=socket.gethostname(), visible=os.environ.get("TT_VISIBLE_DEVICES"), B=a.batch, sets=a.set,
               tokens=a.tokens or 512,
               git=subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                                  capture_output=True, text=True).stdout.strip(),
               started=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), walls={"A": [], "B": []})
    flush = lambda: Path(a.out).write_text(json.dumps(out, indent=1) + "\n")  # noqa: E731
    ref = {}
    for b in (0, 1):                      # cold + warm per arm, reference coordinates
        arm(b); run(); ref[b] = run()
    out["coords_equal"] = all(torch.equal(x, y) for x, y in zip(ref[0], ref[1]))
    out["coords_maxdiff"] = max(float((x - y).abs().max()) for x, y in zip(ref[0], ref[1]))
    flush()
    t_wait = time.time()                  # timing wants a quiet host: wait up to --quiet-wait s for loadavg < 10
    while os.getloadavg()[0] >= 10 and time.time() - t_wait < a.quiet_wait:
        time.sleep(15)
    out["quiet_wait_s"], out["loadavg_start"] = round(time.time() - t_wait), os.getloadavg()[0]
    order = [b for _ in range(a.pairs) for b in ((0, 1) if _ % 2 == 0 else (1, 0))]
    la = [os.getloadavg()[0]]
    with during(period=0.5) as clk:
        for b in order:
            arm(b)
            t0 = time.perf_counter(); run(); w = time.perf_counter() - t0
            out["walls"]["AB"[b]].append(round(w / a.batch, 4))
            la.append(os.getloadavg()[0])
            flush()
    arm(0)
    A, B = out["walls"]["A"], out["walls"]["B"]
    out["delta_s_per_fold"] = [round(y - x, 4) for x, y in zip(A, B)]
    out["median_A"], out["median_B"] = statistics.median(A), statistics.median(B)
    out["median_delta"] = statistics.median(out["delta_s_per_fold"])
    out["clock"], out["clock_line"], out["loadavg"] = clk.summary(), clk.line(), la
    flush()
    print(json.dumps({k: out[k] for k in ("coords_equal", "median_A", "median_B", "median_delta", "clock_line")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
