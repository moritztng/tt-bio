#!/usr/bin/env python3
"""B=8 fold A/B for T1's work layout: `predict_many` of eight circular shifts of cfcb_512's chain (census-b8's cell:
512 tokens, single sequence, 3 recycles, 200 steps, 1 sample, diffusion trace on), one process, arms toggled in
place (every T1 knob is in its program-cache key, so both arms' programs stay compiled). Arm `off` forces the
pre-change layout (--off-knobs), arm `on` is the branch default. Each arm is warmed, then --pairs interleaved
pairs (ABBA), wall per fold, AICLK sampled during each batch, loadavg beside it. Accuracy: every arm's coordinates
and pLDDT are hashed per batch; byte-identical across arms is the claim, any difference is printed.

    TT_VISIBLE_DEVICES=4 python3 perf/bzg_pipet1/fold_ab.py --off-knobs T1_ROWS=16 --pairs 4 --out out/ab.json
"""
from __future__ import annotations

import argparse, hashlib, json, os, socket, statistics, subprocess, sys, tempfile, time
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


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--pairs", type=int, default=4)
    ap.add_argument("--off-knobs", required=True, help="K=V[,K=V]: trimul_tail attributes for the `off` arm; "
                    "a value 'dropkey' removes Boltz-2's (4, 8, 4) entry from that dict knob")
    ap.add_argument("--timing-lock", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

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
    work = Path(tempfile.mkdtemp(prefix="bzg-pipe-t1-"))
    seq = _sequence(FIXTURE)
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
    state.bind_run("bzg-pipe-t1", cfg)
    state.pfn = lambda *x, **k: None
    model = state.model
    batches = [to_batch(state.prepare(p, method=None, progress=state.pfn)[0], state.torch_device) for p in paths]

    import tt_bio.trimul_tail as TTL
    dev = T.get_device()

    def run():
        torch.manual_seed(0)
        with state._maybe_ref_bf16():
            preds = model.predict_many(batches)
        ttnn.synchronize_device(dev)
        return preds

    def digest(preds):
        h = hashlib.sha256()
        for p in preds:
            for k in sorted(p):
                v = p[k]
                if hasattr(v, "detach"):
                    h.update(k.encode()); h.update(v.detach().float().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()[:16]

    off = {}
    for kv in a.off_knobs.split(","):
        k, v = kv.split("=")
        cur = getattr(TTL, k)
        off[k] = ({kk: vv for kk, vv in cur.items() if kk != (4, 8, 4)} if v == "dropkey" else int(v))
    on = {k: getattr(TTL, k) for k in off}

    def arm(name):
        for k, v in (off if name == "off" else on).items():
            setattr(TTL, k, v)

    out = dict(machine=socket.gethostname(), visible=os.environ.get("TT_VISIBLE_DEVICES"), B=a.batch,
               git=subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                                  capture_output=True, text=True).stdout.strip(),
               off_knobs=a.off_knobs, omp=os.environ.get("OMP_NUM_THREADS"),
               started=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), legs=[])
    flush = lambda: out_path.write_text(json.dumps(out, indent=1, default=str) + "\n")  # noqa: E731
    dig = {}
    for name in ("off", "on", "off", "on"):      # cold + warm of each arm, outside the timing lock
        arm(name)
        t0 = time.perf_counter(); preds = run()
        dig.setdefault(name, []).append(digest(preds))
        out.setdefault("warm", []).append([name, round(time.perf_counter() - t0, 3)])
        print("warm", name, out["warm"][-1][1], dig[name][-1], flush=True)
    out["plddt"] = [round(float(p["complex_plddt"]), 6) for p in preds]
    flush()
    if a.timing_lock:
        import fcntl
        lk = open(a.timing_lock, "a"); tw = time.time()
        fcntl.flock(lk, fcntl.LOCK_EX)
        out["lock_wait_s"] = round(time.time() - tw)
        arm("on"); run(); arm("off"); run()      # re-warm after the wait
    for i in range(a.pairs):
        for name in (("off", "on") if i % 2 == 0 else ("on", "off")):
            arm(name)
            la = os.getloadavg()[0]
            with during(period=0.5) as clk:
                t0 = time.perf_counter(); preds = run(); w = time.perf_counter() - t0
            dig[name].append(digest(preds))
            out["legs"].append(dict(arm=name, pair=i, s_per_fold=round(w / a.batch, 4), aiclk=clk.summary(),
                                    loadavg=[la, os.getloadavg()[0]], digest=dig[name][-1]))
            print(name, i, round(w / a.batch, 4), clk.line(), la, dig[name][-1], flush=True)
            flush()
    d = []
    for i in range(a.pairs):
        r = {l["arm"]: l["s_per_fold"] for l in out["legs"] if l["pair"] == i}
        d.append(round(r["on"] - r["off"], 4))
    out["delta_s_per_fold"] = d
    out["median_delta"] = statistics.median(d)
    out["off_med"] = statistics.median(l["s_per_fold"] for l in out["legs"] if l["arm"] == "off")
    out["on_med"] = statistics.median(l["s_per_fold"] for l in out["legs"] if l["arm"] == "on")
    out["digests"] = {k: sorted(set(v)) for k, v in dig.items()}
    out["identical"] = len(set(dig["off"]) | set(dig["on"])) == 1
    flush()
    print(json.dumps({k: out[k] for k in ("delta_s_per_fold", "median_delta", "off_med", "on_med", "identical",
                                          "digests")}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
