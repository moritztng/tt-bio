"""Confidence-tail A/B on one chip, one process: `legacy` (each confidence sample read before the next is
enqueued, the distogram computed after the samples and, for OpenDDE with write_pae, twice) against `new`
(tt_bio as checked out). Blocks alternate legacy/new after one warm fold, same seeds in both arms. Per fold:
fold_s, the confidence stage wall (progress "confidence" -> fold return), AICLK in-fold (1 Hz), the coords
digest and every confidence output of every sample compared with torch.equal against the other arm's fold of
the same seed. A lever that moves any value is a bug.

    TT_VISIBLE_DEVICES=<chip> PYTHONPATH=<tree> python perf/opendde_v2/conftail/ab.py --input k512_9fm7.json \
        --checkpoint <ckpt> --out <dir> [--folds 3 --blocks 4]
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2] / "mol1" / "fair"))
sys.path.insert(0, str(HERE.parents[2]))


def legacy_patch():
    """The confidence tail as it was before wk/opendde-v2-wc-conftail, installed in place of the new one."""
    import ttnn
    from tt_bio import hostlane, opendde
    from tt_bio import protenix as P

    def confidence_device_samples(self, s_inputs, s_trunk, z_base_dev, coords, feats, keep_logits=False):
        confs = []
        for c in coords:
            logits = self._confidence_device_logits(s_inputs, s_trunk, z_base_dev, c, feats)
            reads = [hostlane.read(t) for t in logits]
            for t in logits:
                ttnn.deallocate(t)
            confs.append(hostlane.submit(self._postprocess_read, reads, self._dev_res["s_t_h"], feats, keep_logits))
        return [f.result() for f in confs]

    def _confidences(self, s_inputs, s_trunk, z_trunk, z_base, coords, feats, keep_logits=False, distogram=False):
        ch = self.confidence_head
        if z_base is None:
            confs = ch.confidence_samples(s_inputs, s_trunk, z_trunk.result(), coords, feats, keep_logits)
        else:
            z_base_dev = ch.z_base_upload(z_base.result())
            try:
                confs = ch.confidence_device_samples(s_inputs, s_trunk, z_base_dev, coords, feats, keep_logits)
            finally:
                ch.drop_device_resident()
        if keep_logits:
            from tt_bio.protenix_output import contact_probs
            contact = contact_probs(self.distogram_logits(z_trunk.result()), grid=self.distogram_grid)
            for c in confs:
                c["contact_probs"] = contact
        if distogram:   # OpenDDE's own second distogram, as its fold() computed it
            d = self.distogram_logits(z_trunk.result())
            for c in confs:
                c["distogram"] = d
        return confs

    saved = (P.ConfidenceHead.confidence_device_samples, P.Protenix._confidences)

    def on():
        P.ConfidenceHead.confidence_device_samples = confidence_device_samples
        P.Protenix._confidences = _confidences

    def off():
        P.ConfidenceHead.confidence_device_samples, P.Protenix._confidences = saved
    assert opendde  # fold() of OpenDDE routes through Protenix._confidences in both arms
    return on, off


def flat(conf):
    """Every tensor / number in a fold's confidence output, keyed by path."""
    import torch
    out = {}

    def walk(k, v):
        if isinstance(v, dict):
            for kk, vv in v.items():
                walk(f"{k}.{kk}", vv)
        elif isinstance(v, (list, tuple)):
            for i, vv in enumerate(v):
                walk(f"{k}[{i}]", vv)
        elif isinstance(v, torch.Tensor):
            out[k] = v.detach().cpu().clone()
        else:
            out[k] = v
    walk("conf", conf)
    return out


def same(a, b):
    import torch
    if a.keys() != b.keys():
        return False, sorted(set(a) ^ set(b))[:5]
    bad = [k for k in a if not (torch.equal(a[k], b[k]) if isinstance(a[k], torch.Tensor) else a[k] == b[k])]
    return not bad, bad[:5]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="opendde-v2")
    ap.add_argument("--input", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--seed", type=int, default=101)
    a = ap.parse_args()

    from tt_bio.main import ensure_p300_mesh_descriptor
    ensure_p300_mesh_descriptor()
    import clocksample
    from run import run_config, seeded
    from tt_bio import worker as W

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "msa-none").mkdir(exist_ok=True)
    log = open(out / "ab.jsonl", "a")

    def emit(rec):
        rec["t"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(json.dumps(rec), flush=True)

    cfg, jobs = run_config(a.model, Path(a.input).resolve(), out,
                           ["--recycling_steps", "10", "--sampling_steps", "200", "--diffusion_samples", "5",
                            "--msa_cache_only", "--msa_dir", str(out / "msa-none"), "--checkpoint", a.checkpoint])
    W._ensure_local_artifacts(cfg)
    state = W._WorkerState("tenstorrent")
    state.load_model(cfg)
    state.bind_run(f"{a.model}-conftail", cfg)
    legacy_on, legacy_off = legacy_patch()

    rec = {}
    fold = state.model.fold

    def recorded_fold(*args, **kw):
        pf = kw.get("progress_fn")

        def progress(stage, *pa, **pk):
            if stage == "confidence" and "t_conf" not in rec:
                rec["t_conf"] = time.time()
            return pf(stage, *pa, **pk) if pf else None
        kw["progress_fn"] = progress
        rec.clear()
        rec["t0"] = time.time()
        r = fold(*args, **kw)
        rec["t1"] = time.time()
        coords, conf = r if isinstance(r, tuple) else (r, None)
        rec["coords"] = hashlib.sha256(coords.detach().float().cpu().numpy().tobytes()).hexdigest()[:16]
        rec["conf"] = flat(conf)
        rec["flags"] = {k: kw.get(k) for k in ("distogram", "return_logits", "return_confidence")}
        return r

    state.model.fold = recorded_fold

    def job(tag, seed):
        sdir = out / f"{tag}-s{seed}"
        sdir.mkdir(parents=True, exist_ok=True)
        return seeded(jobs[0], seed), dict(cfg, seed=seed, struct_dir=str(sdir))

    p, c = job("warm", a.seed)
    t0 = time.time()
    state.predict_one(p, c)
    emit({"phase": "warm", "wall_s": round(time.time() - t0, 2), "flags": rec.get("flags")})

    ref = {}   # seed -> (arm, flat conf) of the first fold of that seed
    for b in range(a.blocks):
        arm = "legacy" if b % 2 == 0 else "new"
        (legacy_on if arm == "legacy" else legacy_off)()
        folds = []
        with clocksample.during(period=1.0) as clk:
            start = time.time()
            for i in range(a.folds):
                seed = a.seed + i
                p, c = job(f"b{b}", seed)
                with clocksample.during(period=1.0) as fclk:
                    state.predict_one(p, c)
                fs = (fclk.summary().get(0) or {})
                f = {"seed": seed, "fold_s": round(rec["t1"] - rec["t0"], 3),
                     "conf_s": round(rec["t1"] - rec["t_conf"], 3), "coords": rec["coords"],
                     "aiclk_median": fs.get("median"), "aiclk_min": fs.get("min"), "n_conf_keys": len(rec["conf"])}
                if seed in ref:
                    ok, bad = same(ref[seed][1], rec["conf"])
                    f["equal_vs"] = ref[seed][0]
                    f["conf_equal"] = ok
                    if not ok:
                        f["diff_keys"] = bad
                else:
                    ref[seed] = (f"b{b}", rec["conf"])
                folds.append(f)
            wall = time.time() - start
        cs = clk.summary().get(0) or {}
        emit({"phase": "block", "block": b, "arm": arm, "folds": a.folds, "wall_s": round(wall, 3),
              "s_per_fold": round(wall / a.folds, 3), "conf_s_mean": round(sum(f["conf_s"] for f in folds) / len(folds), 3),
              "aiclk_median": cs.get("median"), "aiclk_min": cs.get("min"), "aiclk_n": cs.get("n"), "per_fold": folds})
    legacy_off()
    emit({"phase": "done"})


if __name__ == "__main__":
    main()
