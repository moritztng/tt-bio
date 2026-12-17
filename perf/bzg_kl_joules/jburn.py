#!/usr/bin/env python3
"""Rank arms of ONE fused op by joules per call, on the fold's own live call.

Why joules: the B=8 `cfcb_512` cell is power-capped (state/bzg/POWER.md). Mean board power sits at
122-130 W against a 130 W limit, so the controller, not the schedule, sets AICLK: an arm that keeps
ms/call and spends fewer joules raises the clock the whole fold runs at. ms/call alone cannot see
that, which is why every arm here reports mJ/call and the clock it sustained.

Protocol, per arm, at the Nth call of the op inside Pairformer (same hook as `perf/bzg_power/opburn.py`):
  1. one call with the arm's knobs, outputs copied to host -> bit-exact vs the base arm (or rel RMS),
  2. a `--burn-s` burn of that same call (sync every 16) with the 20 Hz sysfs sampler on
     -> ms/call, sustained W, AICLK, mJ/call, and s/fold at the op's call count.
Telemetry is read-only sysfs. No limit, firmware or board setting is touched.

    TT_VISIBLE_DEVICES=<chip> python perf/bzg_kl_joules/jburn.py --op sdpa --arms knobs --out x.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
for p in (ROOT, ROOT / "perf", ROOT / "perf" / "other512", ROOT / "scripts" / "gpu_vs_tt",
          ROOT / "perf" / "bzg_power"):
    sys.path.insert(0, str(p))

FIXTURE = ROOT / "perf" / "size512" / "fixtures" / "cfcb_512.yaml"

# calls per fold at B=8 cfcb_512 (census main66, state/bzg/CENSUSMAIN66.md)
CALLS_PER_FOLD = {"sdpa": 560, "t1": 560}

#: `triatt_sdpa_tail` arms. Knobs closed by `state/bzg/KLSDPA2.md` (SUBEXP_MATH_TILES, READ_PACE,
#: ZT_VAR_BLK, KV_CHAIN_EN) are NOT re-run here. What is left is the staging/pack axis.
SDPA_KNOBS = [
    ("base", {}),
    ("zt_ncrisc_1", {"ZT_NCRISC_TILES": 1}),
    ("zt_ncrisc_5", {"ZT_NCRISC_TILES": 5}),
    ("gate_pack_off", {"GATE_PACK_THREAD_EN": False}),
    ("xsgate_off", {"SUBEXP_XSGATE": False}),
    ("qk_seed_0", {"QK_SEED_SRCB": 0}),
    ("qk_tilewise_max", {"QK_TILEWISE_MAX": True}),
    ("zin_prefetch_off", {"ZIN_PREFETCH": False}),
    ("k_buf_1", {"K_BUF_OVERRIDE": 1}),
    ("zt_r_8", {"ZT_R_OVERRIDE": 8}),
    ("base_again", {}),
]
#: Stage-skip masks of the same kernel (`TAIL_ABL`): timing and power only, the output is wrong by
#: design. They say which stage of the op spends the joules.
SDPA_ABL = [
    ("base", {}),
    ("no_wo_resid", {"TAIL_ABL": 1}),
    ("no_ag", {"TAIL_ABL": 2}),
    ("no_gate", {"TAIL_ABL": 4}),
    ("no_zio", {"TAIL_ABL": 8}),
    ("no_resid_add", {"TAIL_ABL": 32}),
    ("no_zt_pkts", {"TAIL_ABL": 64}),
    ("no_zt_l1copy", {"TAIL_ABL": 128}),
    ("no_g_read", {"TAIL_ABL": 256}),
    ("base_again", {}),
]
#: T1 arms on the production `auto_l1` + `trimul_t1_hrr` plan. `T1_ABL` is deliberately absent: it
#: turns the auto_l1 plan off (`trimul_tail.py:2529`), so an ABL arm is a different kernel
#: configuration and cannot be compared with the fold's call. `T1_NOG` keeps the plan.
T1_KNOBS = [
    ("base", {}),
    ("ln_blk_2", {"T1_LN_BLK": 2}),
    ("ln_blk_4", {"T1_LN_BLK": 4}),
    ("rb_4", {"T1_RB": 4}),
    ("rb_16", {"T1_RB": 16}),
    ("sbw_2", {"T1_SBW": 2}),
    ("sbw_8", {"T1_SBW": 8}),
    ("psig_nostall", {"T1_PSIG_NOSTALL": True}),
    ("nog", {"T1_NOG": 1}),
    ("base_again", {}),
]


def fid_arms(tt):
    """(name -> ckc rewrite). Changes values by design, so each arm reports rel RMS, not bit-exactness."""
    return {
        "base": lambda c: c,
        "LoFi": lambda c: (tt.MathFidelity.LoFi,) + tuple(c[1:]),
        "HiFi2": lambda c: (tt.MathFidelity.HiFi2,) + tuple(c[1:]),
        "HiFi4": lambda c: (tt.MathFidelity.HiFi4,) + tuple(c[1:]),
        "approx": lambda c: (c[0], True, c[2], c[3]),
        "no_approx": lambda c: (c[0], False, c[2], c[3]),
        "base_again": lambda c: c,
    }


def _sequence(path: Path) -> str:
    for line in path.read_text().splitlines():
        if line.strip().startswith("sequence:"):
            return line.split(":", 1)[1].strip()
    raise SystemExit(f"no sequence in {path}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--op", choices=("sdpa", "t1"), required=True)
    ap.add_argument("--arms", choices=("knobs", "abl", "fid"), default="knobs")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--burn-s", type=float, default=3.0)
    ap.add_argument("--call", type=int, default=3, help="which call of the op to sweep on")
    ap.add_argument("--interleave", action="store_true",
                    help="run base between every pair of arms (the chip heats through a sweep: on the "
                         "same bit-exact config the last base read 8-11 %% more power than the first)")
    ap.add_argument("--only", default="", help="comma-separated arm names to keep (base is always kept)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import torch
    torch.set_grad_enabled(False)
    import ttnn
    from opburn import Sampler, summ
    from tt_bio import esmfold2 as _E
    import tt_bio.tenstorrent as T
    import tt_bio.triatt_sdpa_tail as TS
    import tt_bio.trimul_tail as TT_
    from tt_bio.main import to_batch
    from tt_bio.runtime import umd_index_to_dev_node
    from tt_bio.worker import _WorkerState, _ensure_local_artifacts
    import tt_baseline
    from fold_ab_multi import patch_boltz2_cfg

    MOD = TS if a.op == "sdpa" else TT_
    if a.arms == "fid":
        settings = [(n, {}) for n in fid_arms(ttnn)]
    elif a.op == "sdpa":
        settings = SDPA_ABL if a.arms == "abl" else SDPA_KNOBS
    else:
        if a.arms == "abl":
            raise SystemExit("T1 ABL arms leave the production plan; not offered")
        settings = T1_KNOBS
    if a.only:
        want = set(a.only.split(","))
        settings = [s_ for s_ in settings if s_[0] in want or s_[0].startswith("base")]
    if a.interleave:
        base = settings[0]
        inter = []
        for i, s_ in enumerate(settings):
            if s_[0].startswith("base"):
                continue
            inter += [(f"base#{i}", base[1]), s_]
        settings = inter + [(f"base#{len(settings)}", base[1])]
    KNOBS = sorted({k for _, d in settings for k in d})

    chip = int(os.environ["TT_VISIBLE_DEVICES"])
    node = umd_index_to_dev_node()[chip]
    S = Sampler(node).start()

    tt_baseline.RECYCLING_STEPS, tt_baseline.SAMPLING_STEPS, tt_baseline.DIFFUSION_SAMPLES = 3, 200, 1
    patch_boltz2_cfg(diffusion_trace=True)
    _E.set_progress(lambda *x, **k: None)
    T.get_device(trace="diffusion")
    dev = T.get_device()

    out = dict(chip=chip, node=node, op=a.op, arms=a.arms, B=a.batch, burn_s=a.burn_s,
               limits=dict(power1_max_W=S.pmax),
               git=(ROOT / ".commit").read_text().strip()[:12] if (ROOT / ".commit").exists() else "",
               started=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), rows=[])
    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    def flush():
        out_path.write_text(json.dumps(out, indent=1) + "\n")

    def tensors(v, acc):
        if isinstance(v, ttnn.Tensor):
            acc.append(v)
        elif isinstance(v, (list, tuple)):
            for x in v:
                tensors(x, acc)
        return acc

    def addrs_of(v):
        s = set()
        for t in tensors(v, []):
            try:
                s.add(t.buffer_address())
            except Exception:
                pass
        return s

    def free(v, keep):
        for t in tensors(v, []):
            try:
                if t.is_allocated() and t.buffer_address() not in keep:
                    ttnn.deallocate(t)
            except Exception:
                pass

    orig = TS.sdpa_tail if a.op == "sdpa" else TT_._t1_launches

    def run_once(args, kw):
        """One arm call. Returns the tensors it produced (to digest, then free)."""
        if a.op == "sdpa":
            r = orig(*args, **kw)
            return [] if r is None else [r]
        return list(orig(*args, **kw))

    def sweep(args, kw, base_ckc, ckc_pos):
        saved = {k: getattr(MOD, k) for k in KNOBS}
        keep = addrs_of(list(args)) | addrs_of(list(kw.values()))
        base_host = None
        # `sdpa_tail` may be called in place (z_in is z_out), and then every repeat of the call adds
        # the residual again: the values drift during a burn, so arm-to-arm digests mean nothing.
        # Power and time are still what the burn reads (same as opburn.py).
        inplace = (a.op == "sdpa"
                   and args[6].buffer_address() == args[7].buffer_address())
        out["inplace"] = bool(inplace)
        FID = fid_arms(ttnn)
        for name, knobs in settings:
            arm = name.split("#")[0]
            for k in KNOBS:
                setattr(MOD, k, saved[k])
            for k, v in knobs.items():
                setattr(MOD, k, v)
            row = dict(setting=name, knobs={k: str(v) for k, v in knobs.items()})
            cargs, ckw = list(args), dict(kw)
            if a.arms == "fid":
                ckc = tuple(FID[arm](base_ckc))
                # sdpa_tail takes ckc as a keyword (its callers never pass it); T1 takes it positionally.
                if ckc_pos is None:
                    ckw["ckc"] = ckc
                else:
                    cargs[ckc_pos] = ckc
                row["ckc"] = [str(v) for v in ckc]
            try:
                r = run_once(cargs, ckw)
                ttnn.synchronize_device(dev)
                if not r:
                    row["declined"] = True
                else:
                    h = [] if inplace else [ttnn.to_torch(t).clone() for t in tensors(r, [])]
                    free(r, keep)
                    if inplace:
                        row["digest_na_inplace"] = True
                    elif base_host is None:
                        base_host = h
                        row["bit_exact_vs_base"] = True
                    else:
                        row["bit_exact_vs_base"] = all(
                            p.shape == q.shape and torch.equal(p, q) for p, q in zip(h, base_host))
                        if not row["bit_exact_vs_base"]:
                            row["rel_rms_vs_base"] = [
                                (round(float((p.double() - q.double()).pow(2).mean().sqrt()
                                             / q.double().pow(2).mean().sqrt()), 6)
                                 if p.shape == q.shape else None)
                                for p, q in zip(h, base_host)]
                    del h
                    time.sleep(0.5)
                    n, t0 = 0, time.perf_counter()
                    while time.perf_counter() - t0 < a.burn_s:
                        for _ in range(16):
                            free(run_once(cargs, ckw), keep)
                        n += 16
                        ttnn.synchronize_device(dev)
                    t1 = time.perf_counter()
                    ms = 1e3 * (t1 - t0) / n
                    s = summ(S.window(t0 + 0.5, t1), S.pmax)
                    row.update(calls=n, ms_per_call=round(ms, 4), **s)
                    if s.get("n"):
                        row["mJ_per_call"] = round(s["W_mean"] * ms, 2)
                        npf = CALLS_PER_FOLD[a.op]
                        row["s_per_fold"] = round(ms * npf / 1e3, 4)
                        row["J_per_fold"] = round(s["W_mean"] * ms * npf / 1e3, 2)
                        # clock-normalised cost: what the call would take at 1350 MHz
                        row["ms_at_1350"] = round(ms * s["aiclk_med"] / 1350, 4)
            except Exception as exc:
                row["error"] = f"{type(exc).__name__}: {exc}"[:300]
            print(json.dumps(row), flush=True)
            out["rows"].append(row)
            flush()
        for k in KNOBS:
            setattr(MOD, k, saved[k])

    seen = {"n": 0, "done": False}

    if a.op == "sdpa":
        def wrap(*args, **kw):
            seen["n"] += 1
            if seen["n"] == a.call and not seen["done"]:
                seen["done"] = True
                ckc = kw.get("ckc", args[11] if len(args) > 11 else None)
                if ckc is None:  # the default sdpa_tail resolves itself (LoFi under `triatt_lofi`)
                    from tt_bio.tenstorrent import lever, lofi_allowed
                    ckc = ((ttnn.MathFidelity.LoFi if (lever("triatt_lofi") and lofi_allowed())
                            else ttnn.MathFidelity.HiFi2), True, False, False)
                out["live_ckc"] = [str(v) for v in ckc] if ckc else None
                out["live_shapes"] = [str(t.shape) + " " + str(t.dtype) for t in args[:5]]
                sweep(list(args), kw, ckc, None)
            return orig(*args, **kw)
        TS.sdpa_tail = wrap
    else:
        def wrap(*args, **kw):
            seen["n"] += 1
            if seen["n"] == a.call and not seen["done"]:
                seen["done"] = True
                ckc = tuple(args[6])
                out["live_ckc"] = [str(v) for v in ckc]
                out["live_shapes"] = [str(args[0].shape) + " " + str(args[0].dtype)]
                sweep(list(args), kw, ckc, 6)
            yield from orig(*args, **kw)
        TT_._t1_launches = wrap

    work = Path(tempfile.mkdtemp(prefix="bzg-jburn-"))
    seq = _sequence(FIXTURE)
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
    state.bind_run("bzg-jburn", cfg)
    state.pfn = lambda *x, **k: None
    batches = [to_batch(state.prepare(p, method=None, progress=state.pfn)[0], state.torch_device) for p in paths]
    torch.manual_seed(0)
    with state._maybe_ref_bf16():
        state.model.predict_many(batches)
    if a.op == "sdpa":
        TS.sdpa_tail = orig
    else:
        TT_._t1_launches = orig
    S.stop()
    out["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    out["swept"] = seen["done"]
    flush()

    ok = [r for r in out["rows"] if r.get("mJ_per_call")]
    if ok:
        base = next((r for r in out["rows"] if r["setting"] == "base"), {})
        best_j = min(ok, key=lambda r: r["mJ_per_call"])
        best_t = min(ok, key=lambda r: r["ms_per_call"])
        print(f"base {base.get('ms_per_call')} ms {base.get('mJ_per_call')} mJ @ {base.get('aiclk_med')} MHz | "
              f"min J: {best_j['setting']} {best_j['mJ_per_call']} mJ ({best_j['ms_per_call']} ms) | "
              f"min ms: {best_t['setting']} {best_t['ms_per_call']} ms ({best_t['mJ_per_call']} mJ)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
