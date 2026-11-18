"""Diffusion-loop census for one fold, both arches (row opendde-v2-wc-diffusion).

Loaded into every interpreter by `site/sitecustomize.py`. On the first denoise of the process it times, on that fold's
own conditioning and coordinates, then lets the fold run on:

  sections   diffcost's `split.split`: cond / enc / pool / dit / apb (/ apb_norec) / dec / step, each its own trace,
             device ms per call with AICLK sampled during the replays
  sdpa       the 24 DiT attention cores alone (`_sdpa32` or `_sdpa32_fused` on the captured operands), traced
  eager_dev  `_denoise_device_m` back to back without a trace, one sync at the end: dispatch-bound if > step
  eager_host the shipped host step (`_denoise_multiplicity`: upload, denoise, read back, precondition), per call
  traced_host the `--trace` step (`denoise_traced`: stage, replay, read back), per call; needs a trace region
  variants   WCDIFF_VARIANTS="dit_kl1:+ dit_qbox:-": each lever toggled in-process, apb + sdpa + step re-timed

and per fold the loop wall (first denoise to last, or the whole `rollout_device`) beside 200 x the traced step, so the
host + idle share of the loop is a measurement, not a remainder. Output: one JSON line per record to $SPLIT_OUT.
Needs a device opened with a trace region (Wormhole: run the fold with `--trace`; Blackhole reserves one by default).
"""
import json
import os
import sys
import time

import ttnn

from tt_bio import protenix as P
import tt_bio.tenstorrent as _T

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_here, "..", "diffcost"))
sys.path.insert(0, os.path.join(_here, "..", ".."))
import clocksample  # noqa: E402
import split as S  # noqa: E402  diffcost/split.py: patches rollout_device itself; undone below

P.DiffusionModule.rollout_device = S._orig        # this module owns the hook, not split.py
S._done[0] = True

REPS = int(os.environ.get("SPLIT_REPS", "20"))
OUT = os.environ.get("SPLIT_OUT", "wcdiff.jsonl")
_orig_roll = P.DiffusionModule.rollout_device
_orig_mult = P.DiffusionModule._denoise_multiplicity
_orig_traced = P.DiffusionModule.denoise_traced
_state = {"probed": False, "n": 0, "t0": None, "in": 0.0, "fold": 0, "depth": 0}


def _emit(rec):
    rec = dict(rec, arm=os.environ.get("SPLIT_ARM"), time=time.strftime("%FT%TZ", time.gmtime()))
    with open(OUT, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print("[wcdiff]", json.dumps(rec), flush=True)


def _clocked(name, body, meta, n=REPS):
    """Wall ms per call of `body()` over n calls (body syncs or not as the record says), AICLK during."""
    with clocksample.during(period=0.5) as clk:
        t0 = time.perf_counter()
        for _ in range(n):
            body()
        ttnn.synchronize_device(_T.get_device())
        dt = (time.perf_counter() - t0) / n
    s = clk.summary().get(0, {})
    _emit(dict(meta, section=name, ms=round(dt * 1e3, 3), reps=n, aiclk_min=s.get("min"), aiclk_med=s.get("median"),
               aiclk_max=s.get("max"), aiclk_n=s.get("n")))


def _sdpa_cores(dm, x, cond, meta, tag=""):
    """Capture the operands of the 24 DiT attention cores from one eager step, then time them alone, traced."""
    calls = []
    o32, of = _T._sdpa32, _T._sdpa32_fused

    def grab32(q, k, v, mask, scale):
        calls.append(("s", [ttnn.clone(t) for t in (q, k, v)], mask, scale, {}))
        return o32(q, k, v, mask, scale)

    def grabf(qkv, mask, scale, heads, **kw):
        calls.append(("f", [ttnn.clone(qkv)], mask, scale, dict(kw, heads=heads)))
        return of(qkv, mask, scale, heads, **kw)
    _T._sdpa32, _T._sdpa32_fused = grab32, grabf
    try:
        fou, r = dm._step_inputs(x.float(), _t_hat())
        dm._denoise_device_m(dm._up(r.contiguous()), dm._up(fou.contiguous()), cond, int(x.shape[0]))
    finally:
        _T._sdpa32, _T._sdpa32_fused = o32, of
    if not calls:
        _emit(dict(meta, section="sdpa" + tag, error="no _sdpa32 call in the step"))
        return

    def run():
        y = None
        for kind, ts, mask, scale, kw in calls:
            if y is not None:
                ttnn.deallocate(y)
            y = (o32(*ts, mask, scale) if kind == "s" else
                 of(ts[0], mask, scale, kw["heads"], **{k: v for k, v in kw.items() if k != "heads"}))
        return y
    S._time(dm, "sdpa" + tag, run, dict(meta, sdpa_calls=len(calls), sdpa_kind=calls[0][0],
                                         q_shape=list(calls[0][1][0].shape)))
    for _, ts, *_ in calls:
        for t in ts:
            ttnn.deallocate(t)


def _t_hat():
    import torch
    return torch.tensor([10.0])


def _meta(dm, x, cond):
    return {"M": int(x.shape[0]), "N": int(x.shape[1]), "NT": int(cond["s_inputs"].shape[0]),
            "arch": _T.arch_name(), "dit_dtype": str(dm._dit_dtype), "levers": sorted(_T._LEVERS)}


def probe(dm, x, cond):
    dm._atom_cond(cond)
    if "dit_block_biases" not in cond:
        cond["dit_block_biases"] = dm._dit_block_biases(cond["dit_z"], cond.get("structural_pair_attn_bias"))
    meta = _meta(dm, x, cond)
    M = int(x.shape[0])
    try:
        S.split(dm, x, cond)                                   # sections, traced, appended to SPLIT_OUT
    except Exception as e:  # noqa: BLE001
        _emit(dict(meta, section="split", error=repr(e)))
    _sdpa_cores(dm, x, cond, meta)
    t_hat = _t_hat()
    fou, r = dm._step_inputs(x.float(), t_hat)
    fou_dev, r_dev = dm._up(fou.contiguous()), dm._up(r.contiguous())
    for _ in range(2):
        ttnn.deallocate(dm._denoise_device_m(r_dev, fou_dev, cond, M))
    ttnn.synchronize_device(dm.dev)
    _clocked("eager_dev", lambda: ttnn.deallocate(dm._denoise_device_m(r_dev, fou_dev, cond, M)), meta)
    xs = x.float().contiguous()
    _clocked("eager_host", lambda: _orig_mult(dm, xs, t_hat, cond), meta)
    if _T.trace_region_size() > 0:
        try:
            _clocked("traced_host", lambda: _orig_traced(dm, xs, t_hat, cond), meta)
        except Exception as e:  # noqa: BLE001
            _emit(dict(meta, section="traced_host", error=repr(e)))
        dm._release_trace()
    def step_out():
        y = dm._denoise_device_m(r_dev, fou_dev, cond, M)
        t = ttnn.to_torch(y).double()
        ttnn.deallocate(y)
        return t
    for spec in os.environ.get("WCDIFF_VARIANTS", "").split():
        name, sign = spec.split(":")
        names = set(name.split(","))                          # "dit_rec_k,dit_rec_g:+" toggles both together
        had = _T._LEVERS
        y0 = step_out()
        _T._LEVERS = _T._LEVERS | names if sign == "+" else _T._LEVERS - names   # a frozenset: rebind
        tag = f"[{spec}]"
        try:
            _sdpa_cores(dm, x, cond, dict(meta, variant=spec), tag)
            S._time(dm, "step" + tag, lambda: dm._denoise_device_m(r_dev, fou_dev, cond, M), dict(meta, variant=spec))
            y1 = step_out()                                    # the lever's step output against the shipped one
            _emit(dict(meta, section="variant_diff" + tag, equal=bool((y0 == y1).all()),
                       max_abs=float((y0 - y1).abs().max()), rms=float((y0 - y1).pow(2).mean().sqrt())))
        except Exception as e:  # noqa: BLE001
            _emit(dict(meta, section="variant" + tag, error=repr(e)))
        finally:
            _T._LEVERS = had
    ttnn.synchronize_device(dm.dev)


def _once(dm, x, cond):
    if _state["probed"] or os.environ.get("WCDIFF_PROBE") == "0":
        return
    _state["probed"] = True
    _state["depth"] += 1
    try:
        probe(dm, x, cond)
    except Exception as e:  # noqa: BLE001  a failed probe says so and the fold runs on
        import traceback
        traceback.print_exc()
        _emit({"section": "probe", "error": repr(e)})
    _state["depth"] -= 1
    if os.environ.get("SPLIT_EXIT"):
        os._exit(0)


def _loop_tick(t_in):
    """Per-call bookkeeping of the host loop: one fold is 200 denoise calls."""
    st = _state
    if st["t0"] is None:
        st["t0"] = time.perf_counter() - t_in
    st["n"] += 1
    st["in"] += t_in
    steps = int(os.environ.get("WCDIFF_STEPS", "200"))
    if st["n"] == steps:
        wall = time.perf_counter() - st["t0"]
        _emit({"section": "fold_loop", "fold": st["fold"], "steps": steps, "loop_s": round(wall, 3),
               "in_denoise_s": round(st["in"], 3), "host_between_s": round(wall - st["in"], 3)})
        st.update(n=0, t0=None, fold=st["fold"] + 1, **{"in": 0.0})


def _ticked(orig):
    """One loop tick per outermost denoise: denoise_traced falls back to denoise -> _denoise_multiplicity."""
    def f(self, x_noisy, t_hat, cond):
        if _state["depth"]:
            return orig(self, x_noisy, t_hat, cond)
        _once(self, x_noisy, cond)
        _state["depth"] += 1
        t = time.perf_counter()
        try:
            y = orig(self, x_noisy, t_hat, cond)
        finally:
            _state["depth"] -= 1
        _loop_tick(time.perf_counter() - t)
        return y
    return f


def _roll(self, x, cond, n_step, draw, progress_fn=None):
    _once(self, x, cond)
    t = time.perf_counter()
    y = _orig_roll(self, x, cond, n_step, draw, progress_fn)
    _emit({"section": "fold_loop", "fold": _state["fold"], "steps": n_step, "loop_s": round(time.perf_counter() - t, 3),
           "path": "rollout_device"})
    _state["fold"] += 1
    return y


P.DiffusionModule._denoise_multiplicity = _ticked(_orig_mult)
P.DiffusionModule.denoise_traced = _ticked(_orig_traced)
P.DiffusionModule.rollout_device = _roll
