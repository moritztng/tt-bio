#!/usr/bin/env python3
"""What each site of one RFD4 trunk call costs the card, measured without a sync inside the call.

    TT_VISIBLE_DEVICES=<chip> PYTHONPATH=<tree> python perf/rfd4/e2e/site_cost.py \\
        --weights <rfd4 bundle> --n 352 --real 336 --batch 4 --out <dir>/site_cost.json

`perf/rfd4/spdm/opcensus.py` syncs around every op, so each of the ~4,000 small token ops is charged a
round trip it never pays in a design, and the token track reads as an upper bound. Here the call runs as it
ships (one sync before, one after) and one site at a time is run TWICE: its second run queues behind the
first exactly as the site queues in a design, so the wall the call gains is what the site costs there,
whichever bound it sits on. Beside that, a clock stamp around each site (no sync) gives the host seconds
spent dispatching it. A site whose gain equals its dispatch stamp is waiting on the host (the card idles
between its programs); a site whose gain is larger is device work.

Sites are disjoint and cover the call except its leftover (the pass's rms0(cond), the entry clones, the
exit masks), reported as `leftover_ms` = wall - sum of gains. Ops inside the token sites are measured the
same way (`ops`), each op kind doubled on its own.

A doubled site computes the same values twice and frees the first result; a site that frees one of its
inputs has those frees held until its second run has made its own.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from tt_bio.main import ensure_p300_mesh_descriptor  # noqa: E402

ensure_p300_mesh_descriptor()

import torch  # noqa: E402
import ttnn  # noqa: E402

#: token-track ops doubled one kind at a time, only while a token site runs
TOKEN_OPS = ("linear", "rms_norm", "multiply", "add", "typecast", "concat")
TOKEN_SITES = ("attn_adaln", "attn", "attn_scale", "transition_adaln", "transition", "transition_scale")


def tensors(obj, out=None):
    out = [] if out is None else out
    if isinstance(obj, ttnn.Tensor):
        out.append(obj)
    elif isinstance(obj, (list, tuple)):
        for o in obj:
            tensors(o, out)
    elif isinstance(obj, dict):
        tensors(list(obj.values()), out)
    return out


#: the adaptive norm and scale run in both sublayers: (norm, scale) site names by sublayer
SUBLAYER = {"attn": ("attn_adaln", "attn_scale"), "transition": ("transition_adaln", "transition_scale")}


class Doubler:
    """Stamps every site and doubles the one named by `target`."""

    def __init__(self):
        self.target, self.site, self.sub, self.orig = None, None, None, []
        self.stamp = defaultdict(float)
        self.calls = defaultdict(int)
        self.free = ttnn.deallocate

    def _drop(self, result, keep):
        kept = {id(t) for t in keep}
        for t in {id(t): t for t in tensors(result)}.values():
            if id(t) not in kept and t.is_allocated():
                self.free(t)

    def site_fn(self, key, fn, frees_inputs=False, after_first=None):
        d = self

        def w(*args, **kwargs):
            if d.site is not None:   # nested under another site: that site owns the time
                return fn(*args, **kwargs)
            d.site = key
            t = time.perf_counter()
            try:
                if d.target == key:
                    given = tensors(args) + tensors(kwargs)
                    held = []
                    if frees_inputs:
                        ttnn.deallocate = held.append
                    try:
                        first = fn(*args, **kwargs)
                    finally:
                        ttnn.deallocate = d.free
                    if after_first:
                        after_first(args[0])
                    d._drop(first, given)
                    out = fn(*args, **kwargs)
                    d._drop(held, tensors(out))
                    return out
                return fn(*args, **kwargs)
            finally:
                d.stamp[key] += time.perf_counter() - t
                d.calls[key] += 1
                d.site = None

        return w

    def op_fn(self, name, fn):
        d = self

        def w(*args, **kwargs):
            if d.site not in TOKEN_SITES:
                return fn(*args, **kwargs)
            d.calls["op:" + name] += 1
            if d.target == "op:" + name:
                d._drop(fn(*args, **kwargs), tensors(args) + tensors(kwargs))
            return fn(*args, **kwargs)

        return w

    def patch(self, holder, name, new):
        self.orig.append((holder, name, holder.__dict__.get(name, getattr(holder, name))))
        setattr(holder, name, new)

    def restore(self):
        for holder, name, fn in reversed(self.orig):
            setattr(holder, name, fn)
        self.orig.clear()


def install(d, TR, T):
    def drop_made(pu):   # the first run's `pair_bias_fuse` biases, which only the second run's are read from
        d._drop(getattr(pu, "biases", None), ())
        pu.biases = None

    site = d.site_fn

    def by_sublayer(fn, idx):   # the adaptive norm and scale run in both sublayers
        per = {sub: site(names[idx], fn) for sub, names in SUBLAYER.items()}
        return lambda self, *x, **k: per[d.sub](self, *x, **k)

    for sub, cls in (("attn", TR.AttnADALN), ("transition", TR.TransitionADALN)):
        def tagged(self, *x, _inner=cls.__call__, _sub=sub, **k):
            d.sub = _sub
            return _inner(self, *x, **k)

        d.patch(cls, "__call__", tagged)
    d.patch(TR.PairUpdate, "run", site("pair_update", TR.PairUpdate.run, after_first=drop_made))
    d.patch(TR.AdaptiveNorm, "__call__", by_sublayer(TR.AdaptiveNorm.__call__, 0))
    d.patch(TR.PairBiasAttention, "__call__", site("attn", TR.PairBiasAttention.__call__))
    d.patch(TR.Transition, "__call__", site("transition", TR.Transition.__call__))
    d.patch(TR.AdaptiveScale, "__call__", by_sublayer(TR.AdaptiveScale.__call__, 1))
    d.patch(TR.Trunk, "_group_biases", site("bias_read", TR.Trunk._group_biases))
    d.patch(TR.Trunk, "_masked", staticmethod(site("bias_mask", TR.Trunk._masked, frees_inputs=True)))
    d.patch(TR.Trunk, "_recycle", site("recycle", TR.Trunk._recycle))
    d.patch(TR, "_residual", site("token_residual", TR._residual, frees_inputs=True))
    d.patch(TR, "fused_sdpa", d.op_fn("sdpa", TR.fused_sdpa))
    d.patch(T.Module, "_merge_heads", d.op_fn("merge_heads", T.Module._merge_heads))
    for name in TOKEN_OPS:
        d.patch(ttnn, name, d.op_fn(name, getattr(ttnn, name)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=352)
    ap.add_argument("--real", type=int, default=336)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--depth", type=int, default=3, help="recycles in the call (thinking_medium runs 1..6)")
    ap.add_argument("--reps", type=int, default=3, help="paired (plain, doubled) calls a site")
    ap.add_argument("--walls-only", action="store_true", help="the call's wall at this depth, no site doubled")
    a = ap.parse_args()

    from tt_bio import tenstorrent as T
    from tt_bio.rfd4 import network as N
    from tt_bio.rfd4 import trunk as TR

    dev = T.get_device(trace=None)
    state, config = N.load_checkpoint(a.weights)
    cfg = config["nn"]
    trunk = TR.Trunk(T.WeightScope({k: v.float() for k, v in N._sub(state, "nn.").items()}),
                     TR.compute_kernel_config(), nlayers=cfg["nlayers"], n_heads=cfg["nheads"],
                     every_n=cfg["update_pair_repr_every_n"], residual_dtype=ttnn.float32)
    n, b = a.n, a.batch
    g = torch.Generator().manual_seed(0)
    s0 = torch.randn(b, n, cfg["token_dim"], generator=g)
    z0 = torch.randn(b, n, n, cfg["pair_repr_dim"], generator=g)
    c0 = [torch.randn(b, n, cfg["dim_cond"], generator=g) for _ in range(a.depth)]
    mask = torch.ones(b, n)
    mask[:, a.real:] = 0

    def up(t, dt):
        return ttnn.from_torch(t.contiguous(), dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev)

    masks = TR.trunk_masks(mask, dev, residual_dtype=ttnn.float32)
    s, z = up(s0, ttnn.float32), up(z0, trunk.pair_dtype(masks))
    conds = [up(c, ttnn.bfloat16) for c in c0]

    d = Doubler()
    install(d, TR, T)

    def call(target=None):
        d.target = target
        d.stamp.clear()
        d.calls.clear()
        ttnn.synchronize_device(dev)
        t = time.perf_counter()
        so, zo = trunk(s, z, conds, masks)
        t_disp = time.perf_counter() - t
        ttnn.synchronize_device(dev)
        ms = 1e3 * (time.perf_counter() - t)
        ttnn.deallocate(so)
        ttnn.deallocate(zo)
        d.target = None
        return ms, 1e3 * t_disp

    for _ in range(2):
        call()
    walls, disp = zip(*(call() for _ in range(5)))
    stamps = {k: 1e3 * v for k, v in d.stamp.items()}
    calls = dict(d.calls)
    wall = statistics.median(walls)

    def gain(target):
        call(target)   # the doubled call's first run may compile nothing new, but it does allocate
        diffs = []
        for _ in range(a.reps):
            base, _ = call()
            dbl, _ = call(target)
            diffs.append(dbl - base)
        return round(statistics.median(diffs), 3), [round(x, 3) for x in diffs]

    sites, failed = {}, {}
    order = ["pair_update", "attn_adaln", "attn", "attn_scale", "transition_adaln", "transition", "transition_scale",
             "token_residual", "bias_read", "bias_mask", "recycle"]
    for key in order:
        if a.walls_only or not calls.get(key):
            continue
        try:
            med, diffs = gain(key)
        except Exception as exc:  # noqa: BLE001 -- a doubled pair block can refuse DRAM; the row says so
            failed[key] = repr(exc)[:300]
            d.site, d.target, ttnn.deallocate = None, None, d.free
            continue
        sites[key] = {"calls": calls[key], "gain_ms": med, "gains": diffs,
                      "dispatch_ms": round(stamps.get(key, 0.0), 3),
                      "gain_us_a_call": round(1e3 * med / calls[key], 1)}
    ops = {}
    for name in ("linear", "rms_norm", "multiply", "add", "typecast", "concat", "sdpa", "merge_heads"):
        key = "op:" + name
        if a.walls_only or not calls.get(key):
            continue
        try:
            med, diffs = gain(key)
        except Exception as exc:  # noqa: BLE001
            failed[key] = repr(exc)[:300]
            d.site, d.target, ttnn.deallocate = None, None, d.free
            continue
        ops[name] = {"calls": calls[key], "gain_ms": med, "gains": diffs,
                     "gain_us_a_call": round(1e3 * med / calls[key], 1)}
    wall_end = statistics.median(call()[0] for _ in range(3))
    d.restore()

    total = sum(v["gain_ms"] for v in sites.values())
    token = sum(v["gain_ms"] for k, v in sites.items() if k != "pair_update")
    per_design = 60.0 / b / 1e3   # a depth-3 call x 60 = the 180 passes of a design, shared by the batch
    out = {"n": n, "real": a.real, "batch": b, "depth": a.depth, "levers": sorted(getattr(trunk, "_levers", ())),
           "wall_ms": round(wall, 3), "walls": [round(x, 3) for x in walls], "wall_ms_end": round(wall_end, 3),
           "dispatch_ms": round(statistics.median(disp), 3),
           "sites": sites, "ops_in_token_sites": ops, "failed": failed,
           "sum_gain_ms": round(total, 3), "leftover_ms": round(wall - total, 3),
           "leftover_pct": round(100 * (wall - total) / wall, 2),
           "outside_pair_ms": round(wall - sites.get("pair_update", {}).get("gain_ms", float("nan")), 3),
           "token_sites_ms": round(token, 3),
           "s_a_design": {"call": round(wall * per_design, 3),
                          **{k: round(v["gain_ms"] * per_design, 3) for k, v in sites.items()}},
           "load1": round(os.getloadavg()[0], 2), "nproc": os.cpu_count(),
           "card": os.environ.get("TT_VISIBLE_DEVICES"),
           "t": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k not in ("levers",)}, indent=1))


if __name__ == "__main__":
    main()
