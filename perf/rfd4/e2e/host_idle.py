"""How long the card waits on the host inside one RFD4 design, measured without stopping the card.

    TT_VISIBLE_DEVICES=<card> python perf/rfd4/e2e/host_idle.py --spec <spec.yaml> --weights <bundle> \
        --out <dir> [--designs 4] [--seed 1010] [--batch 16 --lane-width 1] [--sync] [--tag x]

`host_split.py` syncs around every trunk call, which serialises work the shipped path overlaps (the next
step's conditioning runs behind the trunk), so its host seconds are an upper bound on what the card waits
for. This one only reads the clock. Per step it stamps

    collect returns (the card has just finished)  ->  the trunk's first op is dispatched

and splits that gap by who spends it: heads, the sampler update, the step's features and bins, the pads
and uploads, the pair build's dispatch. The card is idle through that gap except for the pair build
itself, which is device work; `--sync` (a separate, slower design) puts a sync after the pair build and
after the trunk so those two device times can be read, and its wall is not a measurement.

`--batch N [--lane-width L]` times what a gate cell times (`perf/rfd4/fair/run.py`): N designs of one
input in lanes of L, per-design seeds, with the featurisation and the CIF writes in the row. With more
than one lane the host tail of a step runs behind the next lane's trunk, so only the stamps that do not
depend on the order survive: lead, gap, launch, tail, decode. Every row also times the CIF write, which
the gate window and a JapanFold lease both contain.

Every row carries the AICLK and board watts sampled inside `engine.design` only (min, median, max), the host
load and the design's digest.
"""
import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tt_bio.main import ensure_p300_mesh_descriptor

ensure_p300_mesh_descriptor()

import clocksample  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=1010)
    ap.add_argument("--designs", type=int, default=4, help="the first compiles")
    ap.add_argument("--sync", action="store_true", help="one more design with syncs, for the device times")
    ap.add_argument("--keep-ab", type=int, default=0, metavar="ROUNDS",
                    help="after the warm designs, ROUNDS of [rebuilt, prime, kept]: the pair constant built for "
                         "every design (KEEP_BYTES 0), then twice with keeping on, the second of which reuses it")
    ap.add_argument("--batch", type=int, default=1, help="designs a call, per-design seeds when over 1")
    ap.add_argument("--lane-width", type=int, help="designs a trunk call; default the whole batch")
    ap.add_argument("--reseed", action="store_true",
                    help="every design on its own seed, featurized again, as a gate batch and a served design are; "
                         "a --keep-ab round is then [rebuilt on s, prime on s + 1, kept on s], so the kept design "
                         "reuses another seed's constant and its digest is the rebuilt one's")
    ap.add_argument("--threads-ab", default="", metavar="N,N,...",
                    help="after everything else, two rounds of one design at each torch thread count (the constant "
                         "kept): the step's host work is many small ops, and a served worker gets cores // chips")
    ap.add_argument("--ab", nargs=2, action="append", default=[], metavar=("ARM", "ROUNDS"),
                    help="after the warm designs, one design that compiles the off arm, then ROUNDS of "
                         "[ARM_off, ARM_on] on the one build. choist: tok_choist's wide conditioning (build "
                         "with TT_BIO_LEVERS=+tok_choist). carry: trunk.CARRY_LOW. recycle: the one-program pair "
                         "recycle (build with TT_BIO_LEVERS=+pair_recycle). gather: this tree's pair_build "
                         "kernels against --old-kernels")
    ap.add_argument("--old-kernels", type=Path, help="another tree's tt_bio/kernels/pair_build, the gather arm's off")
    ap.add_argument("--double", nargs="+", default=[], metavar="SITE",
                    help="one design per trunk site with that site run twice (site_cost.py's doubler, inside the "
                         "engine): design_s minus the double_none design is what the site costs a design")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()

    import torch
    import ttnn
    from tt_bio import rfd4, runtime, tenstorrent
    from tt_bio.rfd4 import engine as E, network as N, pair as P, trunk as T

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "idle.jsonl", "a")
    designs = rfd4.prepare_examples(a.spec, out / "inputs")
    t0 = time.perf_counter()
    features, atom_array = rfd4.featurize(designs[0].cif, seed=a.seed)
    t_feat = time.perf_counter() - t0
    engine = E.DesignEngine(a.weights, recipe="thinking_medium")
    dev = engine._device
    lane = min(a.batch, a.lane_width or a.batch)
    one_lane = lane == a.batch  # the heads / update / prepare split needs the steps in order
    if a.batch > 1:
        engine.max_parallel_samples = lane

    acc = defaultdict(float)
    by_depth = defaultdict(list)
    mark = {"collect": None, "sync": False}
    now = time.perf_counter

    def timed(name, fn, after=None):
        def wrapper(*args, **kwargs):
            t = now()
            r = fn(*args, **kwargs)
            acc[name] += now() - t
            if after:
                after()
            return r
        return wrapper

    def synced(name):
        def after():
            if mark["sync"]:
                t = now()
                ttnn.synchronize_device(dev)
                acc[name] += now() - t
        return after

    g = engine.glue
    g.heads = timed("heads_s", g.heads)
    g.conditioning = timed("cond_s", g.conditioning)
    if g.seq_split is not None:
        g.seq_split.s_init = timed("init_s", g.seq_split.s_init)
        g.seq_split.constant = timed("seq_constant_s", g.seq_split.constant)
    if g.pair_split is not None:
        g.pair_split.inputs = timed("bins_s", g.pair_split.inputs)
        g.pair_split.constant = timed("pair_constant_s", g.pair_split.constant)
        g.pair_split.modulation = timed("pair_mod_s", g.pair_split.modulation)
    if engine.pair is not None:
        engine.pair._constant = timed("pair_constant_upload_s", engine.pair._constant)
        build = type(engine.pair).__call__
        P.PairOnCard.__call__ = timed("pair_build_host_s", lambda self, *x, **k: build(self, *x, **k),
                                      after=synced("pair_build_device_s"))
    up = tenstorrent.upload
    T.upload = timed("upload_s", up)
    masks_for = engine.trunk.masks_for
    engine.trunk.masks_for = timed("masks_s", masks_for)
    call = T.Trunk.__call__

    def trunk_call(self, *x, **k):
        t = now()
        if mark.get("launch") is not None:
            acc["g4_launch_s"] += t - mark["launch"]  # pads, uploads, the pair build's dispatch
            mark["launch"] = None
        if mark["collect"] is not None:
            acc["gap_s"] += t - mark["collect"]  # card finished the last step -> this step's trunk starts
            acc["gaps"] += 1
        else:
            acc["lead_s"] += t - mark["start"]  # design start -> first trunk op
        r = call(self, *x, **k)
        acc["trunk_dispatch_s"] += now() - t
        synced("trunk_device_s")()
        if mark["sync"]:   # the synced design also splits the trunk's seconds by the call's recycle depth
            by_depth[len(x[2])].append(round(now() - t, 4))
        return r

    T.Trunk.__call__ = trunk_call
    card_launch = E._CardTrunk.launch

    def stamped_launch(self, *x, **k):
        mark["launch"] = now()
        return card_launch(self, *x, **k)

    E._CardTrunk.launch = stamped_launch
    collect = engine.trunk.collect

    def trunk_collect(pending, *x, **k):   # main's collect also takes the step's readout plan
        t = now()
        r = collect(pending, *x, **k)
        mark["collect"] = now()
        acc["collect_wait_s"] += mark["collect"] - t
        return r

    engine.trunk.collect = trunk_collect
    decode = engine.decode

    def timed_decode(*x, **k):
        t = now()
        acc["tail_s"] += t - mark["collect"]  # last collect -> decode starts (heads, last update)
        r = decode(*x, **k)
        acc["decode_s"] += now() - t
        return r

    engine.decode = timed_decode
    # The gap, split into disjoint pieces by stamping the boundaries rather than nesting timers:
    # collect returns -> heads -> the sampler's update -> the next step's host prepare -> its uploads
    # and the pair build -> the trunk's first op.
    net_prepare, net_complete = N.FlowNetwork.prepare, N.FlowNetwork.complete
    fused_calls = {}
    try:   # a tt_bio from before the lever (main's, for the lever-off digest) has no such module
        from tt_bio import pair_recycle as PR
    except ImportError:
        PR = None
    if PR is not None:
        fused_op = PR.pair_recycle

        def counted(*args, **kw):   # a design's fused recycles: 0 means the lever did not serve it
            fused_calls["n"] = fused_calls.get("n", 0) + 1
            return fused_op(*args, **kw)
        PR.pair_recycle = counted

    def stamped_complete(self, collected):
        r = net_complete(self, collected)
        t = now()
        if one_lane and mark["collect"] is not None:
            acc["g1_heads_s"] += t - mark["collect"]
        mark["complete"] = t
        return r

    def stamped_prepare(self, *x, **k):
        t = now()
        if one_lane and mark.get("complete") is not None:
            acc["g2_update_s"] += t - mark["complete"]
        mark["complete"] = None
        r = net_prepare(self, *x, **k)
        if one_lane:
            acc["g3_prepare_s"] += now() - t
        return r

    N.FlowNetwork.prepare = stamped_prepare
    N.FlowNetwork.complete = stamped_complete

    def one(i, kind, sync=False, keep=None, seed=None):
        nonlocal features, atom_array, t_feat
        seed = a.seed if seed is None else seed
        if a.reseed:
            t = now()
            features, atom_array = rfd4.featurize(designs[0].cif, seed=seed)
            t_feat = now() - t
        if keep is not None:  # the pair constant: rebuilt for this design, or kept from the last one
            split = type(g.pair_split)
            split.KEEP_BYTES = keep_bytes if keep else 0
            if not keep:
                g.pair_split._kept = None
                engine.pair.release()
        acc.clear()
        by_depth.clear()
        mark.update(collect=None, complete=None, launch=None, sync=sync)
        load0 = os.getloadavg()[0]
        with clocksample.during(period=1.0) as clk:
            mark["start"] = t0 = now()
            output = engine.design(features, num_designs=a.batch, nsteps=engine.spec.nsteps, seed=seed,
                                   rng="upstream" if a.batch == 1 else "per_design")
            t_design = now() - t0
        rfd4.write_designs(output, features, atom_array,  # outside the sampler: the clock is the burst's
                           [out / "cif" / f"{kind}{i}_d{k}.cif" for k in range(a.batch)])
        t_write = now() - t0 - t_design
        for f in (out / "cif").glob("*.cif"):  # the writer never overwrites; the next design reuses the names
            f.unlink()
        summ = clk.summary()
        mhz = (summ.get(0) or summ.get("0") or next(iter(summ.values()), {}) or {}).get("median") if summ else None
        watts = sorted(next(iter(clk.power.values()), []))
        rec = {"kind": kind, "i": i, "tag": a.tag, "size": int(features["padding_mask"].shape[-1]),
               "batch": a.batch, "lane_width": lane, "design_s": round(t_design, 3), "write_s": round(t_write, 3),
               **{k: round(v, 4) for k, v in sorted(acc.items())},
               "seed": seed, "digest": output.digest(), "featurize_s": round(t_feat, 3),
               "pair_recycle_calls": fused_calls.pop("n", 0),
               **({"trunk_call_s_by_depth": {d: [len(v), round(sum(v) / len(v), 4)] for d, v in sorted(by_depth.items())}}
                  if by_depth else {}),
               # what the design ran on: the pool, under the engine's cap where this tt_bio has one
               "threads": min(torch.get_num_threads(), getattr(E, "HOST_THREADS", 1 << 30) if runtime.SERIAL_HOST else 1 << 30),
               "aiclk_mhz": mhz, "aiclk": summ,
               "watts": {"median": watts[len(watts) // 2], "max": watts[-1]} if watts else None,
               "clock_artifact": clocksample.is_clock_artifact(mhz),
               "load1": round(load0, 2), "load1_end": round(os.getloadavg()[0], 2), "nproc": os.cpu_count(),
               "card": os.environ.get("TT_VISIBLE_DEVICES"),
               "levers": os.environ.get("TT_BIO_LEVERS", ""),
               "t": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(json.dumps({k: v for k, v in rec.items() if k != "aiclk"}), flush=True)

    keep_bytes = getattr(type(g.pair_split), "KEEP_BYTES", 0) if g.pair_split is not None else 0
    step = 1 if a.reseed else 0
    for i in range(a.designs):
        one(i, "compile" if i == 0 else "warm", seed=a.seed + step * i)
    for r in range(a.keep_ab):
        s = a.seed + step * (a.designs + 2 * r)
        one(r, "rebuilt", keep=False, seed=s)
        one(r, "prime", keep=True, seed=s + step)
        one(r, "kept", keep=True, seed=s)
    counts = [int(n) for n in a.threads_ab.split(",") if n]
    if counts:
        runtime.SERIAL_HOST = False  # the engine's own cap off, so each arm runs at its count
    for r in range(2):
        for n in counts if r == 0 else reversed(counts):  # there and back, so a drifting host load cancels
            torch.set_num_threads(n)
            one(r, f"threads{n}", seed=a.seed)
    # One build holds both arms of each lever: off is main's path, bit for bit.
    stacked = getattr(engine.trunk, "choist", None)  # main has no tok_choist
    fused = getattr(engine.trunk, "z_fused", None)   # pair_recycle's folded weight
    from tt_bio import pair_build as PB
    new_kernels = PB.KERNEL_DIR
    arms = {"choist": lambda on: setattr(engine.trunk, "choist", stacked if on else None),
            "carry": lambda on: setattr(T, "CARRY_LOW", on),
            "recycle": lambda on: setattr(engine.trunk, "z_fused", fused if on else None),
            "gather": lambda on: (setattr(PB, "KERNEL_DIR", new_kernels if on else a.old_kernels), PB._CACHE.clear())}
    for name, rounds in a.ab:
        assert name != "choist" or stacked is not None, "build with TT_BIO_LEVERS=+tok_choist"
        assert name != "recycle" or fused is not None, "build with TT_BIO_LEVERS=+pair_recycle"
        assert name != "gather" or a.old_kernels.is_dir(), "--old-kernels"
        arms[name](False)
        one(0, f"{name}_off_compile")
        for r in range(int(rounds)):
            for on in (False, True):
                arms[name](on)
                one(r, f"{name}_{'on' if on else 'off'}")
    if a.double:
        import site_cost as SC
        d = SC.Doubler()
        SC.install(d, T, tenstorrent)
        for site in ["none"] + a.double:   # none: the doubler installed, no site doubled
            d.target = None if site == "none" else site
            one(0, f"double_{site}")
        d.target = None
        d.restore()
    if a.sync:
        one(0, "synced", sync=True)


if __name__ == "__main__":
    main()
