"""BXF-RFD4: what packing and `heads_on_card` do to the tt-bio.com RFD4 page cell.

The gapboard page cell (`perf/bmk/design_cell.py --model rfd4`) designs one design a call with
`heads_on_card` off, so it prices the unbatched path, while RFN's measured Blackhole wins came
from packing designs into one trunk call and from moving the heads onto the card. This harness
prices both ON the page fixture, in whole designs, through the same `rfd4.design()` call the page
cell times, with the legs' order reversed on odd reps so clock or host drift lands on both arms.

    TT_VISIBLE_DEVICES=0 TT_BIO_LEASE_CARDS=0 TT_BIO_LEASE_HOLDER=worker:bxf-rfd4 \
        python3 perf/bxf/rfd4_pack.py --out artifacts/bxf-rfd4/pack1/result.json --reps 8

Every leg produces the same `--designs` designs of the same run (`first_index` / `total_designs`,
`rng="per_design"`), so design i draws the noise of index i in every leg and the coordinates can
be compared design by design. Each leg records the AICLK sampled DURING it, board watts, host
load, the trunk passes the card counted (equal per design across legs, or a leg did less of the
model's own work) and the per-design deviation in Angstrom against the page leg of the same rep.
"""
import argparse
import hashlib
import json
import os
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))   # perf/, for clocksample
sys.path.insert(0, str(HERE.parents[2]))   # the tree under test

import clocksample  # noqa: E402

#: The page fixture and the page protocol: PD-L1 crop, 336 tokens, shipped defaults, seed 42.
SPEC = "perf/dsfix/fixtures/rfd4_S336.yaml"
SEED = 42

#: tag -> (designs a `design()` call, heads on the card). `page` is the cell as the gapboard runs it.
#: `b4` is one trunk batch (`auto_width(336) = 4`). `b8` and `b16` ask one call for more designs than a
#: batch holds, which is how the engine turns them into LANES: `design()` splits them into
#: `auto_width`-wide trajectories and `sampler.run_lanes` runs one lane's host work while another
#: lane's trunk call is on the card. `b16` is the fleet's own job cap at this size
#: (`job_batch(336)[1] == 4 * auto_width`). The lane packs leave `heads_on_card` off: the lane driver
#: keeps the heads on the host by construction, and pass 2 priced the card heads at nothing anyway.
PACKS = {"page": (1, False), "pageh": (1, True), "b4": (4, False), "b4h": (4, True),
         "b8": (8, False), "b16": (16, False)}

#: Levers `--ab-lever` cannot flip, because the trunk reads them when it is BUILT (the pair stream's
#: stored dtype, the recycle program, the bias form, the trace capture), not when it is called. An A/B
#: on one of these needs two processes with TT_BIO_LEVERS, not one with two legs.
BUILD_TIME_LEVERS = frozenset({"pair_bfp8z", "pair_bf16z", "pair_recycle", "pair_bias_rms", "trunk_trace"})


def cif_digest(p):
    """sha256 of a CIF without its `_entry.time` stamp (RFD4's writer stamps the wall clock)."""
    body = b"".join(l for l in Path(p).read_bytes().splitlines(True) if not l.startswith(b"_entry.time"))
    return hashlib.sha256(body).hexdigest()[:16]


#: The atoms every residue has whatever its type is. RFD4 designs the sequence with the backbone, so
#: these are the only atoms two legs are guaranteed to share.
BACKBONE = ("N", "CA", "C", "O")


def residues(path):
    """{(chain, residue number): (residue name, {atom name: (x, y, z)})} of one design."""
    import gemmi
    st = gemmi.read_structure(str(path))
    return {(ch.name, r.seqid.num): (r.name, {at.name: (at.pos.x, at.pos.y, at.pos.z) for at in r})
            for ch in st[0] for r in ch}


def deviation(path, ref_path):
    """Backbone deviation of `path` against `ref_path`, in Angstrom, plus the sequence identity.

    RFD4 designs the sequence as well as the backbone, so two legs that differ numerically place
    different residue types at the same position, and their side chains then carry different atom
    names. Pass 1 of this harness zipped all atoms in file order and read EVERY leg as incomparable
    for that reason alone: at 336 tokens the designed chain was SER-1 in the b1 leg and MET-1 in the
    b4 leg, which shifts every key after it. What the model is graded on is the backbone, which
    exists whatever the residue is: match N/CA/C/O by (chain, residue number) and report how much of
    the sequence survived beside it.
    """
    import numpy as np
    a, b = residues(path), residues(ref_path)
    shared = [k for k in a if k in b]
    pairs = [(n, a[k][1][n], b[k][1][n]) for k in shared for n in BACKBONE
             if n in a[k][1] and n in b[k][1]]
    if not pairs:
        return {"comparable": False}
    names = [n for n, _, _ in pairs]
    d = np.array([x for _, x, _ in pairs], dtype=float) - np.array([y for _, _, y in pairs], dtype=float)
    ca = np.array([n == "CA" for n in names])
    return {"comparable": True,
            "n_res": len(shared),
            "n_res_missing": len(b) - len(shared),
            "seq_identity": round(sum(a[k][0] == b[k][0] for k in shared) / len(shared), 4),
            "max_abs_A": round(float(np.abs(d).max()), 5),
            "rmsd_A": round(float(np.sqrt((d ** 2).sum(1).mean())), 5),
            "ca_rmsd_A": round(float(np.sqrt((d[ca] ** 2).sum(1).mean())), 5) if ca.any() else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--designs", type=int, default=4, help="designs a leg, the same designs in every leg")
    ap.add_argument("--reps", type=int, default=8)
    ap.add_argument("--legs", default=",".join(PACKS))
    ap.add_argument("--ab-lever", default=None,
                    help="one lever (or a comma-separated stack) A/B'd against the default set at --pack")
    ap.add_argument("--pack", default="page", choices=sorted(PACKS),
                    help="the packing every arm of an --ab-lever or --lever-legs run uses")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the legs this invocation would run and exit, before any device is opened")
    ap.add_argument("--width-legs", default=None,
                    help="one leg per sample width (comma-separated, `auto` allowed), every leg handing all "
                         "--designs designs to ONE design() call so the engine chooses lanes. `auto` is "
                         "engine.auto_width, which prices T1 at the fixed 1 GiB _TRIMUL_INPROJ_FUSED_BYTES "
                         "while _t1_in itself gates on _t1_cap (max(1 GiB, DRAM/3)), so a wider width may "
                         "still keep the fused route. Each leg records whether it did.")
    ap.add_argument("--width", type=int, default=None,
                    help="force the sample width (engine.max_parallel_samples) on every leg of a "
                         "--legs / --lever-legs / --ab-lever run, so a lever is screened at the width "
                         "measured fastest instead of at engine.auto_width's. --width-legs carries a "
                         "width per leg and ignores it.")
    ap.add_argument("--lever-legs", default=None,
                    help="screen several levers in ONE process at --pack: legs separated by ;, a stack "
                         "inside a leg by , . Leg 0 is the default set. One engine build and one "
                         "interleaved rep per leg, so every arm sees the same clock and the same box.")
    a = ap.parse_args()
    if a.ab_lever:
        names = tuple(n for n in a.ab_lever.split(",") if n)
        if set(names) & BUILD_TIME_LEVERS:
            sys.exit(f"{sorted(set(names) & BUILD_TIME_LEVERS)} is read when the trunk is built; "
                     f"A/B it with two TT_BIO_LEVERS processes, not two legs")
        legs = [("off", *PACKS[a.pack], ()), ("+" + "+".join(names), *PACKS[a.pack], names)]
    elif a.width_legs:
        widths_asked = [w.strip() for w in a.width_legs.split(",") if w.strip()]
        legs = [(f"w{w}", a.designs, False, ()) for w in widths_asked]
    elif a.lever_legs:
        stacks = [tuple(n for n in part.split(",") if n) for part in a.lever_legs.split(";") if part.strip()]
        bad = sorted({n for st in stacks for n in st} & BUILD_TIME_LEVERS)
        if bad:
            sys.exit(f"{bad} is read when the trunk is built; screen it with TT_BIO_LEVERS processes")
        legs = [("off", *PACKS[a.pack], ())] + [("+" + "+".join(st), *PACKS[a.pack], st) for st in stacks]
    else:
        legs = [(t, *PACKS[t], ()) for t in a.legs.split(",") if t in PACKS]
    if not legs:
        sys.exit(f"no leg named in {a.legs!r}")
    for tag, per_call, _, _ in legs:
        if a.designs % per_call:
            sys.exit(f"leg {tag} designs {per_call} a call, which does not divide --designs {a.designs}")

    if a.dry_run:
        print(json.dumps({"legs": [{"tag": t, "per_call": pc, "heads_on_card": h, "extra": list(e)}
                                   for t, pc, h, e in legs], "designs": a.designs, "reps": a.reps}))
        return

    import torch

    import tt_bio.tenstorrent as T
    from tt_bio import rfd4
    from tt_bio.main import ensure_p300_mesh_descriptor
    from tt_bio.rfd4.engine import DesignEngine, get_engine
    from tt_bio.tenstorrent import set_fast_mode

    # Which screened levers the trunk actually READ during a leg. A lever flipped on a call-time
    # switch that the built program never consults would measure as a clean null, which reads like
    # "no win on Blackhole" and is instead "never ran". trunk.py binds the name `lever` at import,
    # so the module's own binding has to be replaced too, not only `tenstorrent.lever`.
    reach: dict[str, int] = {}
    import tt_bio.rfd4.trunk as RT
    _lever = T.lever

    def counting_lever(name):
        hit = _lever(name)
        if hit:
            reach[name] = reach.get(name, 0) + 1
        return hit

    T.lever = counting_lever
    RT.lever = counting_lever

    # Whether a trace leg actually REPLAYED. `trunk_trace` is a build-time lever: the capture is taken
    # when the trunk is built, on a device that reserved a trace region at open. A region too small
    # refuses the capture and the trunk stays eager (`traces_wanted` also returns False with no region
    # at all), which times exactly like the off arm -- so an unwitnessed trace leg reads as
    # "trunk_trace is null on Blackhole" when it in fact measured the eager trunk twice.
    replays = [0]
    _replay = RT.Trunk.replay

    def counting_replay(self, *x, **k):
        out = _replay(self, *x, **k)
        if out is not None:
            replays[0] += 1
        return out

    RT.Trunk.replay = counting_replay

    torch.set_grad_enabled(False)
    ensure_p300_mesh_descriptor()
    set_fast_mode(False)                      # the page cell's normal mode

    # The card half of a call, so a leg that only moves host work is visible as such.
    card_s = []
    _design = DesignEngine.design

    def timed(self, *x, **k):
        t = time.perf_counter()
        try:
            return _design(self, *x, **k)
        finally:
            card_s.append(time.perf_counter() - t)

    DesignEngine.design = timed

    a.out.parent.mkdir(parents=True, exist_ok=True)
    work = a.out.parent / "work"
    res = {"harness": "bxf/rfd4_pack", "spec": SPEC, "seed": SEED, "designs": a.designs,
           "host": os.uname().nodename, "card": os.environ.get("TT_VISIBLE_DEVICES"),
           "levers": os.environ.get("TT_BIO_LEVERS"), "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "rows": [], "warmup": [], "errors": []}
    res["tree"] = os.popen(f"git -C {HERE.parents[2]} rev-parse --short=9 HEAD").read().strip()
    t = time.perf_counter()
    engine = get_engine()
    res["model_init_s"] = round(time.perf_counter() - t, 3)
    res["nsteps"] = engine.spec.nsteps

    def t1_counts():
        """(taken, declined, why) of the fused T1 in-projection route so far this process."""
        tt1 = T._trimul_tail
        return list(tt1.T1_STATS), dict(tt1.T1_WHY)

    def run_leg(tag, per_call, hoc, extra, rep, seed, tagdir, width=None):
        engine.heads_on_card = hoc
        saved_width = engine.max_parallel_samples
        if width is not None:
            engine.max_parallel_samples = width
        saved_levers = engine.trunk._levers
        engine.trunk._levers = frozenset(saved_levers | set(extra))
        before = engine.trunk.counted["passes"]
        t1_before, why_before = t1_counts()
        reach.clear()
        card_s.clear()
        replays[0] = 0
        paths, widths = [], []
        with clocksample.during(period=1.0) as clk:
            t0 = time.perf_counter()
            for first in range(0, a.designs, per_call):
                paths += rfd4.design(SPEC, tagdir / f"c{first}", num_designs=per_call, first_index=first,
                                     total_designs=a.designs, seed=seed, engine=engine)
                widths.append(engine.chunk_width)
            wall = time.perf_counter() - t0
        cs = clk.summary().get(0) or {}
        pw = sorted(clk.power.get(0) or [])
        engine.trunk._levers = saved_levers
        engine.max_parallel_samples = saved_width
        t1_after, why_after = t1_counts()
        tw = {"replays_per_design": round(replays[0] / a.designs, 2)}
        try:                       # a witness that throws must not cost the leg its timing
            tw["wanted"] = bool(engine.trunk.traces_wanted())
            tw["live"] = len(engine.trunk.traces)
            tw["refused"] = len(engine.trunk.__dict__.get("_trace_failed") or ())
            tw["region_mb"] = round(T.trace_region_size() / 2 ** 20, 1)
        except Exception as exc:  # noqa: BLE001
            res["errors"].append(f"rep {rep} leg {tag}: trace witness unavailable: {exc!r}")
        row = {"rep": rep, "leg": tag, "per_call": per_call, "heads_on_card": hoc,
               "sample_width": width,
               "t1_taken": t1_after[0] - t1_before[0], "t1_declined": t1_after[1] - t1_before[1],
               "t1_why": {k: v - why_before.get(k, 0) for k, v in why_after.items()
                          if v - why_before.get(k, 0)},
               "extra_levers": list(extra),
               "extra_levers_read": {n: reach.get(n, 0) for n in extra},
               "wall_s": round(wall, 3), "s_per_design": round(wall / a.designs, 4),
               "card_s_per_design": round(sum(card_s) / a.designs, 4),
               "widths": sorted(set(widths)),
               "lanes_per_call": per_call // max(1, min(widths)) if widths else None,
               "passes_per_design": (engine.trunk.counted["passes"] - before) / a.designs,
               "trace": tw,
               "aiclk_mhz": cs.get("median"), "aiclk_min_mhz": cs.get("min"), "aiclk_samples": cs.get("n", 0),
               "watts_median": round(pw[len(pw) // 2], 1) if pw else None,
               "load_per_core_max": round(max(clk.load), 2) if clk.load else None,
               "digests": [cif_digest(p) for p in paths],
               "t": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        unread = [n for n in extra if not reach.get(n)]
        if unread:
            res["errors"].append(f"rep {rep} leg {tag}: {unread} never read; that leg measures nothing")
        asked_trace = "trunk_trace" in (os.environ.get("TT_BIO_LEVERS") or "") or "trunk_trace" in extra
        if asked_trace and not replays[0]:
            res["errors"].append(f"rep {rep} leg {tag}: trunk_trace asked for and nothing replayed "
                                 f"(wanted={tw.get('wanted')} live={tw.get('live')} "
                                 f"refused={tw.get('refused')} region={tw.get('region_mb')} MB); "
                                 f"this leg timed the eager trunk, not a replay")
        if not asked_trace and replays[0]:
            res["errors"].append(f"rep {rep} leg {tag}: {replays[0]} replays in a leg that did not "
                                 f"ask for trunk_trace; the off arm is not eager")
        if len(paths) != a.designs:
            res["errors"].append(f"rep {rep} leg {tag}: {len(paths)} designs written, want {a.designs}")
        return row, paths

    def leg_width(tag):
        """The sample width a leg asks for: the one its `--width-legs` tag names, else `--width`,
        else None, which leaves the engine its own `auto_width`."""
        if not a.width_legs or not tag.startswith("w"):
            return a.width
        return None if tag == "wauto" else int(tag[1:])

    for tag, per_call, hoc, extra in legs:               # one warm-up a leg pays its compile
        row, _ = run_leg(tag, per_call, hoc, extra, -1, SEED + 1000, work / "warm" / tag,
                         width=leg_width(tag))
        res["warmup"].append(row)
        print(json.dumps({"kind": "warmup", **row}), flush=True)

    base = legs[0][0]
    for rep in range(a.reps):
        order = legs if rep % 2 == 0 else legs[::-1]
        written = {}
        for tag, per_call, hoc, extra in order:
            row, paths = run_leg(tag, per_call, hoc, extra, rep, SEED, work / f"r{rep}" / tag,
                                 width=leg_width(tag))
            written[tag] = (row, paths)
        ref = written[base][1]
        for tag, (row, paths) in written.items():
            if tag != base and len(paths) == len(ref):
                try:
                    devs = [deviation(p, r) for p, r in zip(paths, ref)]
                except Exception as exc:  # a broken comparison must not cost the timings
                    devs = []
                    res["errors"].append(f"rep {rep} leg {tag}: deviation failed: {exc!r}")
            if tag != base and len(paths) == len(ref) and devs:
                row["vs_base"] = {"base": base,
                                  "same_digest": sum(row["digests"][i] == written[base][0]["digests"][i]
                                                     for i in range(len(paths))),
                                  "max_abs_A": max((d.get("max_abs_A") or 0) for d in devs),
                                  "rmsd_A": max((d.get("rmsd_A") or 0) for d in devs),
                                  "ca_rmsd_A": max((d.get("ca_rmsd_A") or 0) for d in devs),
                                  "seq_identity_min": min((d.get("seq_identity") or 1) for d in devs),
                                  "n_res_missing_max": max((d.get("n_res_missing") or 0) for d in devs),
                                  "incomparable": sum(not d["comparable"] for d in devs)}
            res["rows"].append(row)
            print(json.dumps({"kind": "timed", **row}), flush=True)

        summary = {}
        for tag, _, _, _ in legs:
            per = [r for r in res["rows"] if r["leg"] == tag]
            bas = [r for r in res["rows"] if r["leg"] == base]
            ratio = [b["s_per_design"] / r["s_per_design"] for r, b in zip(per, bas)]
            cr = [b["card_s_per_design"] / r["card_s_per_design"] for r, b in zip(per, bas)]
            summary[tag] = {
                "n": len(per),
                "s_per_design_median": round(statistics.median(r["s_per_design"] for r in per), 4),
                "s_per_design_min": min(r["s_per_design"] for r in per),
                "card_s_per_design_median": round(statistics.median(r["card_s_per_design"] for r in per), 4),
                "paired_speedup_vs_base_median": round(statistics.median(ratio), 4),
                "paired_speedup_range": [round(min(ratio), 4), round(max(ratio), 4)],
                "paired_card_speedup_median": round(statistics.median(cr), 4),
                "aiclk_median_of_legs": statistics.median(r["aiclk_mhz"] or 0 for r in per),
                "aiclk_min": min(r["aiclk_min_mhz"] or 0 for r in per),
                "clock_artifact": clocksample.is_clock_artifact(
                    min(r["aiclk_min_mhz"] or 0 for r in per) or None),
                "watts_median": statistics.median(r["watts_median"] or 0 for r in per),
                "load_per_core_max": max(r["load_per_core_max"] or 0 for r in per),
                "passes_per_design": sorted({r["passes_per_design"] for r in per}),
                "widths": sorted({w for r in per for w in r["widths"]}),
                "extra_levers_read": per[-1].get("extra_levers_read", {}),
                "trace": per[-1].get("trace"),
                "t1_taken": per[-1].get("t1_taken"), "t1_declined": per[-1].get("t1_declined"),
                "t1_why": per[-1].get("t1_why"),
                "vs_base": [r["vs_base"] for r in per if "vs_base" in r][-1:],
            }
        res["summary"] = summary
        res["reps_done"] = rep + 1
        a.out.write_text(json.dumps(res, indent=1))

    passes = {tuple(v["passes_per_design"]) for v in summary.values()}
    if len(passes) != 1:
        res["errors"].append(f"trunk passes a design differ between legs: "
                             f"{ {k: v['passes_per_design'] for k, v in summary.items()} }")
    a.out.write_text(json.dumps(res, indent=1))
    print(json.dumps({"kind": "summary", "errors": res["errors"], **summary}), flush=True)
    T.cleanup()


if __name__ == "__main__":
    main()
