"""Kestrel technical-report tables, figure, methods and evidence index for the model's paper.

    python3 perf/kestrel/techreport/build.py [--state ~/.coworker/state/kestrel] [--out <state>/TECH-REPORT]

Reads only VERDICT.json, evidence/*.jsonl, PROTOCOL.md, PRICES.json (and QUALITY.json with its case list
quality/CASES.json when the quality row has written it). Every number in the output is computed from those files; nothing is typed here. A cell the verdict
did not admit is absent. Each admitted cell is re-derived from its raw evidence lines and the build stops if the
two disagree, so a hand edit to VERDICT.json cannot reach the report.
"""
import argparse
from collections import Counter
import csv
import hashlib
import json
import re
import statistics
from pathlib import Path

PLATFORMS = {  # verdict key -> (label, PRICES key)
    "galaxy_wh": ("Wormhole Galaxy", "galaxy_wh"),
    "galaxy_bh": ("Blackhole (Galaxy chip)", "galaxy_bh"),
    "b200": ("DGX B200", "dgx_b200"),
}
TT = ("galaxy_wh", "galaxy_bh")
REF_ARM = "fp32-tf32-cueq"  # the drop's own defaults, PROTOCOL.md section 8
PER_USD = 1e5  # predictions per hour per $100k of list price
FORBIDDEN = ("opendde", "aureka")  # the report travels over Telegram: codename only (charter EMBARGO 1)


def load(state):
    ev = {}
    for f in sorted((state / "evidence").glob("*.jsonl")):
        ev[f.name] = [(i, json.loads(x)) for i, x in enumerate(f.read_text().splitlines(), 1) if x.strip()]
    prices = json.loads((state / "PRICES.json").read_text())
    systems = {"galaxy_wh": prices["galaxy_wh"], **prices["_from_tt_bio_main"]}
    q = state / "QUALITY.json"
    quality = json.loads(q.read_text()) if q.exists() else None
    cases = state / "quality" / "CASES.json"
    if quality and cases.exists():
        quality["_set_sizes"] = Counter(c["set"] for c in json.loads(cases.read_text())["paired"])
    return (json.loads((state / "VERDICT.json").read_text()), ev, systems,
            (state / "PROTOCOL.md").read_text(), quality)


def frozen_line(protocol):
    m = re.search(r"^# .*\(FROZEN ([0-9-]+)\)", protocol, re.M)
    return m.group(1) if m else None


def sessions(cell):
    """The control-bracketed sessions a TT cell was measured in: one for a plain run, several for a cell pooled from
    short sessions (`pool`, D-ko-100), each with its own raw run dir and control charge (None if uncharged)."""
    if "pool" in cell:
        return [(p["raw"], {k: p[k] for k in ("before_s", "after_s", "factor")}) for p in cell["pool"]]
    return [(cell["raw"], cell.get("control"))]


def tt_lines(ev, plat, size, cell, raws):
    f = f"tt-{plat}.jsonl"
    rows = [(i, d) for i, d in ev.get(f, []) if d.get("kind") == "warm" and d.get("size") == int(size)
            and d.get("raw") in raws and d.get("sha") == cell["sha"]]
    return f, rows


def gpu_lines(ev, size, arm, session=None, batch=1, mps=False):
    """Warm B200 lines of one (size, arm, batch, MPS) rung; `session=None` takes the latest session that ran it."""
    f = "gpu-b200.jsonl"
    rows = [(i, d) for i, d in ev.get(f, []) if d.get("kind") == "warm" and d.get("size") == int(size)
            and d.get("arm") == arm and d.get("batch", 1) == batch and bool(d.get("knobs", {}).get("mps")) == mps]
    session = session or (rows[-1][1]["session"] if rows else None)
    return f, [(i, d) for i, d in rows if d.get("session") == session]


def gpu_pps(d):
    return d["predictions"] / d["wall_s"]


def check(label, ours, verdict):
    if abs(ours - verdict) > 1e-6 + 1e-4 * abs(verdict):
        raise SystemExit(f"{label}: evidence median {ours:.6g} != VERDICT {verdict:.6g}; refusing to build")


def control_factor(label, raw, c, charges):
    """The control drift charged against one TT session (PROTOCOL section 10, D-kft-03): faster control median over
    slower, re-derived from the two control medians and required to match both the cell and the verdict's ledger."""
    if c is None:
        if raw in charges:
            raise SystemExit(f"{label}: VERDICT charges {raw} but the cell carries no control")
        return 1.0
    lo, hi = sorted((c["before_s"], c["after_s"]))
    factor = lo / hi
    # The ledger stores seconds to 0.01 s and the factor (computed unrounded) to 1e-4: allow exactly that rounding.
    ch = charges.get(raw)
    keys = ("before_s", "after_s", "factor")
    if abs(factor - c["factor"]) > 0.005 * (1 / hi + lo / hi ** 2) + 5e-5 or not ch or any(ch.get(k) != c.get(k) for k in keys):
        raise SystemExit(f"{label}: control factor {factor:.4f} for {raw} does not match VERDICT {c}; refusing to build")
    return c["factor"]


def cells(verdict, ev, systems):
    usd = verdict["usd_per_chip"]
    out = []
    for size in sorted(verdict["sizes"], key=int):
        s = verdict["sizes"][size]
        b = s.get("b200")
        b200_per_usd = None
        gpu_rows = []
        if b:
            f, rows = gpu_lines(ev, size, b["arm"], b["session"], b.get("batch", 1), b.get("mode") == "mps")
            if not rows:
                raise SystemExit(f"{size} b200: no evidence line for {b['arm']} batch {b.get('batch', 1)}; refusing to build")
            check(f"{size} b200", statistics.median(gpu_pps(d) for _, d in rows), b["predictions_per_s"])
            gpu_rows.append((b["arm"], b, f, rows))
            if b["arm"] != REF_ARM:  # the reference arm at one complex per GPU, shown beside the fastest passing one
                f, rows = gpu_lines(ev, size, REF_ARM)
                if rows:
                    pps = [gpu_pps(d) for _, d in rows]
                    gpu_rows.append((REF_ARM, {"predictions_per_s": statistics.median(pps), "min": min(pps),
                                               "max": max(pps), "session": rows[0][1]["session"]}, f, rows))
            b200_per_usd = b["predictions_per_s"] / usd["dgx_b200"]
        for plat in TT:
            c = s.get(plat)
            if not c:
                continue
            sess = sessions(c)
            factor = {raw: control_factor(f"{size} {plat}", raw, ctl, verdict.get("tt_control_charge", {}))
                      for raw, ctl in sess}
            f, rows = tt_lines(ev, plat, size, c, factor)
            for raw in factor:
                if not any(d["raw"] == raw for _, d in rows):
                    raise SystemExit(f"{size} {plat}: no evidence line for raw {raw}")
            measured = statistics.median(d["predictions_per_s"] for _, d in rows)
            if set(factor.values()) != {1.0}:
                check(f"{size} {plat} measured", measured, c["predictions_per_s_measured"])
            # each round carries its own session's charge, so a pooled cell is the median of charged rounds
            check(f"{size} {plat}", statistics.median(d["predictions_per_s"] * factor[d["raw"]] for _, d in rows),
                  c["predictions_per_s"])
            per_chip = c["predictions_per_s"] / c["chips"]
            ratio = per_chip / usd[plat] / b200_per_usd if b200_per_usd else None
            if ratio is not None and "ratio" in c and abs(ratio - c["ratio"]) > 0.005:
                raise SystemExit(f"{size} {plat}: ratio {ratio:.3f} != VERDICT {c['ratio']}")
            out.append(dict(
                size=int(size), platform=plat, label=PLATFORMS[plat][0], arm=c["arm"], sha=c["sha"][:9],
                part=rows[0][1].get("part"), board=c.get("board_type") or rows[0][1].get("part"), host=c["host"],
                s_per_pred=1 / per_chip, pps_chip=per_chip, pps_system=per_chip * systems[plat]["accelerators"],
                per_usd=per_chip * 3600 / usd[plat] * PER_USD, ratio=ratio, n=len(rows),
                clock=statistics.median(c["aiclk_mhz"]), clock_min=c.get("aiclk_min_mhz"), clock_kind="AICLK",
                spread=(c["min"] / c["chips"], c["max"] / c["chips"]), chips=c["chips"], firmware=c.get("firmware"),
                batch=c.get("batch", 1), mps=False,
                controls=[(raw, ctl) for raw, ctl in sess if ctl], pps_measured=measured / c["chips"],
                evidence=f, lines=[i for i, _ in rows], raw=sorted({d["raw"] for _, d in rows}), date=c.get("date")))
        for arm, g, f, rows in gpu_rows:
            per = g["predictions_per_s"]
            sm = [d["sm_mhz_busy_median"] for _, d in rows if d.get("sm_mhz_busy_median")]
            util = [d["util_pct_median"] for _, d in rows if d.get("util_pct_median") is not None]
            out.append(dict(
                size=int(size), platform="b200" if arm == b["arm"] else "b200_ref",
                label="DGX B200" + ("" if arm == b["arm"] else " (reference arm)"), arm=arm,
                sha=g["session"], part=rows[0][1].get("gpu"), board=None, host=rows[0][1].get("gpu"),
                batch=rows[0][1].get("batch", 1), mps=bool(rows[0][1].get("knobs", {}).get("mps")),
                s_per_pred=1 / per, pps_chip=per, pps_system=per * systems["dgx_b200"]["accelerators"],
                per_usd=per * 3600 / usd["dgx_b200"] * PER_USD, ratio=per / usd["dgx_b200"] / b200_per_usd,
                n=len(rows), clock=statistics.median(sm) if sm else None, clock_min=min(sm) if sm else None,
                clock_kind="SM", util=statistics.median(util) if util else None, spread=(g["min"], g["max"]),
                chips=1, knobs=rows[0][1].get("knobs"), evidence=f, lines=[i for i, _ in rows],
                raw=sorted({d["raw"] for _, d in rows}), host_bound=any(d.get("host_bound") for _, d in rows)))
    return out


def fmt(x, d=3):
    return "" if x is None else f"{x:.{d}g}" if abs(x) < 1 else f"{x:,.{d if x < 10 else 1 if x < 100 else 0}f}"


COLS = ["size", "platform", "arm", "complexes in flight", "sha / session", "s per prediction", "pred/s per chip or GPU", "pred/s per system",
        "pred/h per $100k list", "vs DGX B200", "n", "clock MHz median (min)"]


BH_FLOOR_MHZ = 1200  # PROTOCOL.md: a Blackhole AICLK median under 1200 MHz is a clock artifact


def clamped(c):
    """An admitted Blackhole cell whose AICLK dipped under the floor mid-run: its rate is understated."""
    return c["platform"] == "galaxy_bh" and c["clock_min"] is not None and c["clock_min"] < BH_FLOOR_MHZ


def table_rows(cs):
    for c in sorted(cs, key=lambda c: (c["size"], list(PLATFORMS).index(c["platform"]) if c["platform"] in PLATFORMS else 3)):
        yield [c["size"], c["label"], c["arm"], f"{c['batch']}{' (MPS)' if c['mps'] else ''}", c["sha"], fmt(c["s_per_pred"], 1), fmt(c["pps_chip"], 4),
               fmt(c["pps_system"], 4), fmt(c["per_usd"], 0), "" if c["ratio"] is None else f"{c['ratio']:.2f}x",
               c["n"], "" if c["clock"] is None else f"{c['clock_kind']} {c['clock']:.0f} ({c['clock_min']:.0f}){'*' if clamped(c) else ''}"]


def missing(verdict, cs):
    have = {(c["size"], c["platform"]) for c in cs}
    return [f"{s} {PLATFORMS[p][0]}" for s in sorted(verdict["sizes"], key=int) for p in PLATFORMS
            if (int(s), p) not in have] + [f"{s} {PLATFORMS[p][0]}" for s in ("256", "512", "1024")
                                           if s not in verdict["sizes"] for p in PLATFORMS]


def status(verdict, quality):
    qv = quality["verdict"] if quality else "not graded yet"
    final = verdict["verdict"] in ("PASS", "FAIL") and quality and all(
        quality.get("arch", {}).get(a, {}).get("verdict") in ("PASS", "FAIL") for a in ("wh", "bh"))
    return qv, bool(final)


def write_table(out, verdict, cs, systems, quality):
    qv, final = status(verdict, quality)
    rows = list(table_rows(cs))
    with open(out / "table.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLS)
        w.writerows(rows)
    md = [f"# Throughput and cost, fair protocol", "",
          ("" if final else f"**DRAFT.** Speed verdict {verdict['verdict']}, accuracy {qv}. Cells still owed are "
           "listed at the end; they are absent, not zero.\n"),
          f"Speed verdict written {verdict['written']}. One prediction = {work_text(verdict)}; identical work on "
          "every platform. Each device runs at its own best number of complexes in flight. Seconds per prediction is "
          "device time per complex (1 / throughput); with several complexes in flight each one takes longer. Per system scales the "
          f"per-device rate to {systems['galaxy_wh']['accelerators']} chips (Galaxy) or "
          f"{systems['dgx_b200']['accelerators']} GPUs (DGX). Ratio = predictions per list-price dollar, DGX B200 "
          "fastest passing arm = 1x. Clock sampled during the measured runs. Tenstorrent rates include the control "
          "charge described in METHODS.md; the rate before the charge is in EVIDENCE.md.", "",
          "| " + " | ".join(COLS) + " |", "|" + "---|" * len(COLS)]
    md += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    md += [x for x in [batch_note(cs), clamp_note(cs)] if x]
    md += ungraded_note(verdict)
    miss = missing(verdict, cs)
    if miss:
        md += ["", "Not admitted yet: " + ", ".join(miss) + "."]
    (out / "TABLE.md").write_text("\n".join(md).replace("\n\n\n", "\n\n") + "\n")


def batch_note(cs):
    """Sizes where Tenstorrent ran fewer complexes in flight than the B200: its batch climb is still owed there."""
    gpu = {c["size"]: c["batch"] for c in cs if c["platform"] == "b200"}
    s = sorted({c["size"] for c in cs if c["platform"] in TT and c["batch"] < gpu.get(c["size"], 1)})
    if not s:
        return ""
    return ("\nTenstorrent at one complex per chip at " + ", ".join(map(str, s)) + " tokens; its multi-complex batch "
            "is still being measured, while the B200 is already at its best.")


def clamp_note(cs):
    s = sorted(c["size"] for c in cs if clamped(c))
    if not s:
        return ""
    return (f"\n\\* Blackhole at {', '.join(map(str, s))} tokens: the AICLK median cleared the {BH_FLOOR_MHZ} MHz floor, "
            "so the run is admitted, but the clock dipped below it during the run (minimum in brackets). These rates "
            "are understated and a re-time is owed.")


def ungraded_note(verdict):
    u = [(s, x["b200_ungraded"]) for s, x in sorted(verdict["sizes"].items(), key=lambda kv: int(kv[0]))
         if "b200_ungraded" in x]
    if not u:
        return []
    return ["", f"A faster B200 arm ({u[0][1]['arm']}) has not passed the accuracy grade yet: "
            + ", ".join(f"{x['predictions_per_s']:.4g} pred/s at {s}" for s, x in u)
            + ". If it passes it becomes the baseline and every ratio is recomputed against it."]


def work_text(v):
    w = v["work"]
    return (f"{w['recycling_steps']} recycles, {w['sampling_steps']} diffusion steps, {w['diffusion_samples']} "
            "samples per complex")


def write_figure(out, verdict, cs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    matplotlib.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42,
                                "svg.fonttype": "none"})
    ink, ink2, muted, grid, surface = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df", "#ffffff"
    series = [("galaxy_wh", "Wormhole Galaxy", "#2a78d6"), ("galaxy_bh", "Blackhole Galaxy (per chip)", "#eb6834")]
    sizes = [256, 512, 1024]
    by = {(c["size"], c["platform"]): c for c in cs}
    fig, ax = plt.subplots(figsize=(6.0, 3.6), dpi=200)
    fig.patch.set_facecolor(surface)
    ax.set_facecolor(surface)
    bw, gap = 0.22, 0.04
    top = max([c["ratio"] for c in cs if c["platform"] in TT and c["ratio"]] + [1.5])
    for k, (p, name, col) in enumerate(series):
        for j, s in enumerate(sizes):
            x = j + (k - 0.5) * (bw + gap)
            c = by.get((s, p))
            if not c or c["ratio"] is None:
                ax.text(x, 0.01 * top, "pending", rotation=90, ha="center", va="bottom", color=muted, fontsize=5.5)
                continue
            ax.bar(x, c["ratio"], width=bw, color=col, edgecolor=surface, linewidth=1.0, zorder=3)
            ax.text(x, c["ratio"] + top * 0.015, f"{c['ratio']:.1f}x", ha="center", va="bottom", color=ink,
                    fontsize=8)
    ax.axhline(1.0, color=ink2, linewidth=1.0, linestyle=(0, (4, 3)), zorder=4)
    ax.text(len(sizes) - 0.38, 1.0, "DGX B200\n= 1x", ha="left", va="center", color=ink2, fontsize=8,
            clip_on=False)
    ax.set_xticks(range(len(sizes)), [f"{s} tokens" for s in sizes], color=ink)
    ax.set_xlim(-0.6, len(sizes) - 0.4)
    ax.set_ylim(0, top * 1.15)
    ax.set_ylabel("Predictions per list-price dollar\nrelative to DGX B200", color=ink2)
    ax.yaxis.grid(True, color=grid, linewidth=0.6, zorder=0)
    ax.tick_params(colors=ink2, length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.spines["bottom"].set_visible(True)
    ax.spines["bottom"].set_color(muted)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in series]
    ax.legend(handles, [n for _, n, _ in series], loc="upper left", frameon=False, fontsize=8, labelcolor=ink,
              ncols=2, bbox_to_anchor=(0, 1.1))
    fig.tight_layout()
    fig.savefig(out / "figure.png", facecolor=surface)
    fig.savefig(out / "figure.pdf", facecolor=surface)
    plt.close(fig)


def write_methods(out, verdict, cs, systems, protocol, quality):
    usd = verdict["usd_per_chip"]
    tt = [c for c in cs if c["platform"] in TT]
    gpu = [c for c in cs if c["platform"] == "b200"]
    wh = [c for c in tt if c["platform"] == "galaxy_wh"]
    bh = [c for c in tt if c["platform"] == "galaxy_bh"]
    pw, pb, pd = systems["galaxy_wh"], systems["galaxy_bh"], systems["dgx_b200"]
    sm = sorted({c["clock"] for c in gpu if c["clock"]})
    p = []
    p.append(
        f"We measured inference throughput with one protocol on every platform (frozen {frozen_line(protocol)}). "
        f"One prediction is one protein-ligand complex taken from its input file to written structures and "
        f"confidences: featurisation from fixed multiple-sequence-alignment files (no live search), the trunk with "
        f"{verdict['work']['recycling_steps']} recycles, the diffusion sampler with {verdict['work']['sampling_steps']}"
        f" steps and {verdict['work']['diffusion_samples']} samples, and every confidence head the reference CLI runs "
        "by default. This is the reference implementation's default recipe and is identical on all platforms; no "
        "platform runs fewer steps, recycles or samples. Inputs are crops of three released complexes to 256, 512 and "
        "1024 tokens. " + concurrency_text(cs) + " Throughput is the median of at least five warm runs on fixed seeds (spread reported as min and max); model "
        "load, compilation and graph capture are measured separately and excluded.")
    hw = []
    if wh:
        hw.append(
            f"Wormhole: {wh[0]['chips']} chips of one Tenstorrent Wormhole Galaxy (firmware {wh[0]['firmware']}) "
            "measured at once, one process per chip, while the box's remaining chips served other users; AICLK "
            f"median {', '.join(sorted({f'{c['clock']:.0f}' for c in wh}))} MHz, the part's nominal clock. Priced at "
            f"${pw['price_usd']:,.0f} for {pw['accelerators']} chips ({pw['price_kind']}; {pw['source'].split(' (')[0]}, "
            f"accessed {pw['accessed']}).")
    if bh:
        hw.append(
            f"Blackhole: one Blackhole chip on a {bh[0]['board']} board (firmware {bh[0]['firmware']}), standing for "
            f"one of the {pb['accelerators']} chips of a Blackhole Galaxy, which is built from the same chip; AICLK "
            f"median {', '.join(sorted({f'{c['clock']:.0f}' for c in bh}))} MHz during the runs, runs below {BH_FLOOR_MHZ} MHz "
            f"discarded. Priced at ${pb['price_usd']:,.0f} for {pb['accelerators']} chips ({pb['price_kind']}).")
    if gpu:
        hw.append(
            "NVIDIA: one B200 GPU on a rented datacenter host, running at each size the fastest same-work arm "
            f"admitted so far ({gpu_arms(gpu)}). Every same-work speed option the reference "
            "implementation ships is measured and graded. SM clock median "
            f"{', '.join(f'{x:.0f}' for x in sm)} MHz and GPU utilisation median "
            f"{statistics.median(c['util'] for c in gpu if c.get('util') is not None):.0f} % during the runs. Priced "
            f"at ${pd['price_usd']:,.2f} for a DGX B200 with {pd['accelerators']} GPUs ({pd['price_kind']}), "
            f"${usd['dgx_b200']:,.2f} per GPU.")
    p.append(" ".join(hw) + "".join(" " + x for x in ungraded_note(verdict)[1:]))
    p.append(control_text(tt))
    p.append(
        "On Tenstorrent hardware the model runs through tt-bio's port in normal mode (no reduced-precision fast "
        "mode), from the trained bf16 checkpoint, on the same serving path the hosted service uses; the recipe, "
        "inputs, checkpoint and outputs are the reference implementation's, and the port's numerical choices are "
        "judged by the accuracy grade below rather than by bit-exactness. Cost efficiency is predictions per second "
        "per accelerator divided by list price per accelerator, relative to the B200; per-system figures scale a "
        "single device's rate to the full system.")
    p.append(quality_text(quality))
    (out / "METHODS.md").write_text("# Methods\n\n" + "\n\n".join(x for x in p if x) + "\n")


def concurrency_text(cs):
    gpu = sorted((c for c in cs if c["platform"] == "b200"), key=lambda c: c["size"])
    tt = sorted({c["batch"] for c in cs if c["platform"] in TT})
    t = ("Every prediction batches its samples inside one diffusion pass. Each side runs at its own best number of "
         "complexes in flight, found by doubling it until throughput stops rising or memory runs out.")
    if any(c["batch"] > 1 for c in gpu):
        t += (" The B200 runs " + ", ".join(f"{c['batch']} at {c['size']}" for c in gpu) + " tokens as separate "
              "processes" + (" sharing the GPU through NVIDIA MPS" if any(c["mps"] for c in gpu) else "") + ".")
    if tt == [1]:
        t += " Tenstorrent chips fold one complex at a time; their multi-complex batch has not been measured yet."
    return t


def gpu_arms(gpu):
    arms = {}
    for c in sorted(gpu, key=lambda c: c["size"]):
        arms.setdefault(c["arm"], (c["knobs"] or {}, []))[1].append(str(c["size"]))
    return "; ".join(
        f"{a} at {', '.join(sz)} tokens: dtype {k.get('dtype')}, TF32 matmuls {'on' if k.get('tf32') else 'off'}, "
        f"cuEquivariance triangle kernels, diffusion fusion {'on' if k.get('fusion') else 'off'}, "
        f"{'fused LayerNorm kernel' if k.get('layernorm') == 'fast_layernorm' else 'PyTorch LayerNorm'}"
        for a, (k, sz) in arms.items())


def control_text(tt):
    f = sorted(ctl["factor"] for c in tt for _, ctl in c["controls"])
    if not f:
        return ""
    return ("The Tenstorrent hosts were shared with other work during the measurements, so each Tenstorrent run sat "
            "between two runs of a fixed public control workload on the same chips in the same session, and a run "
            "without a control on both sides was discarded. Any drift between the two controls is charged against "
            "Tenstorrent: the run's rate is multiplied by the faster control time over the slower one "
            f"(factors {f[0]:.3f} to {f[-1]:.3f} in this table), so a quiet stretch the host did not keep cannot "
            "raise a Tenstorrent number."
            + (" Where the serving Galaxy could lend its chips only for short windows, a cell pools the rounds of "
               "several such sessions, each round charged its own session's drift."
               if any(len(c["controls"]) > 1 for c in tt) else "")
            + " The B200 host was not shared and carries no charge.")


def quality_text(q):
    if not q:
        return ("Accuracy: the grade against experimental structures (FoldBench cases, five seeds per target, paired "
                "equivalence test against the reference implementation on the B200) has not finished; this "
                "paragraph is rebuilt from its result.")
    arch, sizes = q.get("per_arch", {}), q.get("_set_sizes", {})
    parts = []
    for a, name in (("wh", "Wormhole"), ("bh", "Blackhole")):
        if a not in arch:
            continue
        x = arch[a]
        t = f"{name} {x['verdict']}"
        fails = []
        for sub in x.get("failed_subsets", []):
            st = q.get("per_feature", {}).get(a, {}).get(sub, {}).get("status", {})
            bad = [m for m, v in st.items() if v == "FAIL"]
            tag = sub.split(":", 1)[-1]
            n = f"{sizes[tag]}-case " if tag in sizes else ""
            fails.append(f"the {n}subset '{tag}' on {', '.join(bad) or 'a check'}")
        if fails:
            pooled = {m: v.get("status") for m, v in x.get("metrics", {}).items()}
            nonpass = [f"{m} {v}" for m, v in pooled.items() if v != "PASS"]
            t += (" (fails only on " + "; ".join(fails) + "; pooled over all targets "
                  + ("no check fails, " + ", ".join(nonpass) if nonpass else "every check passes") + ")")
        parts.append(t)
    seeds = sorted({s for x in arch.values() for s in x.get("seeds", [])})
    ntg = sorted({x.get("n_targets") for x in arch.values() if x.get("n_targets")})
    floor = q.get("seed_floor", {})
    fl = "; ".join(f"{m} {v['mean']:+.3f}" for m, v in floor.items() if v and v.get("mean") is not None)
    return (f"Accuracy was graded against experimental structures on {q['n']['cases']} cases"
            + (f" ({'/'.join(map(str, ntg))} graded targets, a case can carry several)" if ntg else "")
            + (f", seeds {', '.join(map(str, seeds))}" if seeds else "")
            + ": each Tenstorrent platform's structures and confidences against the reference implementation on "
            "the B200, paired per target, 90 % equivalence interval inside fixed margins on every check. Result: "
            + "; ".join(parts) +
            f". The reference implementation re-run with different seeds (seed floor) gave {q['self_test']}"
            + (f", mean paired differences {fl}" if fl else "") + ".")


def write_evidence(out, state, cs, verdict):
    md = ["# Evidence", "", f"Every cell in TABLE.md, with the evidence lines it was computed from. Files are under "
          f"`{state}`. VERDICT.json written {verdict['written']}.", ""]
    for c in sorted(cs, key=lambda c: (c["size"], c["platform"])):
        md.append(f"- **{c['size']} {c['label']}** ({c['arm']}, {c['sha']}): `evidence/{c['evidence']}` lines "
                  f"{', '.join(map(str, c['lines']))}; raw run dir {', '.join(f'`{r}`' for r in c['raw'])}"
                  + (f" on {c['host']}" if c["platform"] in TT else "")
                  + (f"; measured {c['pps_measured']:.6g} pred/s per chip, control charge "
                     + "; ".join(f"{ctl['factor']} (controls {ctl['before_s']} s before, {ctl['after_s']} s after"
                                 + (f", session `{raw}`)" if len(c["controls"]) > 1 else ")")
                                 for raw, ctl in c["controls"])
                     + ", VERDICT.json tt_control_charge" if c.get("controls") else ""))
    md += ["", "Prices: `PRICES.json`; protocol: `PROTOCOL.md`; per-chip prices and the admitted lines: `VERDICT.json`."]
    (out / "EVIDENCE.md").write_text("\n".join(md) + "\n")


def build(state, out):
    state, out = Path(state), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    verdict, ev, systems, protocol, quality = load(state)
    cs = cells(verdict, ev, systems)
    write_table(out, verdict, cs, systems, quality)
    write_figure(out, verdict, cs)
    write_methods(out, verdict, cs, systems, protocol, quality)
    write_evidence(out, state, cs, verdict)
    for f in ("TABLE.md", "table.csv", "METHODS.md", "EVIDENCE.md"):
        t = (out / f).read_text().lower()
        bad = [w for w in FORBIDDEN if w in t]
        if bad:
            raise SystemExit(f"{f} names {bad}: the report must carry the codename only")
    qv, final = status(verdict, quality)
    return {"verdict": verdict["verdict"], "verdict_written_at": verdict["written"], "quality": qv, "final": final,
            "table_sha": hashlib.sha256((out / "TABLE.md").read_bytes()).hexdigest(),
            "platforms": sorted({c["platform"] for c in cs}), "sizes": sorted({c["size"] for c in cs}),
            "missing": missing(verdict, cs), "evidence_paths": sorted({r for c in cs for r in c["raw"]})}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", default=str(Path.home() / ".coworker/state/kestrel"))
    ap.add_argument("--out")
    a = ap.parse_args()
    print(json.dumps(build(a.state, a.out or Path(a.state) / "TECH-REPORT"), indent=1))
