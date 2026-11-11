#!/usr/bin/env python3
"""Apply (or check) every public surface of the OpenDDE-v2 release, from surfaces.json.

Run by scripts/opendde-v2_release.sh step 6 on release day, after conf/opendde-v2 is merged into main:

    apply_surfaces.py --check  --ttbio T --aiand A --coworker C [--state S]   report, change nothing
    apply_surfaces.py --apply  --ttbio T --aiand A --coworker C [--state S]   edit the three trees

Each surface is an anchored edit, not a diff, so it survives whatever main did to README or CHANGELOG
since the text was written. Every edit carries a marker; a surface whose marker is already present is
left alone, so a second run changes nothing. Numbers come only from the state files (VERDICT.json,
QUALITY.json): without a passing verdict the speed sentences are left out, never estimated.

Exit 0 when every anchor resolves and every requirement holds; 3 with one line per blocked surface. A missing\nnumber is a NOTE, not a block: releasing is Moritz's call, and a surface without a number is still true.
Committing and pushing the edited trees is the release script's job, not this file's.
"""
import argparse
import datetime as dt
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def perf_sentence(cfg, state):
    """One sentence from VERDICT.json, or '' when it has no PASS for the platform the post names."""
    try:
        v = json.loads((state / "VERDICT.json").read_text())
    except (OSError, ValueError, TypeError):
        return ""
    plat = cfg["verdict_platform"]
    ratios = {}
    for size, row in (v.get("sizes") or {}).items():
        cell = (row or {}).get(plat)
        r = cell.get("ratio") if isinstance(cell, dict) else None
        if not isinstance(r, (int, float)):
            return ""
        ratios[int(size)] = r
    if v.get("verdict") != "PASS" or not ratios:
        return ""
    lo, hi = min(ratios.values()), max(ratios.values())
    span = f"{lo:.1f}x" if f"{lo:.1f}" == f"{hi:.1f}" else f"{lo:.1f}x to {hi:.1f}x"
    sizes = "/".join(str(s) for s in sorted(ratios))
    return (f" Per dollar of hardware, a Wormhole Galaxy predicts {span} as many structures as a DGX B200"
            f" at {sizes} tokens, on the same recipe (see [benchmarks](https://tt-bio.com/benchmarks/)).")


def quality_sentence(state):
    try:
        q = json.loads((state / "QUALITY.json").read_text())
    except (OSError, ValueError):
        return ""
    arch = q.get("arch") or {}
    if all((arch.get(a) or {}).get("verdict") == "PASS" for a in ("wh", "bh")):
        return ("On held-out complexes its structures match upstream's PyTorch implementation within the"
                " reference's own seed-to-seed spread, graded separately on Wormhole and Blackhole. ")
    return ""


def fields(cfg, state):
    w = cfg.get("weights_licence")
    nums = (quality_sentence(state) + perf_sentence(cfg, state).strip()).strip()
    return {"numbers_section": f"## Accuracy and speed\n\n{nums}\n\n" if nums else "",**{k: v for k, v in cfg.items() if isinstance(v, str)},
            "date": dt.date.today().isoformat(),
            "perf_sentence": perf_sentence(cfg, state),
            "quality_sentence": quality_sentence(state),
            "weights_terms": f" ({w})" if w else "",
            "weights_sentence": (f"It is released under {w}." if w else
                                 "Its licence is the one upstream publishes with the checkpoint.")}


def fill(text, f):
    return re.sub(r"\{(\w+)\}", lambda m: str(f[m.group(1)]) if m.group(1) in f else m.group(0), text)


def edit(s, path, f, root):
    """(new_text or None, problem or None) for one surface on one file's current text."""
    text = fill(s.get("text", ""), f)
    if "marker" in s and s["marker"] in path:
        return None, None
    if "after" in s or "before" in s:
        m = re.search(s.get("after") or s["before"], path, re.M)
        if not m:
            return None, f"anchor /{s.get('after') or s['before']}/ not found"
        at = m.end() if "after" in s else m.start()
        sep = ("\n" + text) if "after" in s else (text + "\n")
        return path[:at] + sep + path[at:], None
    if "replace" in s:
        new, n = re.subn(s["replace"], lambda _: text, path, count=1)
        return (new, None) if n else (None, f"anchor /{s['replace']}/ not found")
    if s.get("section"):  # a bullet at the top of `### <section>` under [Unreleased], creating it if absent
        m = re.search(r"^## \[Unreleased\]\n", path, re.M)
        if not m:
            return None, "no [Unreleased] section"
        nxt = re.search(r"^## ", path[m.end():], re.M)
        end = m.end() + (nxt.start() if nxt else len(path) - m.end())
        sec = re.search(rf"^### {s['section']}\n", path[m.end():end], re.M)
        if sec:
            at = m.end() + sec.end()
            return path[:at] + text + "\n" + path[at:], None
        return path[:m.end()] + f"\n### {s['section']}\n" + text + "\n" + path[m.end():], None
    if s["id"] == "notice":
        n = 1 + max(int(x) for x in re.findall(r"^(\d+)\. ", path, re.M))
        at = path.index("\nNot included")
        return path[:at] + "\n" + fill(s["text"], {**f, "n": n}) + "\n" + path[at:], None
    if "template" in s:
        return fill((root / s["template"]).read_text(), f), None
    if "require" in s:
        return None, None if s["require"] in path else f"lacks {s['require']}: {s['why']}"
    return None, f"no rule for {s['id']}"


def deck_cell(s, tree, f, state):
    """The fair-number deck cell, built from VERDICT.json; blocked without a PASS."""
    p = tree / s["file"]
    cells = json.loads(p.read_text()) if p.exists() else {}
    if s["cell"] in cells:
        return None, None
    if not f["perf_sentence"]:
        return None, None  # reported once, as a note, by run()
    v = json.loads((state / "VERDICT.json").read_text())
    cells[s["cell"]] = {"ratio_by_tokens": {k: r[f["verdict_platform"]]["ratio"] for k, r in v["sizes"].items()},
                        "bar": v.get("bar"), "source": str(state / "VERDICT.json"), "when": v.get("written")}
    return json.dumps(cells, indent=1, ensure_ascii=False) + "\n", None


def run(cfg, trees, state, apply, root=HERE.parents[2]):
    f = fields(cfg, state)
    blocked, changed, notes = [], [], []
    for group, tree in trees.items():
        for s in cfg[group]:
            p = tree / s["file"]
            if s["id"] == "deck_cell":
                new, why = deck_cell(s, tree, f, state)
            elif "template" in s and p.exists():
                new, why = None, None
            elif not p.exists() and "template" not in s:
                new, why = None, f"{p} missing"
            else:
                new, why = edit(s, p.read_text() if p.exists() else "", f, root)
            if why:
                blocked.append(f"{group}/{s['id']}: {why}")
            elif new is not None:
                changed.append(f"{group}/{s['id']}: {p}")
                if apply:
                    p.write_text(new)
    if not f["perf_sentence"]:
        notes.append(f"no PASS on {cfg['verdict_platform']} in VERDICT.json: speed sentences and the deck cell left out")
    try:
        feats = json.loads((state / "FEATURES.json").read_text())["features"]
        open_ids = [x["id"] for x in feats if x.get("status") not in ("done", "dropped")]
    except (OSError, ValueError, KeyError, TypeError):
        open_ids = ["FEATURES.json unreadable"]
    if open_ids:
        notes.append(f"{len(open_ids)} feature(s) not done, and the README and model page say every input works: "
                     + ", ".join(open_ids))
    if not f["quality_sentence"]:
        notes.append("no PASS on both arches in QUALITY.json: the accuracy sentence left out")
    return changed, blocked, notes


def main():
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    g = a.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", action="store_true")
    g.add_argument("--apply", action="store_true")
    a.add_argument("--ttbio", type=Path, required=True)
    a.add_argument("--aiand", type=Path, required=True)
    a.add_argument("--coworker", type=Path, required=True)
    a.add_argument("--state", type=Path, default=Path.home() / ".coworker/state/opendde-v2")
    a.add_argument("--config", type=Path, default=HERE / "surfaces.json")
    o = a.parse_args()
    cfg = json.loads(o.config.read_text())
    changed, blocked, notes = run(cfg, {"ttbio": o.ttbio, "japanfold": o.aiand, "coworker": o.coworker}, o.state,
                           o.apply, root=o.ttbio if (o.ttbio / "docs/opendde-v2/release").exists() else HERE.parents[2])
    verb = "applied" if o.apply else "would apply"
    for c in changed:
        print(f"{verb} {c}")
    for n in notes:
        print(f"NOTE {n}")
    for b in blocked:
        print(f"BLOCKED {b}")
    return 3 if blocked else 0


if __name__ == "__main__":
    sys.exit(main())
