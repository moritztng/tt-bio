"""Pick the fastest RFD4 configuration measured so far, as shell assignments for the next pass.

Pass 4 (`rate1`) timed the packings at `engine.auto_width`; pass 5 (`width1`) timed forced sample
widths with every design in ONE `design()` call, i.e. at the `b16` packing. Both wrote the same
summary shape, so the best configuration is the minimum `s_per_design_median` over the union, with
two guards:

* a leg whose clock reads as an artifact, or that ran fewer than two reps, is not a measurement;
* a forced width that made T1 fall off its fused route (`t1_declined`) measured the channel loop,
  not the width, so it is dropped whatever it read.

Prints `PACK=`, `WIDTH=` (empty for the engine's own), `DESIGNS=` and `WHY=` on stdout for `source`.
"""
import argparse
import json
from pathlib import Path

PER_CALL = {"page": 1, "pageh": 1, "b4": 4, "b4h": 4, "b8": 8, "b16": 16}


def legs(path, width_file):
    """[(s_per_design, pack, width, label, note)] of the usable legs in one result file."""
    out = []
    if not path or not Path(path).exists():
        return out
    res = json.loads(Path(path).read_text())
    for tag, v in (res.get("summary") or {}).items():
        note = ""
        if v.get("n", 0) < 2:
            continue
        if v.get("clock_artifact"):
            note = "clock artifact, dropped"
        if width_file:
            pack, width = "b16", (None if tag == "wauto" else int(tag[1:]))
            if v.get("t1_declined"):
                note = f"t1 declined {v['t1_declined']} times, dropped"
        else:
            pack, width = tag, None
            if tag not in PER_CALL:
                continue
        out.append((v["s_per_design_median"], pack, width, f"{Path(path).parent.name}:{tag}", note))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rate", default=None)
    ap.add_argument("--width", default=None)
    ap.add_argument("--fallback-pack", default="b4")
    ap.add_argument("--min-designs", type=int, default=8)
    a = ap.parse_args()

    rows = legs(a.rate, False) + legs(a.width, True)
    usable = sorted(r for r in rows if not r[4])
    if usable:
        s, pack, width, label, _ = usable[0]
        why = f"{label} at {s} s/design, best of {len(usable)} usable legs"
    else:
        pack, width, why = a.fallback_pack, None, "no usable leg measured yet, falling back"
    per_call = PER_CALL[pack]
    designs = per_call * max(1, -(-a.min_designs // per_call))
    print(f"PACK={pack}")
    print(f"WIDTH={width if width else ''}")
    print(f"DESIGNS={designs}")
    print(f"WHY={why!r}")
    for r in sorted(rows):
        print(f"# {r[3]}: {r[0]} s/design pack={r[1]} width={r[2] or 'auto'} {r[4]}")


if __name__ == "__main__":
    main()
