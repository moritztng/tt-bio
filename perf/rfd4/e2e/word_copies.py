#!/usr/bin/env python3
"""What the BRISC word loops of an RFD4 design cost, priced from the pair build gather.

rfn-wh-token replaced 12,288 word copies a unit in pair_build's reader by NOC reads and a 352 design got 0.42 s
shorter. Every other loop over a `volatile tt_l1_ptr` in a kernel the design launches is listed here with the words
it moves on one core in one launch (cores run in parallel, so that is what the launch waits for) and priced at the
two rates that cell gave: 9.1 ns a word (stage cell: 10.1 us a tile x 12 tiles over 13,312 stores) and 11.0 ns
(program A/B: 7.249 ms over 53.8 units x 12,288 words). The price is an upper bound: it assumes the loop sits on the
program's critical path, which holds for a byte-bound program and not for a compute-bound one.

    python perf/rfd4/e2e/word_copies.py [--n 352] [--cores 72] [--json out.json]
"""
import argparse, json

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=352)
ap.add_argument("--kt", type=int, default=12, help="channel tiles of z (c_z / 32)")
ap.add_argument("--cores", type=int, default=72)
ap.add_argument("--json")
A = ap.parse_args()

NS = (9.1, 11.0)
rows = A.n * (A.n // 32) / A.cores        # z row tiles (one row i, 32 columns j, all channels) a core a launch
tiles = rows * A.kt                       # z tiles a core a launch
PASSES, PAIR = 180, 7                     # trunk passes a design, pair updates a pass

# (site, kernel file, loop, words a core a launch, launches a design, bound of the program, note)
SITES = [
    ("pair build (taken)", "pair_build/reader.cpp", "table gather, 12,288 a unit", rows * 12288, 60, "bytes",
     "rfn-wh-token: -0.418 s measured"),
    ("pair build", "pair_build/reader.cpp", "scale tile, 1,024 a unit", rows * 1024, 60, "bytes", "stays"),
    ("outer_residual", "outer_residual/reader.cpp", "pj row into row 0, 16 a tile", tiles * 16, PASSES * PAIR, "bytes", ""),
    ("outer_residual", "outer_residual/writer.cpp", "statistics page, 64 a row tile", rows * 64, PASSES * PAIR, "bytes",
     "plus one write barrier a page"),
    ("outer_residual", "outer_residual/reader.cpp", "eps tile, once", 1024, PASSES * PAIR, "bytes", ""),
    ("triangle T1", "trimul_in_t1/reader.cpp", "statistics spread, 64 a row tile", rows * 64, PASSES * PAIR * 2, "compute",
     "all I/O out saves 0.10 ms of 3.16 (WH-PAIR 2)"),
    ("triangle T1", "trimul_in_t1/reader.cpp", "mask row, 16 a row tile", rows * 16, PASSES * PAIR * 2, "compute",
     "absent under trimul_t1_fgmask"),
    ("triangle T1", "trimul_in_t1/reader.cpp", "eps tile, once", 1024, PASSES * PAIR * 2, "compute", ""),
    ("triangle tail", "trimul_tail_res/reader.cpp", "mask row, 16 a row tile", rows * 16, PASSES * PAIR * 2, "compute",
     "writes out save 0 (WH-PAIR 2)"),
    ("triangle tail", "trimul_tail_res/writer.cpp", "statistics page, 64 a row tile", rows * 64, PASSES * PAIR, "compute",
     "the tail before a T1 only"),
    ("triangle tail", "trimul_tail_res/reader_ln.cpp", "eps tile, once", 1024, PASSES * PAIR * 2, "compute", ""),
    ("pair transition", "pair_swiglu_ws/reader.cpp", "eps tile, once", 1024, PASSES * PAIR, "compute", ""),
    ("pair-to-token bias", "pair_bias_rms/reader.cpp", "ones tile, once", 512, 180, "bytes", ""),
]
out = []
for site, f, loop, words, launches, bound, note in SITES:
    lo, hi = (words * launches * ns * 1e-9 for ns in NS)
    out.append({"site": site, "kernel": f, "loop": loop, "words_core_launch": round(words), "launches": launches,
                "us_launch": [round(words * ns * 1e-3, 1) for ns in NS], "s_design": [round(lo, 3), round(hi, 3)],
                "bound": bound, "note": note})
print(f"n {A.n}, {A.cores} cores: {rows:.1f} z row tiles and {tiles:.0f} z tiles a core a launch")
for r in out:
    print(f'{r["site"]:20s} {r["loop"]:34s} {r["words_core_launch"]:8d} w  x{r["launches"]:5d}  '
          f'{r["us_launch"][0]:7.1f}-{r["us_launch"][1]:<7.1f} us  {r["s_design"][0]:.3f}-{r["s_design"][1]:.3f} s  {r["bound"]}')
if A.json:
    json.dump(out, open(A.json, "w"), indent=1)
