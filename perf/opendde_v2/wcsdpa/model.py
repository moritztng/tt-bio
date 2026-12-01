#!/usr/bin/env python3
"""Cycle model of the trunk triangle-attention SDPA on one Blackhole chip, from the zone run (zones.py, reparse.py).

A core runs (batch row, q chunk) iterations. Measured on qb2 at 1350 MHz in-call (math thread, 2304 iterations an
arm), one iteration costs

    period = F + A x q tile rows + C x score tiles,   F 1.0k, A 950, C 225 cycles

which hits the four plain arms within 0.2 %. The first version of this file calibrated F = 14.1k from
`SPLIT_Q_ITER_ROWS`; the zones put it at 1.0k, so cutting the fixed cost is worth 2 % at 1024, not 29 %.

Prediction for a one-pass softmax (exp in DST after the QK matmul, one pack, no max and no subtraction pass):
period - MAX - SUBEXP + exp + GUARD, with the exp at what removing it saved (low) or at Wormhole's 88 cycles a tile
(high). GUARD is what an exact shift costs. The kernel's exponential (Schraudolph, 2.1 cycles a vector) is valid on
[-88, 0.72] only, so the shift must be a true upper bound of the row max. The cheapest one that the census supports
is one scalar an iteration, max|q| max|k|, loaded into the exponential's constant: two norm passes on the core
(K tiles and q tiles, a self-matmul, a pack and a max each, ~70 cycles a tile, estimated) and max_k(bias) folded
into the resident bias by two ttnn ops a call (0.1 ms assumed: SOL.md prices dispatch under 20 us an op, the rest
is launching two programs over the bias; not measured). A bound
from the weights alone (LayerNorm radius x operator norm) would be free and is 44..10023 against a needed 32.

    python3 perf/opendde_v2/wcsdpa/model.py
"""
F, A, C = 1000.0, 950.0, 225.0
EXP_WH = 88.0
NORM_TILE, FOLD_MS, CALLS = 70.0, 0.1, 960          # guard: cycles a q or K tile, host fold a call, calls a fold
FALLBACK = 0.075                  # share of iterations whose bound fails s < 32 and run two-pass (census: 2 % at 256 in
                                  # recycle 1, 6 % in its last blocks, 2.9 % in the first blocks at 512; 5-10 % assumed at 1024)
BAR_1024_S = 8.3                  # a third of the target saving (34.8 -> 10 s)
# size: fold s today, q tile rows, score tiles, measured period, QK, MAX, SUBEXP, PV, tail, period without the exp
# (K tile rows = score tiles / q tile rows)
ARMS = {1024: (34.8, 6, 192, 49939, 17114, 2370, 20680, 6520, 2726, 42033),
        512: (4.16, 16, 256, 73800, 27482, 4524, 26381, 8518, 6251, 63640),
        256: (0.76, 8, 64, 23001, 8628, 1195, 7039, 2138, 3456, None)}


def main():
    for S, (today, rows, tiles, period, qk, mx, subexp, pv, tail, no_exp) in ARMS.items():
        fit = F + A * rows + C * tiles
        sec = lambda cyc: today * cyc / period   # noqa: E731
        exp = period - no_exp if no_exp else 41.0 * tiles          # 256 has no exp-removed arm: 41 a tile as measured
        guard = NORM_TILE * (rows + tiles / rows) + FOLD_MS * 1e-3 * CALLS / today * period
        one = lambda e: period + guard + (1 - FALLBACK) * (e - mx - subexp)   # noqa: E731
        lo, hi = one(exp), one(EXP_WH * tiles)
        print(f"{S}: period {period} (fit {fit:.0f}, {fit / period - 1:+.1%}); fixed {F / period:.0%}, per q row "
              f"{A * rows / period:.0%}, per score tile {C * tiles / period:.0%}")
        print(f"  s a fold: QK {sec(qk):.2f}  MAX {sec(mx):.2f}  SUBEXP {sec(subexp):.2f} (exp {sec(exp):.2f}, "
              f"{exp / tiles:.0f} cycles a tile)  PV {sec(pv):.2f}  tail {sec(tail):.2f}")
        print(f"  fixed cost removed: {today - sec(F):.2f} s ({-sec(F):+.2f})")
        print(f"  one-pass softmax, exact guard {guard:.0f} cycles an iteration: {sec(lo):.2f} .. {sec(hi):.2f} s "
              f"({sec(lo) - today:+.2f} .. {sec(hi) - today:+.2f})")
        if S == 1024:
            need = BAR_1024_S / today * period
            line = mx + subexp - (guard + need) / (1 - FALLBACK)
            print(f"  kill line: QK(one-pass arm) - QK(plain) <= {line:.0f} cycles an iteration "
                  f"({line / tiles:.0f} a score tile) for {-BAR_1024_S} s, the cheaper of :QKEXP and :QKEXPPT")


if __name__ == "__main__":
    main()
