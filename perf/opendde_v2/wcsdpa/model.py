#!/usr/bin/env python3
"""Cycle model of the trunk triangle-attention SDPA on one Blackhole chip, from the zone run (zones.py, reparse.py).

A core runs (batch row, q chunk) iterations. Measured on qb2 at 1350 MHz in-call (math thread, 2304 iterations an
arm), one iteration costs

    period = F + A x q tile rows + C x score tiles,   F 1.0k, A 950, C 225 cycles

which hits the four plain arms within 0.2 %. The first version of this file calibrated F = 14.1k from
`SPLIT_Q_ITER_ROWS`; the zones put it at 1.0k, so cutting the fixed cost is worth 2 % at 1024, not 29 %.

Prediction for a one-pass softmax (exp in DST after the QK matmul, one pack, no max and no subtraction pass):
period - MAX - SUBEXP + exp, with the exp at what removing it saved (low) or at Wormhole's 88 cycles a tile (high).

    python3 perf/opendde-v2/wcsdpa/model.py
"""
F, A, C = 1000.0, 950.0, 225.0
EXP_WH = 88.0
BAR_1024_S = 8.3                  # a third of the target saving (34.8 -> 10 s)
# size: fold s today, q tile rows, score tiles, measured period, QK, MAX, SUBEXP, PV, tail, period without the exp
ARMS = {1024: (34.8, 6, 192, 49939, 17114, 2370, 20680, 6520, 2726, 42033),
        512: (4.16, 16, 256, 73800, 27482, 4524, 26381, 8518, 6251, 63640),
        256: (0.76, 8, 64, 23001, 8628, 1195, 7039, 2138, 3456, None)}


def main():
    for S, (today, rows, tiles, period, qk, mx, subexp, pv, tail, no_exp) in ARMS.items():
        fit = F + A * rows + C * tiles
        sec = lambda cyc: today * cyc / period   # noqa: E731
        exp = period - no_exp if no_exp else 41.0 * tiles          # 256 has no exp-removed arm: 41 a tile as measured
        lo, hi = period - mx - subexp + exp, period - mx - subexp + EXP_WH * tiles
        print(f"{S}: period {period} (fit {fit:.0f}, {fit / period - 1:+.1%}); fixed {F / period:.0%}, per q row "
              f"{A * rows / period:.0%}, per score tile {C * tiles / period:.0%}")
        print(f"  s a fold: QK {sec(qk):.2f}  MAX {sec(mx):.2f}  SUBEXP {sec(subexp):.2f} (exp {sec(exp):.2f}, "
              f"{exp / tiles:.0f} cycles a tile)  PV {sec(pv):.2f}  tail {sec(tail):.2f}")
        print(f"  fixed cost removed: {today - sec(F):.2f} s ({-sec(F):+.2f})")
        print(f"  one-pass softmax: {sec(lo):.2f} .. {sec(hi):.2f} s ({sec(lo) - today:+.2f} .. {sec(hi) - today:+.2f})")
        if S == 1024:
            need = BAR_1024_S / today * period
            print(f"  kill line: QK(:QKEXP) - QK(plain) <= {mx + subexp - need:.0f} cycles an iteration "
                  f"({(mx + subexp - need) / tiles:.0f} a score tile) for {-BAR_1024_S} s")


if __name__ == "__main__":
    main()
