#!/usr/bin/env python3
"""The one-pass softmax family in the triangle-attention SDPA, priced from the instrument arms (zone runs 2-4).

Card-free: the numbers below are the measured medians (cycles an iteration, math thread, AICLK 1350) that
`reparse.py --show` prints for qb2 runs zones-4be4b42bc-c1, zones-3dc3dccbd-c3 and zones-96af27b14-c3.

    saving = (1 - FALLBACK) x (MAX + SUBEXP - growth - extra) - guard        [cycles an iteration]
    seconds = saving / period x today

`growth` is the measured period growth of the arm that carries the lever's QK stage, `extra` the lever's own work
that no arm carries yet (ESTIMATED), `guard` the shift guard (ESTIMATED, model.py), FALLBACK the share of
iterations the norm bound cannot prove safe (census).
"""
FALLBACK, NORM_TILE, FOLD_MS, CALLS = 0.075, 70.0, 0.1, 960
#        today s, period, MAX + SUBEXP, q tile rows, score tiles
SIZES = {1024: (34.8, 49946, 23050, 6, 192), 512: (4.16, 73629, 30906, 16, 256)}
BAR = {1024: 8.3, 512: 1.05}                       # a third of the target saving
#        lever: (growth at 1024, at 512), (extra a score tile lo, hi), kill line as written, what was measured
ARMS = {
    "G   exp + P pack + row-sum pack in QK (:QKEXPPT)": ((10537, 14090), (0, 0), "growth <= 7.1k", "10.5k"),
    "G2  exp + P pack in QK, row sum in PV (:QKEXPPT+QKNOSUM)": ((5303, 6922), (8, 16), "growth <= 4.0k", "5.3k"),
    "H   fused in DST, exp on math thread (:QKEXP, its packs hide)": ((16105, 21424), (26, 26), "exp ~41 a tile", "84"),
    "H'  fused in DST, exp on pack thread (:QKEXPPT+QKNOPACK)": ((511, 526), (26, 26), "QK zone <= 19.3k", "17.6k"),
}
for name, (growth, extra, line, got) in ARMS.items():
    out = []
    for (S, (today, period, gone, rows, tiles)), g in zip(SIZES.items(), growth):
        guard = NORM_TILE * (rows + tiles / rows) + FOLD_MS * 1e-3 * CALLS / today * period
        s = [((1 - FALLBACK) * (gone - g - e * tiles) - guard) / period * today for e in extra]
        out.append(f"{S}: {-max(s):+.2f}..{-min(s):+.2f} s (bar -{BAR[S]})" if s[0] != s[1] else
                   f"{S}: {-s[0]:+.2f} s (bar -{BAR[S]})")
    print(f"{name}\n    {'   '.join(out)}   line {line}, measured {got}")
