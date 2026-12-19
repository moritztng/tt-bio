# stack3arm1219 read (.33, c0 fast / c19 normal, W A P X X P A, AICLK median 1350 every arm, attempts=1)

A = main 5d1ed24d2 (msaup on main as 17d57ab48), P = A + whole-tile PWA rows (wk/bxf-of3-pwapad-main cf7a9c1a1),
X = P + wk/bxf-hostlap (lookahead lease + shared prefetch, on by default; wk/bxf-of3-pwapad-hl b59551868).
Atom digests identical per target across all seven arms in both modes.

| mode | A | P | X | A/P | A/X |
|---|---|---|---|---|---|
| fast   | 10.942 | 9.616 | 8.387 | 1.138x | 1.305x |
| normal | 11.672 | 10.285 | 9.077 | 1.135x | 1.286x |

Against the LAW 1219AA baseline (rate3arm1219 A, same host, chips and seven targets: 14.527 / 15.099 s/fold,
bar 9.685 / 10.066): X is 1.732x fast / 1.663x normal, under the bar by 1.30 / 0.99 s/fold (cross-cell).
P alone is 9.616 / 10.285: under the fast bar, 0.22 s over the normal bar.
