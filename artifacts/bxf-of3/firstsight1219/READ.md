# firstsight1219 read (.33, c0 fast / c19 normal, AICLK median 1350 every arm, first job excluded)

Every a3m loses its last 48 (pair 1) or 112 (pair 2) rows in both arms, so each depth is new to both trees.
U = c93b9e781 (main + msaup), P = 53c145250 (+ whole-tile PWA rows). Order: cut48 U1 then P1, cut112 P2 then U2.
The chip shares one TT_METAL_CACHE across trees, so the second arm of each pair reuses kernels the first built.

| mode | U1 cut48 (1st) | P1 cut48 (2nd) | P2 cut112 (1st) | U2 cut112 (2nd) |
|---|---|---|---|---|
| fast   | 15.739 | 11.261 | 14.157 | 12.752 |
| normal | 16.538 | 12.120 | 14.795 | 13.376 |

Atom digests U == P per target in both pairs, both modes.

Counterbalanced (U/P = p*q in pair 1, p/q in pair 2): P is 1.122x fast, 1.112x normal at first sight;
the first arm on a new depth pays q = 1.246x / 1.240x whichever tree it is. P >= U at first sight, so the
fix does not trade warm speed for compile time.
