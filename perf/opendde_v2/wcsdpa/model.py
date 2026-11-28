#!/usr/bin/env python3
"""Card-free cycle model of the trunk triangle-attention SDPA on one Blackhole chip.

A core runs `iters` (batch row, q chunk) iterations per call, each a block of `tiles` 32x32 score tiles:

    call cycles = iters * (F + tiles * c)

F is the fixed cost per iteration (`triatt_sdpa.SPLIT_Q_ITER_ROWS`: 80 q rows at 1024 keys on Blackhole, i.e. 80
score tiles; fitted on a p150a and re-checked on a p300), c the cost per score tile. Both are calibrated on the
1024 census call; the 512 and 256 cells then give their own c with the same F. Floors: the SFPU exponential
(88 cycles a tile, Wormhole zq5: 22.5 us per 256 tiles at 1 GHz, Blackhole unmeasured), two HiFi2 tile
matmuls (20 each, from the LoFi A/B: -5.5 % a call for one phase of each), and the DRAM bytes at 435 GB/s.

    python3 perf/opendde-v2/wcsdpa/model.py
"""
CORES, MHZ, CALLS, HEADS = 110, 1350.0, 960, 16
F_TILES = 80                      # fixed cost per iteration, in score tiles (Blackhole)
EXP, MAC = 88.0, 20.0             # cycles per score tile
PEAK_GBPS = 435.2
# size: (fold seconds today, q chunk tiles, k tiles, q chunks (padded), batch split)
CELLS = {1024: (34.8, 6, 32, 6, 1), 512: (4.16, 16, 16, 1, 6), 256: (0.76, 8, 8, 1, 6)}


def cell(S, fold_s, qt, kt, qn, bpf):
    iters = -(-S // bpf)
    tiles = qt * kt
    cyc = fold_s / CALLS * MHZ * 1e6 / iters                      # cycles per iteration
    return dict(S=S, iters=iters, tiles=tiles, cyc=cyc, lit=HEADS * qn * bpf)


def main():
    c1024 = cell(1024, *CELLS[1024])
    c = c1024["cyc"] / (c1024["tiles"] + F_TILES)
    F = F_TILES * c
    print(f"calibration (1024): {c1024['cyc']:.0f} cycles/iteration, F {F:.0f}, c {c:.1f} cycles/score tile")
    to_s = lambda cycles: cycles / (MHZ * 1e6) * CALLS
    for S, spec in CELLS.items():
        m = cell(S, *spec)
        cs = (m["cyc"] - F) / m["tiles"]
        score_tiles = S * HEADS * (S // 32) ** 2                  # useful score tiles per call
        even = score_tiles / CORES                                # per core, every core lit, no padded rows
        iters_even = m["iters"] * (even / (m["iters"] * m["tiles"]))
        floor_exp = to_s(even * EXP)
        floor_math = to_s(even * (EXP + 2 * MAC))
        floor_dram = (4 * S * HEADS * S * 32 * 2 + HEADS * S * S * 2) / (PEAK_GBPS * 1e9) * CALLS
        rows = [("today", m["iters"] * (F + m["tiles"] * cs)),
                ("F halved", m["iters"] * (F / 2 + m["tiles"] * cs)),
                ("F removed", m["iters"] * m["tiles"] * cs),
                ("every core lit, no padded rows", m["iters"] * F + even * cs),
                ("one-pass softmax (c x 0.76, WH zq5/zq6)", m["iters"] * (F + m["tiles"] * cs * 0.76)),
                ("all three", even * cs * 0.76)]
        print(f"\n{S}: {m['lit']} of {CORES} cores lit, {m['iters']} iterations x {m['tiles']} tiles, "
              f"{m['cyc']:.0f} cycles/iteration, c {cs:.0f}, F share {F / m['cyc']:.0%}")
        print(f"  floors: exp only {floor_exp:.2f} s, exp + 2 matmuls {floor_math:.2f} s, DRAM {floor_dram:.2f} s")
        for name, cyc in rows:
            print(f"  {name:42s} {to_s(cyc):6.2f} s  ({to_s(cyc) - m_s(m, F, cs, to_s):+.2f})")


def m_s(m, F, cs, to_s):
    return to_s(m["iters"] * (F + m["tiles"] * cs))


if __name__ == "__main__":
    main()
