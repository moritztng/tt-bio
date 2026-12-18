"""By how many bytes does T1's L1 gate refuse a deeper writer pipeline at ESMFold2's key?

Pass-12 context: the `T1_NB` bench knob read as a null on ESMFold2 (`T1_NB=4` 5.598 s, `T1_NB=8`
5.542 s against a 5.492 s closing base), but `t1_dm` falls back to `GIN_MOVE_NB` whenever the deeper
staging misses `0.85 x L1`, so "tried NB=8" may mean "ran NB=2 twice". bxf-mol1's Finding 23 says to
print the planner's own arithmetic before calling a knob spent. This prints, for the fold's exact T1
config, the circular-buffer bytes each NB would need, against both the gate and real L1, and what
`t1_dm` actually returns.

Untimed. Run pinned on one Blackhole chip.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import tt_bio.tenstorrent as T  # noqa: E402
from tt_bio import trimul_tail as TT1  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--key", default="8,16,8")
    a = ap.parse_args()
    key = tuple(int(x) for x in a.key.split(","))

    T.get_device()
    l1 = T._l1_bank_bytes()
    gate = 0.85 * l1
    print(f"key={key} L1/bank={l1} gate={gate:.0f} GIN_MOVE_NB={TT1.GIN_MOVE_NB} "
          f"T1_NB={TT1.T1_NB} T1_SPLIT={TT1.T1_SPLIT}", flush=True)

    rows = []
    for w8 in (True, False):
        for b8 in (True, False):
            for il in (16, None):
                for split in (False, True):
                    for nb in (2, 3, 4, 6, 8):
                        nbytes = TT1.t1_cb_bytes(*key, True, nb=nb, w8=w8, split=split, b8=b8, il=il)
                        rows.append({"w8": w8, "b8": b8, "il": il, "split": split, "nb": nb,
                                     "cb_bytes": int(nbytes),
                                     "pct_gate": round(100.0 * nbytes / gate, 2),
                                     "fits_gate": bool(nbytes <= gate),
                                     "fits_real_l1": bool(nbytes <= l1),
                                     "short_by": int(max(0, nbytes - gate))})
    for r in rows:
        if r["w8"] and r["b8"] and r["il"] == 16:
            print(f"  w8=1 b8=1 il=16 split={int(r['split'])} nb={r['nb']}: {r['cb_bytes']} B "
                  f"({r['pct_gate']}% of gate) gate={'ok' if r['fits_gate'] else 'NO'} "
                  f"real_l1={'ok' if r['fits_real_l1'] else 'NO'}"
                  + (f" short by {r['short_by']} B" if not r["fits_gate"] else ""), flush=True)

    live = {}
    for w8 in (True, False):
        for b8 in (True, False):
            nb, split = TT1.t1_dm(key, True, w8, b8=b8)
            live[f"w8={int(w8)},b8={int(b8)}"] = [int(nb), bool(split)]
            print(f"  t1_dm(w8={int(w8)}, b8={int(b8)}) -> nb={nb} split={split}", flush=True)

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"key": list(key), "l1_bank_bytes": l1, "gate": gate,
                                 "gin_move_nb": TT1.GIN_MOVE_NB, "t1_dm": live, "rows": rows}, indent=1))
    print(f"wrote {a.out}", flush=True)


if __name__ == "__main__":
    main()
