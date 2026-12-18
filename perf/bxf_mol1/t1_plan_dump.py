"""How many times does T1 read the pair tensor, per width, in Mol-1's real configuration?

Section 2h of state/bxf/MOL1.md assumed Mol-1's c_z=320 T1 ran two channel groups and that the
`trimul_t1w8` lever would collapse it to one. That was wrong twice over: `size_levers()` already
adds `trimul_t1w8` to Mol-1's normal mode on Blackhole from 512 padded tokens, and an in-fold A/B
with `+trimul_t1w8` reproduced the baseline digest exactly. So the pass was never there to remove.

This prints the plan the kernel actually takes, for both of Mol-1's trimul widths, with and without
bfp8 weights, plus the circular-buffer bytes behind each choice. Channel groups are what cost a
re-read of `x`, so `groups` IS the pass count over the pair tensor.

Run pinned on one Blackhole chip (TT_VISIBLE_DEVICES / TT_BIO_LEASE_CARDS).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import tt_bio.tenstorrent as T  # noqa: E402  (sets up ttnn env)
from tt_bio import trimul_tail as TT1  # noqa: E402

# Mol-1's TriangleMultiplication runs hidden == c_z, so the key is (c_z/32, 2*c_z/32, c_z/32).
WIDTHS = (320, 448)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()

    dev = T.get_device()  # noqa: F841  (t1_fit reads the allocator through the open device)
    l1 = T._l1_bank_bytes()
    budget = 0.85 * l1
    print(f"L1 per bank = {l1} B, plan budget = {budget:.0f} B", flush=True)

    rows = []
    for c_z in WIDTHS:
        kt = c_z // 32
        key = (kt, 2 * c_z // 32, kt)
        for w8 in (False, True):
            plan = TT1.t1_plan(key, w8)
            fit = TT1.t1_fit(key, w8, l1)
            groups, il = plan
            layout = TT1.t1_layout(key, w8=w8, lnpass=True)
            # why not fewer groups: the CB bytes each smaller group would need
            why = []
            for g in range(1, groups):
                if (2 * c_z // 32) % g:
                    continue
                for cand_il in (32, 16, 8):
                    nb = TT1.t1_cb_bytes(*key, True, nb=TT1.GIN_MOVE_NB, w8=w8, plan=(g, cand_il))
                    why.append({"groups": g, "il": cand_il, "cb_bytes": int(nb),
                                "fits": bool(nb <= budget)})
            # The live stack carries trimul_t1_il4 + trimul_t1_il4g, which cut row tiles below the plan's
            # and then re-group. Print what the fold would actually run at each narrower row count.
            narrow = []
            TT1.T1_REGROUP = 1   # the lever's own knob: ask for the regroup without a fold's env
            for cand_il in (8, 4, 2):
                ent = {"il": cand_il, "regroup": TT1.t1_regroup(key, w8, cand_il), "groups_cb": []}
                for g in range(1, groups + 1):
                    if (2 * c_z // 32) % g:
                        continue
                    nb = TT1.t1_cb_bytes(*key, True, nb=TT1.GIN_MOVE_NB, w8=w8, il=cand_il, plan=(g, cand_il))
                    ent["groups_cb"].append({"groups": g, "cb_bytes": int(nb), "fits": bool(nb <= budget),
                                             "fits_real_l1": bool(nb <= l1)})
                narrow.append(ent)
            TT1.T1_REGROUP = 0
            row = {"c_z": c_z, "key": list(key), "w8": w8, "plan": list(plan), "fit": list(fit) if fit else None,
                   "narrow_rows": narrow,
                   "launches": len(layout), "layout": [list(x) for x in layout],
                   "cb_bytes_at_plan": int(TT1.t1_cb_bytes(*key, True, nb=TT1.GIN_MOVE_NB, w8=w8, plan=plan)),
                   "smaller_group_options": why}
            rows.append(row)
            print(f"  c_z={c_z:3d} w8={int(w8)} key={key} plan={plan} launches={len(layout)} "
                  f"cb={row['cb_bytes_at_plan']} ({100.0 * row['cb_bytes_at_plan'] / budget:.0f}% of budget)",
                  flush=True)
            for w in why:
                print(f"      would-be groups={w['groups']} il={w['il']:2d}: {w['cb_bytes']} B "
                      f"{'FITS' if w['fits'] else 'over budget'}", flush=True)
            for ent in narrow:
                cells = " ".join(f"g{c['groups']}={c['cb_bytes']}{'*' if c['fits'] else ('~' if c['fits_real_l1'] else '')}"
                                 for c in ent["groups_cb"])
                print(f"      il={ent['il']:2d} t1_regroup->{ent['regroup']} groups  {cells}", flush=True)

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"l1_bank_bytes": l1, "rows": rows}, indent=1))
    print(f"wrote {a.out}", flush=True)


if __name__ == "__main__":
    main()
