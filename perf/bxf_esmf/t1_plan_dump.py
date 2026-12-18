"""What plan does T1 take at ESMFold2's pair width, and by what margin is a cheaper one refused?

Copied from `perf/bxf_mol1/t1_plan_dump.py` on `wk/bxf-mol1` (bxf-mol1 found a c_z=448 plan refused
by 0.93 % of the planner budget while fitting real L1 with room to spare), with the width list moved
to the command line. ESMFold2's TriangleMultiplication runs hidden == c_z == 256, so its key is
(8, 16, 8), the same form Mol-1 uses.

Prints the plan the kernel actually takes per width, the circular-buffer bytes behind it, and for
every cheaper group/IL choice the bytes it WOULD need against both 0.85 x L1 (the planner budget)
and real L1, so a near miss shows up as a number instead of a refusal.

Run pinned on one Blackhole chip (TT_VISIBLE_DEVICES / TT_BIO_LEASE_CARDS). Untimed: no fold runs.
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



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--widths", default="256",
                    help="comma-separated c_z values; key is (c_z/32, 2*c_z/32, c_z/32)")
    a = ap.parse_args()

    dev = T.get_device()  # noqa: F841  (t1_fit reads the allocator through the open device)
    l1 = T._l1_bank_bytes()
    budget = 0.85 * l1
    print(f"L1 per bank = {l1} B, plan budget = {budget:.0f} B", flush=True)

    rows = []
    for c_z in [int(x) for x in a.widths.split(",") if x.strip()]:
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
