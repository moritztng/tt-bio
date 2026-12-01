"""OpenDDE v2's held-out case list: the fleet's FoldBench set (Mol-1's frozen CASES.json, same truths, same ColabFold
MSAs, already built on qb2 ~/mol1-quality/inputs) re-recipe'd for OpenDDE v2, plus constraint cases without a truth.

    python3 cases.py MOL1_CASES.json OUT.json

Every case gets a run order that interleaves the sets (round robin, smallest token count first within a set), so a
GPU or TT arm cut short is still a stratified sample and the cheap cases land first.
"""
import json, sys
from itertools import zip_longest

RECIPE = {"model": "opendde_v2 (OpenDDE v2) base checkpoint", "N_cycle": 10, "N_step": 200, "N_sample": 5,
          "use_msa": True, "use_template": False, "dtype": "fp32 (upstream default, model_base.py)"}
SEEDS = [42, 66, 101, 2024, 8888]
SEEDS_SELF = [7, 13, 77, 1234, 9999]


def main(src, dst):
    m = json.load(open(src))
    by = {}
    for c in m["paired"]:
        by.setdefault(c["set"], []).append(dict(c))
    for v in by.values():
        v.sort(key=lambda c: (c.get("tokens_est") or 0, c["id"]))
    order = [c for rnd in zip_longest(*(by[s] for s in sorted(by))) for c in rnd if c]
    for i, c in enumerate(order):
        c["order"] = i
    out = {"version": 1, "derived_from": f"{src} (Mol-1 CASES v{m['version']})",
           "seeds": SEEDS, "seeds_self_test": SEEDS_SELF, "recipe_default": RECIPE,
           "headline": None,
           "headline_note": "the drop publishes no benchmark number (README, docs/ grep 2026-11-11): nothing to "
                            "reproduce; upstream-GPU success rates per set are reported instead",
           "paired": order}
    json.dump(out, open(dst, "w"), indent=1)
    print(len(order), {s: len(v) for s, v in sorted(by.items())}, sum(c.get("tokens_est") or 0 for c in order))


if __name__ == "__main__":
    main(*sys.argv[1:3])
