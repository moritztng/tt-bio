"""OpenDDE v2 lever sets and LN_SHARE_WIDE as JSON (card-free; diff two trees to prove the Blackhole sets unchanged).
usage: PYTHONPATH=<tree> python sets.py OUT.json"""
import json, sys
import tt_bio.opendde as O, tt_bio.triatt_ln as TL
d = {k: sorted(getattr(O, k)) for k in ("NORMAL_LEVERS", "BH_NORMAL_LEVERS", "WH_FAST_LEVERS", "BH_FAST_LEVERS")}
d["LN_SHARE_WIDE"] = TL.LN_SHARE_WIDE
json.dump(d, open(sys.argv[1], "w"), indent=0, sort_keys=True)
