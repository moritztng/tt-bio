"""How many channel groups does T1 actually run IN THE FOLD, per width?

`t1_plan_dump.py` prints the static plan. It does not answer the live question, because the
candidate stack carries `trimul_t1_il4` (cut row tiles below the plan's, only where `balance_split`
says the units divide evenly over the cores) and `trimul_t1_il4g` (re-group at those narrower rows).
The static table says c_z=448 with bfp8 weights takes 4 groups at 8 rows but only 2 at 4 rows, so
whether the fold moves the pair tensor four times or twice is decided by a runtime balance check.

This wraps `t1_layout` to tally (key, w8, rows, launches) over a real fold, then runs `rate.py`
unchanged underneath, so the tally and the s/fold come from the same process.

Run pinned on one Blackhole chip. Arguments after `--` go to rate.py verbatim.
"""
from __future__ import annotations

import collections
import json
import os
import runpy
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

if "--" not in sys.argv:
    raise SystemExit("usage: t1_groups_infold.py --tally-out FILE -- <rate.py args>")
cut = sys.argv.index("--")
mine, rate_args = sys.argv[1:cut], sys.argv[cut + 1:]
tally_out = Path(mine[mine.index("--tally-out") + 1])

# rate.py sets TT_BIO_LEVERS from --levers before the model loads; do the same here so the import
# below sees the same set the fold will run under.
if "--levers" in rate_args:
    os.environ["TT_BIO_LEVERS"] = rate_args[rate_args.index("--levers") + 1]

from tt_bio import trimul_tail as TT1  # noqa: E402

TALLY: collections.Counter = collections.Counter()
_orig_layout = TT1.t1_layout


def _spy(key, w8=False, lnpass=False, il=None, mask=True, nb=None, groups=None):
    lay = _orig_layout(key, w8, lnpass, il, mask, nb, groups)
    TALLY[(tuple(key), bool(w8), il, len(lay))] += 1
    return lay


TT1.t1_layout = _spy

sys.argv = ["rate.py"] + rate_args
rc = 0
try:
    runpy.run_path(str(REPO / "perf" / "bxf_mol1" / "rate.py"), run_name="__main__")
except SystemExit as e:
    rc = e.code or 0

rows = [{"key": list(k[0]), "w8": k[1], "rows_il": k[2], "launches": k[3], "calls": n}
        for k, n in sorted(TALLY.items(), key=lambda kv: (-kv[1], str(kv[0])))]
tally_out.parent.mkdir(parents=True, exist_ok=True)
tally_out.write_text(json.dumps({"levers": os.environ.get("TT_BIO_LEVERS", ""), "rows": rows}, indent=1))
print("\n=== T1 LAYOUT TALLY (key, w8, rows, launches) ===", flush=True)
for r in rows:
    print(f"  c_z={r['key'][0] * 32:3d} w8={int(r['w8'])} rows={r['rows_il']} "
          f"LAUNCHES={r['launches']}  calls={r['calls']}", flush=True)
sys.exit(rc)
