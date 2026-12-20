"""Thin launcher applying T1_OR_* or OR_STATS_* config JSON before invoking bh_promote/fair_fast.py."""
import json, runpy, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

if "--or-cfg" in sys.argv:
    i = sys.argv.index("--or-cfg")
    cfg_json = sys.argv[i + 1]
    del sys.argv[i:i + 2]
    cfg = json.loads(cfg_json)
    from tt_bio import outer_residual as OR, trimul_tail as TT
    kind = cfg.get("kind", "or")
    c = cfg.get("cfg", {})
    if kind == "or":
        TT.T1_OR_RB = int(c.get("rb", 0))
        TT.T1_OR_PJ_DBL = int(c.get("pj_dbl", -1))
        TT.T1_OR_XC_BFP8 = int(c.get("xc_bfp8", 0))
        TT.T1_OR_WR_MODE = int(c.get("wr_mode", 2))
        TT.T1_OR_ZO_OP = int(c.get("zo_op", 0))
        TT.T1_OR_PFID = int(c.get("pfid", 4))
        TT.T1_OR_QFID = int(c.get("qfid", 4))
        TT.T1_OR_NO_PRE = int(c.get("no_pre", 0))
    elif kind == "stats":
        OR._STATS_FAST_ENV = str(int(c.get("stats_fast", 4)))
        OR._GRAN_ENV = str(int(c.get("gran", 4)))
        OR._WFL_ENV = str(int(bool(c.get("wfl", 0))))
        OR._ACC4_ENV = str(int(bool(c.get("acc4", 0))))
        OR._FAST_PJ_ENV = str(int(bool(c.get("fast_pj", 0))))
        OR.STATS_FAST = int(c.get("stats_fast", 4))
        OR.GRAN = int(c.get("gran", 4))
        OR.WRITE_FLUSH = bool(c.get("wfl", 0))
        OR.ACC4 = bool(c.get("acc4", 0))
        OR.FAST_PJ = bool(c.get("fast_pj", 0))

target = ROOT / "perf" / "rfd4" / "bh_promote" / "fair_fast.py"
sys.argv[0] = str(target)
runpy.run_path(str(target), run_name="__main__")
