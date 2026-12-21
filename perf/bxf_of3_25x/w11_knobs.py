#!/usr/bin/env python3
"""OF3-25X Wave 11 knob launcher: exposes pair_swiglu_ws, bmm_res, trimul_tail, triatt_sdpa_tail, pair_ln knobs."""
import os
import sys
from pathlib import Path

WT = os.environ.get("W11_WT", str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, WT)

import tt_bio.bmm_res as BR
import tt_bio.pair_ln as PLN
import tt_bio.pair_swiglu_ws as PWS
import tt_bio.triatt_sdpa_tail as TAS
import tt_bio.trimul_tail as TT

def _set_int(mod, name, env):
    v = os.environ.get(env)
    if v not in (None, ""):
        setattr(mod, name, int(v))

def _set_bool(mod, name, env):
    v = os.environ.get(env)
    if v not in (None, ""):
        setattr(mod, name, bool(int(v)))

# pair_swiglu_ws
_set_int(PWS, "WS_LN_BLK", "WS_LN_BLK")
_set_bool(PWS, "WS_LN_FAST", "WS_LN_FAST")
_set_bool(PWS, "WFL", "WS_WFL")

# bmm_res
_set_int(BR, "DRAM_TAIL_SPLIT", "BR_DRAM_TAIL_SPLIT")
_set_bool(BR, "WHOLE_CH", "BR_WHOLE_CH")
_set_int(BR, "A_DEPTH", "BR_A_DEPTH")
_set_int(BR, "SPLIT_GROUP", "BR_SPLIT_GROUP")

# trimul_tail (T1 + T2)
_set_bool(TT, "T1_LN_FAST", "T1_LN_FAST")
_set_bool(TT, "T1_HIFI2", "T1_HIFI2")
_set_int(TT, "T1_LN_FUSED", "T1_LN_FUSED")
_set_int(TT, "T1_LN_BATCH", "T1_LN_BATCH")
_set_int(TT, "T1_LN_BLK", "T1_LN_BLK")
_set_int(TT, "T1_GATH_WR", "T1_GATH_WR")
_set_int(TT, "T1_ZPIPE", "T1_ZPIPE")
_set_int(TT, "T1_ZPRE", "T1_ZPRE")
_set_int(TT, "T1_GOUT_FL", "T1_GOUT_FL")
_set_int(TT, "T1_WPAIR_OP", "T1_WPAIR_OP")
_set_bool(TT, "T1_H_OUTER", "T1_H_OUTER")
_set_bool(TT, "T1_RR", "T1_RR")
_set_bool(TT, "T1_PSIG_NOSTALL", "T1_PSIG_NOSTALL")
_set_bool(TT, "T1_DBL_OUT", "T1_DBL_OUT")
_set_bool(TT, "T1_DIRECT_L1_A", "T1_DIRECT_L1_A")
_set_int(TT, "T1_WSTREAM", "T1_WSTREAM")
if os.environ.get("T1_L1_OUTPUT") is not None:
    TT.T1_L1_OUTPUT = os.environ["T1_L1_OUTPUT"]
if os.environ.get("T1_NB_VAL"):
    val = int(os.environ["T1_NB_VAL"])
    TT.GIN_MOVE_NB = val
    TT.T1_NB = {**dict(TT.T1_NB), (4, 8, 4): val, (4, 16, 4): val, (8, 16, 8): val, (12, 16, 12): val}

_set_bool(TT, "T2_STAGE_DBL", "T2_STAGE_DBL")
_set_bool(TT, "T2_WOVERLAP", "T2_WOVERLAP")
_set_bool(TT, "T2_LN_FAST", "T2_LN_FAST")
_set_bool(TT, "T2_LN_BATCH", "T2_LN_BATCH")
_set_int(TT, "T2_LN_BLK", "T2_LN_BLK")
_set_int(TT, "T2_LN_FUSED", "T2_LN_FUSED")
_set_int(TT, "T2_RD_GZ", "T2_RD_GZ")
_set_int(TT, "T2_XPACE", "T2_XPACE")
_set_int(TT, "T2_GPACE", "T2_GPACE")
_set_bool(TT, "T2_PSIG_FIRST", "T2_PSIG_FIRST")

# triatt_sdpa_tail
_set_int(TAS, "Q_CHUNK_OVERRIDE", "TA_Q_CHUNK")
_set_int(TAS, "K_BUF_OVERRIDE", "TA_K_BUF")
_set_int(TAS, "ZT_R_OVERRIDE", "TA_ZT_R")
_set_int(TAS, "READ_PACE", "TA_READ_PACE")
_set_int(TAS, "SUBEXP_MATH_TILES", "TA_SUBEXP_MATH")
_set_int(TAS, "ZT_NCRISC_TILES", "TA_ZT_NCRISC")
_set_int(TAS, "FAST_RECIP", "TA_FAST_RECIP")
_set_int(TAS, "SUBEXP_SPLIT", "TA_SUBEXP_SPLIT")
_set_int(TAS, "TAIL_STREAMING", "TA_TAIL_STREAMING")

# pair_ln
_set_int(PLN, "HM_SPLIT", "PLN_HM_SPLIT")
_set_int(PLN, "RB", "PLN_RB")
_set_int(PLN, "W_BATCH", "PLN_WB")
_set_int(PLN, "CMP_BATCH", "PLN_CB")
_set_int(PLN, "R_PACE", "PLN_R_PACE")
_set_int(PLN, "HM_U_STRIDE", "PLN_U_STRIDE")

import importlib.util
spec = importlib.util.spec_from_file_location("ab_levers", str(Path(WT) / "perf/bxf_of3_25x/ab_levers.py"))
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
mod.main()
if os.environ.get("W11_PRINT_STATS") == "1":
    print("STATS_T1", TT.T1_STATS, "WS", TT.T1_WS_STATS, "T2", TT.T2_STATS, "BR", BR.STATS, "BR_WC", BR.WHOLE_CH_STATS, "PLN", PLN.STATS, "TAS", TAS.STATS, flush=True)
