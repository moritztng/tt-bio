"""The RFD3 knob table the gap_* scripts share: arm token -> env flag the model reads at import."""
import hashlib
import os

ENV_KNOBS = {"gsm": "RFD3_GATHERED_SOFTMAX", "bs": "RFD3_BLOCK_SPARSE",
             "pzc": "RFD3_PROCESS_Z_COLLAPSE", "fgrid": "RFD3_FAST_GRID",
             "asdpa": "RFD3_ATOM_SDPA", "tb8": "RFD3_TRANSITION_B8",
             "dsdpa": "RFD3_DIT_SDPA", "hifi2": "RFD3_HIFI2", "sf": "RFD3_SIGMOID_FOLD",
             "rs": "RFD3_RESIDENT_STEP", "pws": "RFD3_PAIR_WS", "kd": "RFD3_ATTN_KDTREE",
             "pwb8": "RFD3_PAIR_WS_B8", "at": "RFD3_ATTN_THREAD", "dpb": "RFD3_DPB",
             "apb": "RFD3_ATOM_PB_FUSED", "pdpb": "RFD3_PF_DPB", "css": "RFD3_CSS",
             "pwr": "RFD3_PAIR_WS_RESID", "qkh": "RFD3_QKV_HEADS",
             "gch": "RFD3_GCA_HEADS", "gcaf": "RFD3_GCA_FUSED", "pwlo": "RFD3_PAIR_WS_LOFI", "pwlut": "RFD3_PAIR_WS_LUT2", "pzg": "RFD3_PZ_GATHER", "pzs": "RFD3_PZ_SPREAD", "dknn": "RFD3_DKNN", "shoist": "RFD3_DIT_SHOIST", "shdef": "RFD3_DIT_SHOIST_DEF", "shb8": "RFD3_DIT_SHOIST_B8",
             "pza": "RFD3_PZ_ADDCMUL", "psd": "RFD3_PF_SDPA", "pps": "RFD3_PAIR_WS_PSILU", "dkm": "RFD3_DKNN_MOVERS",
             "gfq": "RFD3_GCA_FLAT_Q", "gar": "RFD3_GCA_ATOM_ROWS",
             "dkst": "RFD3_DKNN_STATIC", "dkcb": "RFD3_DKNN_CBOX", "dkcbb": "RFD3_DKNN_CBOX_BOX", "pmemo": "RFD3_PAIR_MEMO",
             "rmsb": "RFD3_PF_RMSB", "dkar": "RFD3_DKNN_ASYNC_READ", "pzr": "RFD3_PZ_ROWS",
             "mm2d": "RFD3_DIT_MM2D", "mm2l": "RFD3_DIT_MM2D_L1",
             "pllg": "RFD3_PLL_GATHER", "plli": "RFD3_PLL_INIT_TABLE", "dqh": "RFD3_DIT_QKV_HEADS",
             "dgs": "RFD3_DIT_SDPA_GEN", "dgsm": "RFD3_DIT_SDPA_MP", "dsw": "RFD3_DIT_SWIGLU",
             "dmmg": "RFD3_DIT_MMG", "mmgp": "RFD3_DIT_MMG_PAD", "dmct": "RFD3_DIT_MCAST_T", "dmco": "RFD3_DIT_MCAST_O",
             "dmct8": "RFD3_DIT_MCAST_T8",
             "amp": "RFD3_ATOM_SDPA_MP", "apbs": "RFD3_ATOM_PB_SCALE",
             "shpcw": "RFD3_DIT_SHOIST_PCWH", "shpcw2": "RFD3_DIT_SHOIST_PCWH2",
             "mwf": "RFD3_MASKW_FAST", "dql1": "RFD3_DIT_QKV_L1", "dk7": "RFD3_DIT_SDPA_K704", "pchain": "RFD3_PAIR_CHAIN",
             "pch2": "RFD3_PAIR_CHAIN_H2", "pche2": "RFD3_PAIR_CHAIN_ELH2",
             "pchl": "RFD3_PAIR_CHAIN_LOFI",
             "rnaa": "RFD3_RMSNORM_ADDCMUL_AT",
             "sasdpa4": "RFD3_SPARSE_ATOM_SDPA_V4",
             "dpbsf": "RFD3_DPB_SF",
             "packtiled": "RFD3_PACK_TILED",
             "pchv2": "RFD3_PAIR_CHAIN_V2",
             "pchv2f": "RFD3_PAIR_CHAIN_V2_FAST",
             "shasym": "RFD3_DIT_SHOIST_ASYM",
             "mmgres": "RFD3_DIT_MMGRES"}


def file_stem(arm):
    """Return a filesystem-safe stem for an arm string (hashes arms >180 chars to avoid ENAMETOOLONG)."""
    if len(arm) <= 180:
        return arm
    return "%s__%s" % (arm[:120], hashlib.sha1(arm.encode()).hexdigest()[:12])


def apply(arm):
    """Set every knob: on if named in the '+'-joined ARM, off otherwise. Call before tt_bio.rfd3 loads."""
    on = set(arm.split("+")) if arm else set()
    for k, env in ENV_KNOBS.items():
        os.environ[env] = "1" if k in on else "0"
    return on
