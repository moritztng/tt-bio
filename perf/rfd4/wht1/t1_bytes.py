"""Compulsory DRAM bytes of one T1 call on Wormhole, counted from the shipped kernel's own tensors.

Card-free. `python3 -I t1_bytes.py` prints the table; `--out PATH` also writes it as JSON.

Why this exists: it checks `ceiling.py::wh_floor`'s `t1` dataflow term against the shipped kernel's own
tensors. The answer is that the term is right. RFD4's pair key `(12, 16, 12)` plans ONE channel group under
`trimul_t1w8` (`T1_PLANS_W8`, and `trimul_t1w8` is in the Wormhole normal set), so `z` is read once and no
`xn` crosses DRAM. Read `T1_PLANS_W8`, not `T1_PLANS`: the shipped plan is the one the lever set selects.
The `groups=2` rows below are what it would cost if a size ever ran the two-group plan. See state/rfn/WH-T1.md.

The gather is NOT added on top of the bytes here. `abl4` measured the writer gather as net negative to remove
(9.51 / 9.60 / 9.39 ms without it against 8.58 with): it is how the writes are issued, not extra time.
"""
import argparse
import json
import pathlib

# Wormhole measured roofs, same cells as ceiling.py (rfn-wh-bytes bres352 arms, .108, AICLK 1000 MHz).
READ_BS, WRITE_BS, LAUNCH_S = 248e9, 208e9, 45e-6
BF16, BFP8 = 2.0, 1.0625           # bytes an element (bfp8_b carries one exponent byte per 16 datums)
N, P, CT, NG = 352, 384, 256, 384  # pair rows a side, c_z, hidden, g_out width (RFD4 key (12, 16, 12))
CALLS_PASS, PASSES = 14, 180       # tri_in + tri_out, 7 each a pass


def t1_call_bytes(groups=2, xn_dram=True, xn_bytes=BF16, ab_bytes=BFP8, g_bytes=BFP8, z_bytes=BF16, n=N):
    """Bytes one T1 call moves for ONE design, split by tensor.

    groups: channel groups (`t1_plan`); 2 for RFD4 c_z 384 under `trimul_t1w8`.
    xn_dram: `T1_LN1` keeps the LayerNorm output in DRAM between groups (group 0 writes, the rest read it).
             With it off every group re-reads `z` and redoes the LN apply instead.
    """
    r = n * n
    ez, eh, eg = r * P, r * CT, r * NG
    reads = {"z": z_bytes * ez}
    writes = {"a+b": 2 * ab_bytes * eh, "g_out": g_bytes * eg}
    if xn_dram and groups > 1:
        writes["xn"] = xn_bytes * ez
        reads["xn"] = xn_bytes * ez * (groups - 1)
    else:
        reads["z"] = z_bytes * ez * groups
    return reads, writes


def t1_dataflow_s(batch=4, groups=2, **kw):
    reads, writes = t1_call_bytes(groups=groups, **kw)
    r, w = sum(reads.values()), sum(writes.values())
    return {"read_mb": r / 1e6, "write_mb": w / 1e6, "read_s": r / READ_BS, "write_s": w / WRITE_BS,
            "launch_s": groups * LAUNCH_S / batch,
            "ms_call": 1e3 * (r / READ_BS + w / WRITE_BS + groups * LAUNCH_S / batch),
            "reads": {k: v / 1e6 for k, v in reads.items()}, "writes": {k: v / 1e6 for k, v in writes.items()}}


def s_design(ms_call):
    return ms_call * 1e-3 * CALLS_PASS * PASSES


if __name__ == "__main__":
    rows = {
        "main 2107e2d994 (one group, trimul_t1w8)": t1_dataflow_s(groups=1),
        "b1, main": t1_dataflow_s(groups=1, batch=1),
        "two groups, xn parked in DRAM as bf16": t1_dataflow_s(),
        "two groups, xn as bfp8": t1_dataflow_s(xn_bytes=BFP8),
        "two groups, no xn (LN re-applied)": t1_dataflow_s(xn_dram=False),
    }
    out = {"rates": {"read_b_s": READ_BS, "write_b_s": WRITE_BS, "launch_s": LAUNCH_S},
           "shape": {"n": N, "c_z": P, "hidden": CT, "g_out": NG, "calls_pass": CALLS_PASS, "passes": PASSES},
           "rows": {k: dict(v, s_design=s_design(v["ms_call"])) for k, v in rows.items()}}
    for k, v in out["rows"].items():
        print(f'{k:40s} {v["read_mb"]:7.1f} MB r  {v["write_mb"]:7.1f} MB w  {v["ms_call"]:.3f} ms/call  '
              f'{v["s_design"]:.2f} s/design')
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=pathlib.Path, help="write the table as JSON here (default: print only)")
    if (dst := ap.parse_args().out):
        dst.write_text(json.dumps(out, indent=1) + "\n")
