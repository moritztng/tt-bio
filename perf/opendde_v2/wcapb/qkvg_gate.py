"""Gate for the apb_qkvg fold A/B: rc 0 only if qkvg_check.py's CHECK.jsonl says the lever compiled, stayed within
1.05x of the shipped block's float64 rel_rms and max error, and was faster than both shipped timings at
every N, with every timed arm at AICLK min >= 1200 MHz. Prints the reason either way.
usage: python3 qkvg_gate.py CHECK.jsonl N [N ...]"""
import json
import sys


def verdict(path, sizes):
    try:
        rows = {r["N"]: r for r in map(json.loads, open(path))}
    except (OSError, ValueError) as ex:
        return f"no check result: {ex}"
    for n in sizes:
        r = rows.get(n)
        if r is None:
            return f"N {n} missing"
        if "error" in r:
            return f"N {n} error: {r['error'][-200:]}"
        # q|k|v columns may differ from the 3-wide projection (wider N block, different program at large M): the
        # lever is GATED, so what binds is the block's error against float64, not equality with today's bits.
        for key in ("rel_rms_f64", "max_f64"):
            if r["qkvg"][key] > 1.05 * r["shipped"][key]:
                return f"N {n} {key} {r['qkvg'][key]:.3g} > 1.05x shipped {r['shipped'][key]:.3g}"
        for arm, clk in r["aiclk"].items():
            lo = min((c["min"] for c in clk.values()), default=0)
            if lo < 1200:
                return f"N {n} {arm} AICLK min {lo} < 1200: clock artifact"
        ms = r["ms"]
        if max(ms["qkvg"], ms["qkvg2"]) >= min(ms["shipped"], ms["shipped2"]):
            return f"N {n} no win: {ms}"
    return None


if __name__ == "__main__":
    why = verdict(sys.argv[1], [int(x) for x in sys.argv[2:]])
    print("PASS" if why is None else f"FAIL {why}")
    sys.exit(0 if why is None else 1)
