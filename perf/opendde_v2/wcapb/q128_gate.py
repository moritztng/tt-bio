"""Gate for the dit_q128 fold A/B: rc 0 only if sdpa_probe.py's PROBE.jsonl (ARMS=served,dit_q128) has both arms at
every N, dit_q128 equal to served everywhere, faster than served at 512, and every arm at AICLK min >= 1200 MHz.
usage: python3 q128_gate.py PROBE.jsonl"""
import json
import sys


def verdict(path):
    try:
        rows = [r for r in map(json.loads, open(path)) if "bfloat16" in r.get("qkv", "").lower()]
    except (OSError, ValueError) as ex:
        return f"no probe result: {ex}"
    by = {(r["N"], r["arm"]): r for r in rows}
    sizes = sorted({n for n, _ in by})
    if 512 not in sizes:
        return "N 512 missing"
    for n in sizes:
        s, q = by.get((n, "served")), by.get((n, "dit_q128"))
        if not s or not q:
            return f"N {n} arm missing"
        for r in (s, q):
            if "error" in r:
                return f"N {n} {r['arm']} error: {r['error'][-200:]}"
            lo = min(c["min"] for c in r["aiclk"].values())
            if lo < 1200:
                return f"N {n} {r['arm']} AICLK min {lo} < 1200: clock artifact"
        if not q["equal_served"]:
            return f"N {n} dit_q128 not equal to served (max {q['max_vs_served']})"
    if by[(512, "dit_q128")]["ms"] >= by[(512, "served")]["ms"]:
        return f"N 512 no win: {by[(512, 'served')]['ms']} -> {by[(512, 'dit_q128')]['ms']} ms"
    return None


if __name__ == "__main__":
    why = verdict(sys.argv[1])
    print("PASS" if why is None else f"FAIL {why}")
    sys.exit(0 if why is None else 1)
