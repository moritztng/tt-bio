"""Fit `per_core_cost`'s terms to measured fused-SDPA arms. CPU only: imports ttnn, opens no device.

Reads `triatt_call_sweep.py` outputs, rebuilds each fused arm's plan the way `_ranked_pairs` does, and
least-squares ms against the three terms (matmul rows, rescale count, K/V re-reads). Prints the fit
and, per bucket, the measured order against the model's order.

    python perf/spd/triatt_cost_fit.py sw5/bf16/1408/sweep.json sw5/bf16/1280/sweep.json ...
"""
import json
import re
import sys

import numpy as np

from tt_bio import sdpa_generic as SG
from tt_bio import triatt_sdpa as TS

CORES = TS.REF_CORES_WH


def terms(seq, heads, head_dim, qc, kc, padded):
    q_pf = TS.q_parallel_factor(seq, heads, qc, CORES, cap=0)
    p = SG.plan_for_shape(seq, heads, head_dim, qc, kc, grid=(CORES, 1),
                          split=(max(CORES // (heads * q_pf), 1), heads, q_pf), batch=0)
    kv = p["k_num_chunks"] * kc
    b = p["batch_per_core"]
    return p, np.array([b * qc * 2 * kv, b * qc * (p["k_num_chunks"] - 1), b * 2 * kv], float)


def main(paths):
    rows = []
    for path in paths:
        for bk in json.load(open(path))["buckets"]:
            S, H = bk["tokens"], bk["heads"]
            for name, a in bk["arms"].items():
                m = re.fullmatch(r"(div|pad):q(\d+)k(\d+)", name)
                if not m or not a.get("ms"):
                    continue
                p, t = terms(S, H, 32, int(m[2]), int(m[3]), m[1] == "pad")
                rows.append((S, name, a["med_ms"], t, p["k_num_chunks"], p["batch_per_core"]))
    A = np.array([r[3] for r in rows])
    y = np.array([r[2] for r in rows])
    old = A[:, :3] @ np.array([1.0, 1.0, 1.0])
    coef, *_ = np.linalg.lstsq(A / A.max(0), y, rcond=None)
    coef = coef / A.max(0)
    print("coef (ms per unit): rows %.3e  rescale %.3e  kv %.3e" % tuple(coef))
    print("in rows-term units: rescale %.0f  kv %.0f" % (coef[1] / coef[0], coef[2] / coef[0]))
    for S in sorted({r[0] for r in rows}):
        sub = [(r, o, A[i] @ coef) for i, (r, o) in enumerate(zip(rows, old)) if r[0] == S]
        print(f"\n{S}: arm  ms  knc  bpc  old-rank-cost  fit-ms")
        for r, o, f in sorted(sub, key=lambda x: x[0][2]):
            print(f"  {r[1]:<14} {r[2]:7.1f} {r[4]:3d} {r[5]:4d} {o:12.0f} {f:7.1f}")


if __name__ == "__main__":
    main(sys.argv[1:])
