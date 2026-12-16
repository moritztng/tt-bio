#!/usr/bin/env python3
"""Compare the first-batch coords that diff_census.py --arms ident saved (.npz) across processes or chips.

    python3 perf/bzg_diff_census/ident_cmp.py out/id_r1_c0.npz out/id_r2_c0.npz out/id_r1_c3.npz ...
Every file against the first: bytes identical, max abs and worst per-fold RMS deviation in Angstrom.
"""
import sys
import numpy as np

ref_path, *rest = sys.argv[1:]
ref = np.load(ref_path)
for p in rest:
    o = np.load(p)
    same, mx, rms = True, 0.0, 0.0
    for k in ref.files:
        a, b = ref[k], o[k]
        same &= a.tobytes() == b.tobytes()
        mx = max(mx, float(np.abs(a - b).max()))
        rms = max(rms, float(np.sqrt(((a - b) ** 2).sum(-1).mean())))
    print(f"{ref_path} vs {p}: identical={same} max_abs={mx:.5f} A worst_fold_rms={rms:.5f} A")
