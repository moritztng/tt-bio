"""Bit-exactness + microbench for dknn CBOX (dkcb) and chunked AABB pruning (dkcbb)."""

import time

import numpy as np
import pytest
import torch
import ttnn

from tt_bio import dknn
from tt_bio.tenstorrent import get_device


def _make_scene(L=6051, n_static=4651, k=128, seed=0):
    rng = np.random.default_rng(seed)
    # Chain-like 3D coordinates (static target + binder/mover cluster near one face)
    t = np.linspace(0, 120.0, n_static)
    xs = np.stack([
        18.0 * np.cos(t * 0.6) + rng.normal(0, 1.5, n_static),
        18.0 * np.sin(t * 0.6) + rng.normal(0, 1.5, n_static),
        0.55 * t - 33.0 + rng.normal(0, 1.5, n_static),
    ], axis=1)
    n_mov = L - n_static
    tm = np.linspace(0, 40.0, n_mov)
    xm = np.stack([
        18.0 + 10.0 * np.cos(tm * 0.8) + rng.normal(0, 1.5, n_mov),
        10.0 * np.sin(tm * 0.8) + rng.normal(0, 1.5, n_mov),
        0.5 * tm - 10.0 + rng.normal(0, 1.5, n_mov),
    ], axis=1)
    x0 = np.concatenate([xs, xm], axis=0)
    x1 = x0.copy()
    x1[n_static:] += rng.normal(0, 8.0, (n_mov, 3))
    # Simple local sequence mask (diagonal band of width 16)
    mask = np.zeros((L, L), dtype=bool)
    for r in range(L):
        lo, hi = max(0, r - 8), min(L, r + 9)
        mask[r, lo:hi] = True
    n_fill = k - np.minimum(mask.sum(1), k)
    return x0, x1, mask, n_fill


def _bench_launch(dev, fn, warm=3, reps=25):
    for _ in range(warm):
        fn()
    ttnn.synchronize_device(dev)
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    ttnn.synchronize_device(dev)
    return (time.perf_counter() - t0) * 1e3 / reps


def test_dknn_cbox_and_aabb_bit_exact_and_bench():
    dev = get_device()
    L, n_static, k = 6051, 4651, 128
    x0, x1, mask, n_fill = _make_scene(L=L, n_static=n_static, k=k)
    assert dknn.fits(L, k)

    mt = dknn._upload(dknn.mask_words(mask, n_fill), dev)
    WO = dknn._align(k)
    st = dknn.Static()
    assert st.plan(dev, x0, k) is None
    plan = st.plan(dev, x1, k)
    assert plan is not None
    ct, m0, m1 = plan
    xt = dknn._upload(dknn.fixed_point(x1).reshape(1, L * 4), dev)

    results = {}
    timings = {}
    for label, uc, ub in [("base", False, False), ("dkcb", True, False), ("dkcbb", True, True)]:
        ot = ttnn.allocate_tensor_on_device(
            ttnn.Shape([L, WO]), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
        )
        dknn._launch(dev, L, k, xt, mt, WO, ot, 0, (m0, m1), use_cbox=uc, use_box=ub)
        dknn._launch(dev, L, k, xt, mt, WO, ot, 0, cand=plan, use_cbox=uc, use_box=ub)
        ttnn.synchronize_device(dev)
        out = ttnn.to_torch(ot)[:, :k].clone()
        results[label] = out

        ms_mov = _bench_launch(dev, lambda: dknn._launch(dev, L, k, xt, mt, WO, ot, 0, (m0, m1), use_cbox=uc, use_box=ub))
        ms_stat = _bench_launch(dev, lambda: dknn._launch(dev, L, k, xt, mt, WO, ot, 0, cand=plan, use_cbox=uc, use_box=ub))
        timings[label] = (ms_mov, ms_stat)
        ttnn.deallocate(ot)

    for label in ("dkcb", "dkcbb"):
        mism = int((results[label] != results["base"]).sum())
        assert mism == 0, f"{label} mismatch vs base: {mism} entries"

    print(f"dknn L={L} static={n_static} movers={m1-m0} k={k} (ALL BIT-EXACT):")
    for label in ("base", "dkcb", "dkcbb"):
        mm, ms = timings[label]
        print(f"  {label:6s}: movers={mm:.3f} ms  static={ms:.3f} ms  total={mm+ms:.3f} ms/step ({(mm+ms)*0.2:.2f} s/200steps)")
    ttnn.deallocate(xt)
    ttnn.deallocate(mt)
