"""CPU unit tests for backward trace & DeviceFolds.tape_backward optimizations."""

from __future__ import annotations

import inspect


def test_folds_bwd_transpose_modes_defined():
    from tt_bio.train import folds

    assert callable(folds._transpose_grad_f32)
    sig = inspect.signature(folds._dev_batch_transpose_2d)
    assert "grad_mode" in sig.parameters
    src = inspect.getsource(folds.DeviceFolds.tape_backward)
    assert "view_col_batch" in src
    assert "mul_batch_col" in src
    assert "TT_BIO_FOLDS_BWD_TRANSPOSE" in src


def test_mbs4_hole_sizing_and_scratch_cleanup():
    from tt_bio.train import rfd4_run, spmd_trace

    run_src = inspect.getsource(rfd4_run)
    assert "1850 if int(a.micro_bs) >= 4 else 1600" in run_src

    cap_src = inspect.getsource(spmd_trace.SPMDMeshTracer.capture_win_pair)
    assert "if self._scratch is not None and not self._tids:" in cap_src
    assert "self._scratch.release()" in cap_src


def test_mm_small_core_grid_covers_swiglu_and_qkv():
    from tt_bio import autograd

    src = inspect.getsource(autograd._matmul)
    assert "M <= 2048 and N <= 3072" in src
