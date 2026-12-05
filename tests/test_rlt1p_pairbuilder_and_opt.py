"""CPU unit tests for Wave 4 G5j (PairTransition, PairBuilder K=1 fusion, refold, opt unpack)."""

import inspect
import sys
import types

import pytest

if "ttnn" not in sys.modules:
    try:
        import ttnn  # noqa: F401
    except ImportError:
        import importlib.machinery
        _stub = types.ModuleType("ttnn")
        _stub.__spec__ = importlib.machinery.ModuleSpec("ttnn", loader=None)
        _stub.bfloat16 = "bf16"
        _stub.bfloat8_b = "bfp8"
        _stub.float32 = "f32"
        _stub.uint32 = "u32"
        _stub.int32 = "i32"
        _stub.uint16 = "u16"
        _stub.NOC = types.SimpleNamespace(NOC_0="noc0", NOC_1="noc1")
        _stub.TILE_LAYOUT = "tile"
        _stub.ROW_MAJOR_LAYOUT = "rm"
        _stub.DRAM_MEMORY_CONFIG = "dram"
        _stub.L1_MEMORY_CONFIG = "l1"
        _stub.TILE_LAYOUT = "tile"
        _stub.ROW_MAJOR_LAYOUT = "rm"
        _stub.BufferType = types.SimpleNamespace(DRAM="dram", L1="l1")
        _stub.UnaryOpType = types.SimpleNamespace(RELU="relu")
        _stub.UnaryWithParam = lambda op: (op,)
        _stub.MathFidelity = types.SimpleNamespace(HiFi4="hifi4", HiFi2="hifi2", LoFi="lofi")
        _stub.CoreCoord = lambda x, y: (x, y)
        _stub.CoreGrid = lambda y, x: (y, x)
        _stub.MinimalMatmulConfig = lambda **kw: types.SimpleNamespace(**kw)
        sys.modules["ttnn"] = _stub

from tt_bio.rfd4 import pair_transition as pt
from tt_bio.train import ccl, device_optim, folds, rfd4_pair, spmd_rfd4


class _FakeTensor:
    def __init__(self, shape, dtype="bf16", layout="tile", buf_type="dram"):
        self.shape = tuple(shape)
        self.dtype = dtype
        self.layout = layout
        self._buf_type = buf_type
        self._allocated = True

    def memory_config(self):
        return types.SimpleNamespace(buffer_type=self._buf_type)

    def is_allocated(self):
        return self._allocated


def test_pair_transition_mm_config_and_eligibility(monkeypatch):
    monkeypatch.setattr(pt, "ttnn", types.SimpleNamespace(
        bfloat16="bf16",
        bfloat8_b="bfp8",
        TILE_LAYOUT="tile",
        BufferType=types.SimpleNamespace(DRAM="dram"),
        MinimalMatmulConfig=lambda **kw: types.SimpleNamespace(**kw),
    ))
    monkeypatch.setattr(pt, "_mm_core_coord", lambda x, y: (x, y))

    # Eligible bf16 [4, 256, 256, 384] @ [384, 768]
    x = _FakeTensor((4, 256, 256, 384))
    w1 = _FakeTensor((384, 768))
    w2 = _FakeTensor((768, 384))
    cfg1 = pt._mm_config(x, w1)
    assert cfg1 is not None
    assert (cfg1.M_block_size, cfg1.K_block_size, cfg1.N_block_size) == (8, 6, 8)
    assert pt.eligible(x, w1, w2) is True

    # Non-DRAM or wrong shape is ineligible
    x_l1 = _FakeTensor((4, 256, 256, 384), buf_type="l1")
    assert pt._mm_config(x_l1, w1) is None
    x_small = _FakeTensor((1, 16, 16, 384))
    assert pt._mm_config(x_small, w1) is None


def test_pair_step_cache_release_handles_fused_k1_none_fields(monkeypatch):
    freed = []

    class _FakeTT:
        @staticmethod
        def deallocate(t):
            t._allocated = False
            freed.append(t)

    monkeypatch.setattr(rfd4_pair, "ttnn", _FakeTT)
    f_all = _FakeTensor((1, 262144, 128))
    w0 = _FakeTensor((384, 128))
    w1 = _FakeTensor((384, 128))
    cache = rfd4_pair._PairStepCache(4, 256, False, None, f_all, None, (w0, w1))
    cache.release()
    assert cache.C is None
    assert cache.F_const is None
    assert cache.F_step_k is None
    assert cache.ws_parts is None
    assert freed == [f_all, w0, w1]


def test_pack_weights_on_card_accepts_split_kwarg():
    sig = inspect.signature(rfd4_pair.ResidentPairBuilder._pack_weights_on_card)
    assert "split" in sig.parameters
    assert sig.parameters["split"].default is True


def test_folds_batch_transpose_accepts_out_handles():
    sig = inspect.signature(folds._dev_batch_transpose_2d)
    assert "out_handles" in sig.parameters
    assert sig.parameters["out_handles"].default is None


def test_opt_unpack_and_traced_body_signatures():
    assert hasattr(ccl.MuonRowSharder, "unpack_width_groups_in_place")
    assert hasattr(device_optim.DeviceOptim, "_unpack_master")
    assert hasattr(spmd_rfd4.SPMDZero1Step, "_try_traced_opt_body")
