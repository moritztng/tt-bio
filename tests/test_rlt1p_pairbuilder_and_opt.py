"""CPU unit tests for Wave 4 G5j (PairTransition, PairBuilder K=1 fusion, refold, opt unpack)."""

import inspect
import sys
import types

import pytest

if "torch" not in sys.modules:
    try:
        import torch  # noqa: F401
    except ImportError:
        _torch = types.ModuleType("torch")
        _torch.Tensor = type("Tensor", (), {})
        _torch.float32 = "f32"
        _torch.bfloat16 = "bf16"
        _torch.nn = types.SimpleNamespace(Module=object, Parameter=object, functional=types.SimpleNamespace())
        _torch.is_grad_enabled = lambda: True
        _torch.__getattr__ = lambda name: name
        sys.modules["torch"] = _torch
        sys.modules["torch.nn"] = _torch.nn

if "ttnn" not in sys.modules:
    try:
        import ttnn  # noqa: F401
    except ImportError:
        import importlib.machinery
        _stub = types.ModuleType("ttnn")
        _stub.__spec__ = importlib.machinery.ModuleSpec("ttnn", loader=None)
        _stub.bfloat16 = "bf16"
        _stub.bfloat8_b = "bfp8"
        _stub.bfloat4_b = "bfp4"
        _stub.float32 = "f32"
        _stub.uint32 = "u32"
        _stub.int32 = "i32"
        _stub.uint16 = "u16"
        _stub.NOC = types.SimpleNamespace(NOC_0="noc0", NOC_1="noc1")
        _stub.TILE_LAYOUT = "tile"
        _stub.ROW_MAJOR_LAYOUT = "rm"
        _stub.DRAM_MEMORY_CONFIG = "dram"
        _stub.L1_MEMORY_CONFIG = "l1"
        _mo = types.ModuleType("tt_bio.metal_overlay")
        _mo.enable = lambda *a, **kw: None
        _mo.ensure_bh_dram_read_split = lambda *a, **kw: None
        sys.modules["tt_bio.metal_overlay"] = _mo
        _stub.BufferType = types.SimpleNamespace(DRAM="dram", L1="l1")
        _stub.UnaryOpType = types.SimpleNamespace(RELU="relu", SIGMOID="sigmoid", SILU="silu", GELU="gelu")
        _stub.UnaryWithParam = lambda *a, **kw: (a, kw)
        _stub.MathFidelity = types.SimpleNamespace(HiFi4="hifi4", HiFi2="hifi2", LoFi="lofi")
        _stub.CoreCoord = lambda x, y: types.SimpleNamespace(x=x, y=y)
        _stub.CoreGrid = lambda y, x: types.SimpleNamespace(y=y, x=x)
        _stub.MinimalMatmulConfig = lambda **kw: types.SimpleNamespace(**kw)
        _stub.Tensor = type("Tensor", (), {})
        _stub.MeshDevice = type("MeshDevice", (), {})
        _stub.Device = type("Device", (), {})
        _stub.DataType = type("DataType", (), {})
        _stub.MemoryConfig = type("MemoryConfig", (), {})
        _stub.CoreRange = lambda *a, **kw: (a, kw)
        _stub.CoreRangeSet = lambda *a, **kw: (a, kw)
        _stub.ShardStrategy = types.SimpleNamespace(HEIGHT="h", WIDTH="w", BLOCK="b")
        _stub.ShardOrientation = types.SimpleNamespace(ROW_MAJOR="rm", COL_MAJOR="cm")
        _stub.TensorMemoryLayout = types.SimpleNamespace(INTERLEAVED="i", HEIGHT_SHARDED="h", WIDTH_SHARDED="w", BLOCK_SHARDED="b")
        _stub.__getattr__ = lambda name: type(name, (), {"__init__": lambda self, *a, **kw: self.__dict__.update(kw)})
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
    cfg1 = pt._mm_config(x, w1, has_act=True)
    assert cfg1 is not None
    assert (cfg1.M_block_size, cfg1.K_block_size, cfg1.N_block_size) == pt._BLOCK_BF16[(12, 24)][:3]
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
    assert callable(ccl.SPMDMuonSharder.unpack_width_groups_in_place)
    assert callable(device_optim.DeviceOptimizer._unpack_master)
    assert hasattr(spmd_rfd4.SPMDZero1Step, "_try_traced_opt_body")
