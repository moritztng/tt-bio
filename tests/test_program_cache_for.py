"""`program_cache_for` clears ttnn's program cache when the input shape signature changes, and only then."""
import pytest
import torch

T = pytest.importorskip("tt_bio.tenstorrent")


class FakeDevice:
    def __init__(self):
        self.calls = []

    def disable_and_clear_program_cache(self):
        self.calls.append("clear")

    def enable_program_cache(self):
        self.calls.append("enable")


def test_clears_on_new_shapes_only(monkeypatch):
    monkeypatch.setattr(T.ttnn, "synchronize_device", lambda dev: dev.calls.append("sync"))
    monkeypatch.setattr(T, "_PROGRAM_CACHE_SHAPES", [None])
    monkeypatch.setattr(T, "DRAM_REFUSALS", [0])
    dev = FakeDevice()
    a = T.input_shapes({"ref_pos": torch.zeros(5941, 3), "restype": torch.zeros(772, 32), "seed": 105})
    b = T.input_shapes({"ref_pos": torch.zeros(6202, 3), "restype": torch.zeros(791, 32)})
    T.program_cache_for(a, dev)
    assert dev.calls == ["sync", "clear", "enable"]
    T.program_cache_for(a, dev)                      # warm repeat of the same input keeps its programs
    assert len(dev.calls) == 3
    T.program_cache_for(b, dev)
    assert dev.calls[3:] == ["sync", "clear", "enable"]
    T.program_cache_for(None, dev)                   # None clears every time
    T.program_cache_for(None, dev)
    assert dev.calls.count("clear") == 4


# The refusal ESMFold2-Fast hit on JapanFold (UF-EV-A4-GWH01 chip 10, 2026-10-29), as ttnn raised it.
REFUSAL = ("TT_FATAL @ /project/tt_metal/impl/allocator/bank_manager.cpp:439: false\ninfo:\nOut of Memory: "
           "Not enough space to allocate 277348352 B DRAM buffer across 12 banks, where each bank needs to "
           "store 23113728 B, but bank size is 1040187360 B (allocated: 958510848 B, free: 81676512 B, "
           "largest free block: 22630400 B)")


class CachingDevice(FakeDevice):
    """A chip whose cached programs' binaries are what a fold does not fit beside."""

    def __init__(self, programs):
        super().__init__()
        self.programs = programs

    def num_program_cache_entries(self):
        return self.programs

    def disable_and_clear_program_cache(self):
        super().disable_and_clear_program_cache()
        self.programs = 0


@pytest.fixture
def evicting(monkeypatch):
    monkeypatch.setattr(T.ttnn, "synchronize_device", lambda dev: dev.calls.append("sync"))
    monkeypatch.setattr(T, "_PROGRAM_CACHE_SHAPES", [None])
    monkeypatch.setattr(T, "dram_free", lambda: 0)
    monkeypatch.setattr(T, "_TRIMULS", T.weakref.WeakSet())
    monkeypatch.setattr(T, "_KVW_MODULES", T.weakref.WeakSet())
    monkeypatch.setattr(T, "_ZERO_MASKS", {})
    monkeypatch.setattr(T, "_ZERO_MASKS_SETTLED", {})
    monkeypatch.setattr(T, "DRAM_REFUSALS", [0])


def test_a_refusal_with_programs_cached_evicts_them_and_runs_again(evicting):
    dev = CachingDevice(programs=2400)

    def fold():
        if dev.programs:
            raise RuntimeError(REFUSAL)
        return "folded"

    assert T.evicting_programs_on_refusal(fold, dev) == "folded"
    assert dev.calls.count("clear") == 1


@pytest.mark.parametrize("programs, error", [
    (0, REFUSAL),                                     # nothing to evict: the input does not fit
    (2400, "Statically allocated circular buffers on core range clash with L1 buffers"),
])
def test_anything_else_is_raised_as_it_was(evicting, programs, error):
    dev = CachingDevice(programs)
    runs = []

    def fold():
        runs.append(1)
        raise RuntimeError(error)

    with pytest.raises(RuntimeError, match=error[:20]):
        T.evicting_programs_on_refusal(fold, dev)
    assert len(runs) == 1 and "clear" not in dev.calls


def test_a_second_refusal_after_eviction_is_raised(evicting):
    dev = CachingDevice(programs=2400)
    runs = []

    def fold():
        runs.append(1)
        raise RuntimeError(REFUSAL)

    with pytest.raises(RuntimeError, match="Out of Memory"):
        T.evicting_programs_on_refusal(fold, dev)
    assert len(runs) == 2


class WidthVariants:
    """A trimul holding its in-projection at the chunk widths of two earlier lengths."""

    def __init__(self):
        self.gp = {(64, 1): "w64", (32, 2): "w32"}

    def width_variants(self):
        return (self.gp,)

    def drop_width_variants(self):
        self.gp.clear()

    def settle_width_variants(self):
        self.settled = set(self.gp)
        return len(self.gp)


def test_a_refusal_drops_per_width_weight_copies_even_with_no_programs(evicting):
    # Program eviction alone left these, and JapanFold's ESMFold2 retries were refused beside them.
    dev, tm = CachingDevice(programs=0), WidthVariants()
    T._TRIMULS.add(tm)

    def fold():
        if tm.gp:
            raise RuntimeError(REFUSAL)
        return "folded"

    assert T.evicting_programs_on_refusal(fold, dev) == "folded"
    assert tm.gp == {}


def test_a_fold_after_a_refused_fold_starts_on_an_evicted_heap(evicting):
    # Mol-1 at 1024 on Wormhole: each warm repeat started with less contiguous DRAM than the last,
    # and the fourth fold was refused (state/mol1/evidence/wh1024leak/ROOT.md).
    dev, tm = CachingDevice(programs=0), WidthVariants()
    T._TRIMULS.add(tm)
    a = T.input_shapes({"ref_pos": torch.zeros(5941, 3)})
    T.program_cache_for(a, dev)
    dev.programs = 1546
    T.program_cache_for(a, dev)                      # a fold nobody refused stays warm
    assert dev.programs == 1546 and tm.gp
    T._dram_oom(RuntimeError("Out of Memory: Not enough space to allocate 4096 B L1 buffer"))
    assert T.DRAM_REFUSALS == [0]                    # an L1 refusal says nothing about the DRAM heap
    assert T._dram_oom(RuntimeError(REFUSAL))        # the fold handled a DRAM refusal
    T.program_cache_for(a, dev)
    assert dev.programs == 0 and tm.gp == {} and T.DRAM_REFUSALS == [0]
    dev.programs = 1546
    T.program_cache_for(a, dev)                      # and the one after a clean fold is warm again
    assert dev.programs == 1546


def test_a_fold_starts_with_the_last_folds_lazy_weight_copies_settled(evicting, monkeypatch):
    # Boltz-2 at 1920 on Wormhole: 516 copies built mid-trunk sat between the activations of every
    # later fold, and the second fold in a process was refused (state/spd-b2ceil.md).
    dev, tm = CachingDevice(programs=0), WidthVariants()
    T._TRIMULS.add(tm)
    T.program_cache_for(None, dev)
    assert tm.settled == {(64, 1), (32, 2)}
    tm.settled = None
    monkeypatch.setattr(T, "_trace_region_size", 1 << 20)   # a trace has the old addresses baked in
    T.program_cache_for(None, dev)
    assert tm.settled is None


def test_resettled_keeps_the_container_shape():
    assert T._resettled([("a", None), ["b"]]) == [("a", None), ["b"]]


def test_lazy_weights_settle_once_and_again_after_a_rebuild(evicting, monkeypatch):
    # Protenix-v2 at 2048 on Wormhole: by-key weight uploads made mid-fold stayed between the next
    # fold's activations (state/spd-b2ceil.md). A settled copy is left alone; a replaced one moves.
    moved = []
    monkeypatch.setattr(T, "_resettled", lambda v: moved.append(v) or ("low", v))
    w = T.LazyWeights()
    w["a"], w["b"] = "A", "B"
    T.program_cache_for(None, CachingDevice(programs=0))
    assert moved == ["A", "B"] and w == {"a": ("low", "A"), "b": ("low", "B")}
    T.program_cache_for(None, CachingDevice(programs=0))
    assert moved == ["A", "B"]
    w["a"] = "A2"
    assert T.settle_shape_keyed() == 1 and moved[-1] == "A2"
    del w
    T.settle_shape_keyed()
    assert not T._LAZY_WEIGHTS


def test_resettled_invokes_settle_weights_hook(evicting, monkeypatch):
    # Lazily constructed AdaLN modules in AtomAttention._adaln_cache settle their 4 weights once.
    moved = []
    monkeypatch.setattr(T, "_resettled", lambda v: (v._settle_weights() or v) if hasattr(v, "_settle_weights") else (moved.append(v) or ("low", v)))

    class FakeAdaLN:
        def __init__(self):
            self.s_norm_weight = "nw"
            self.s_scale_weight = "sw"
            self.s_scale_bias = "sb"
            self.s_bias_weight = "bw"

        def _settle_weights(self):
            for name in ("s_norm_weight", "s_scale_weight", "s_scale_bias", "s_bias_weight"):
                setattr(self, name, T._resettled(getattr(self, name)))

    w = T.LazyWeights()
    ada = FakeAdaLN()
    w["pre"] = ada
    assert T.settle_shape_keyed() == 1
    assert (ada.s_norm_weight, ada.s_scale_weight, ada.s_scale_bias, ada.s_bias_weight) == (
        ("low", "nw"), ("low", "sw"), ("low", "sb"), ("low", "bw"),
    )
    assert T.settle_shape_keyed() == 0               # settled once, skipped on subsequent folds
    del w


def test_lazy_weights_skips_none_placeholders(evicting, monkeypatch):
    # Transition._fc pre-populates None placeholders for its b8 modes; settle must ignore None
    # and settle the tuple once populated.
    moved = []
    monkeypatch.setattr(T, "_resettled", lambda v: moved.append(v) or ("low", v))
    w = T.LazyWeights()
    w[False] = None
    assert T.settle_shape_keyed() == 0 and moved == []
    w[False] = ("fc1", "fc2", "fc3")
    assert T.settle_shape_keyed() == 1 and w[False] == ("low", ("fc1", "fc2", "fc3"))
    assert T.settle_shape_keyed() == 0
    del w


def test_zero_masks_settle_once_and_kvw_bias_drops_deallocated_z(evicting, monkeypatch):
    moved, freed = [], []
    monkeypatch.setattr(T, "_resettled", lambda v: moved.append(v) or ("low", v))
    monkeypatch.setattr(T.ttnn, "deallocate", lambda v: freed.append(v))
    T._ZERO_MASKS[("dev", 256, 256)] = ("dev", "m0")

    class FakeTensor:
        def __init__(self, tag, alive):
            self.tag = tag
            self._alive = alive

        def is_allocated(self):
            return self._alive

    class FakeAPB:
        def __init__(self):
            self._kvw_bias = {1: (FakeTensor("z_dead", False), "x_dead"),
                              2: (FakeTensor("z_live", True), "x_live")}

    apb = FakeAPB()
    T._KVW_MODULES.add(apb)
    assert T.settle_shape_keyed() == 1
    assert moved == ["m0"] and T._ZERO_MASKS[("dev", 256, 256)] == ("dev", ("low", "m0"))
    assert freed == ["x_dead"] and 1 not in apb._kvw_bias and 2 in apb._kvw_bias
    assert T.settle_shape_keyed() == 0


def test_confidence_pair_embed_accumulates_in_place_without_mutating_z_base(monkeypatch):
    import tt_bio.protenix as P

    class FakeTensor:
        def __init__(self, name, val, dtype="bf16", shape=(1, 4, 4, 8)):
            self.name = name
            self.val = val
            self.dtype = dtype
            self.shape = shape

    freed, add_inplace_calls = [], []

    class FakeTTNN:
        TILE_LAYOUT = "tile"
        float32 = "f32"
        bfloat16 = "bf16"

        def from_torch(self, x, **kw):
            return FakeTensor("d", x.clone(), dtype=kw["dtype"], shape=tuple(x.shape))

        def unsqueeze(self, t, dim):
            return FakeTensor("d3_f", t.val.unsqueeze(dim), dtype=t.dtype, shape=tuple(t.val.unsqueeze(dim).shape))

        def ge(self, a, b):
            return FakeTensor("ge", (a.val >= b.val).float(), dtype="f32")

        def lt(self, a, b):
            return FakeTensor("lt", (a.val < b.val).float(), dtype="f32")

        def multiply(self, a, b):
            return FakeTensor("prod", a.val * b.val, dtype="f32")

        def typecast(self, t, dt):
            return FakeTensor(t.name + "_tc", t.val.clone(), dtype=dt, shape=t.shape)

        def add_(self, dst, src):
            add_inplace_calls.append((dst.name, src.name))
            dst.val = dst.val + src.val
            return dst

        def add(self, a, b):
            raise AssertionError("out-of-place add should not be used for matching bf16 shapes")

        def deallocate(self, t):
            freed.append(t.name)

    monkeypatch.setattr(P, "ttnn", FakeTTNN(), raising=False)
    ch = object.__new__(P.ConfidenceHead)
    ch.dev = "dev"
    ch._dev_lin = lambda x, key: FakeTensor(key, torch.full((1, 4, 4, 8), 2.0 if "onehot" not in key else 3.0))
    z_base = FakeTensor("z_base", torch.ones(1, 4, 4, 8))
    rc = {"lb4": FakeTensor("lb4", torch.zeros(1, 1, 1, 2)), "ub4": FakeTensor("ub4", torch.ones(1, 1, 1, 2))}
    out = ch._pair_embed(z_base, rc, torch.full((1, 4, 4), 0.5))
    assert torch.equal(z_base.val, torch.ones(1, 4, 4, 8))
    assert torch.equal(out.val, torch.full((1, 4, 4, 8), 6.0))
    assert add_inplace_calls == [
        ("linear_no_bias_d.weight", "z_base"),
        ("linear_no_bias_d.weight", "linear_no_bias_d_wo_onehot.weight"),
    ]
    assert set(freed) == {"ge", "lt", "prod", "d", "prod_tc", "d3_f_tc", "linear_no_bias_d_wo_onehot.weight"}

