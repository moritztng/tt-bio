"""`tt_bio.account_state`: what an engine keeps of one run's input is dropped on request.

A serving worker runs account B after account A in one process and on one card. Every holder of
input-derived state registers a drop; the worker's host calls `drop_all` on an account change.
Card-free: the device side is a stand-in that counts allocations.
"""
import gc
import sys
import types

import pytest
import torch

from tt_bio import account_state
from tt_bio.rfd4 import pair as P


@pytest.fixture(autouse=True)
def _own_registry(monkeypatch):
    monkeypatch.setattr(account_state, "_drops", [])


def test_a_bound_drop_is_held_weakly_and_a_function_is_kept():
    class Holder:
        def __init__(self):
            self.kept = "input"
            account_state.register(self.drop)

        def drop(self):
            self.kept = None

    calls = []
    account_state.register(lambda: calls.append(1))
    a, b = Holder(), Holder()
    del b
    gc.collect()
    assert account_state.drop_all() == 2 and a.kept is None and calls == [1]
    assert len(account_state._drops) == 2  # the dead holder's entry is gone


class _Feat:
    def __init__(self, key, dim):
        self.key, self.dim = key, dim

    def get_dim(self):
        return self.dim

    def __call__(self, batch):
        return batch[self.key]


class XtBBCAPairwiseDistancesPairFeat(_Feat):
    """Named as upstream's step feature, which is how `PairSplit` finds it."""


def _builder():
    torch.manual_seed(0)
    builder = torch.nn.Module()
    factory = torch.nn.Module()
    factory.linear_out = torch.nn.Linear(5 + 6, 8, bias=False)
    factory.ln_out = torch.nn.LayerNorm(8)
    factory.feat_creators = [_Feat("rel", 5), XtBBCAPairwiseDistancesPairFeat("dist", 6)]
    factory.ret_zero = False
    builder.init_repr_factory = factory
    builder.cond_factory = object()
    builder.adaln = types.SimpleNamespace(norm=types.SimpleNamespace(eps=1e-5))
    return builder


def _batch(seed, n=7):
    g = torch.Generator().manual_seed(seed)
    return {"padding_mask": torch.ones(1, n, dtype=torch.bool), "rel": torch.randn(1, n, n, 5, generator=g)}


class _Tensor:
    live = 0

    def __init__(self):
        type(self).live += 1
        self.allocated = True

    def is_allocated(self):
        return self.allocated


@pytest.fixture
def card(monkeypatch):
    """A `PairOnCard` whose uploads are counted stand-ins: `_Tensor.live` is the card's allocation count."""
    def deallocate(t):
        assert t.allocated
        t.allocated = False
        _Tensor.live -= 1

    monkeypatch.setattr(_Tensor, "live", 0)
    monkeypatch.setitem(sys.modules, "ttnn", types.SimpleNamespace(
        deallocate=deallocate, from_torch=lambda *a, **k: _Tensor(), float32=None, bfloat16=None,
        ROW_MAJOR_LAYOUT=None, TILE_LAYOUT=None))
    monkeypatch.setitem(sys.modules, "tt_bio.tenstorrent", types.SimpleNamespace(upload=lambda *a, **k: _Tensor()))
    split = P.PairSplit(_builder())
    return split, P.PairOnCard(split, device=None)


def test_a_drop_leaves_neither_the_host_snapshot_nor_the_device_tensors(card):
    split, on_card = card
    weights = _Tensor.live  # the split weights are the model's and stay
    x = _batch(1)
    first = split.constant(x)
    on_card._constant(first, npad=1)
    on_card.release(keep=split.kept)  # the end of a design, as the engine does it
    assert split._kept is not None and _Tensor.live == weights + 1  # kept for the same account's next design

    assert account_state.drop_all() == 2
    assert split._kept is None and split.kept is None and on_card._const is None
    assert _Tensor.live == weights

    again = split.constant(x)  # the same input after the drop: built again, to the same bits
    assert again is not first
    assert torch.equal(again.proj, first.proj) and torch.equal(again.scales, first.scales)
    on_card._constant(again, npad=1)
    assert _Tensor.live == weights + 1


def test_without_a_drop_the_same_account_keeps_its_constant(card):
    split, _ = card
    x = _batch(1)
    assert split.constant(P._snapshot(x)) is split.constant(x)


def test_every_holder_of_input_state_is_registered(monkeypatch):
    """The module caches of RFD3 and the card neighbour index register at import; emptying is their drop."""
    pytest.importorskip("ttnn")
    import importlib

    from tt_bio import dknn
    from tt_bio.rfd3 import model as M

    importlib.reload(dknn), importlib.reload(M)  # register into this test's registry
    caches = (M._UPLOAD_CACHE, M._STATIC_KNN_CACHE, M._NN_ROWS_CACHE, M._DKNN_STATIC_CACHE, M._ATTN_INDEX_CACHE,
              M._CSS_STEP, dknn._MASKS)
    M._STATIC_KNN_CACHE[(4, 2)] = M._NN_ROWS_CACHE[(4, 2)] = M._ATTN_INDEX_CACHE["k"] = object()
    account_state.drop_all()
    assert not any(caches)


def test_a_dock_forgets_its_receptor():
    from tt_bio.diffdock import esm
    from tt_bio.diffdock.score_model import HostScoreNetwork

    enc = esm.memoize(lambda seq: torch.zeros(1, len(seq) + 2, 4))
    esm._ENCODERS["test"] = enc
    account_state.register(esm.drop_embeddings)
    try:
        enc("MKV")
        host = HostScoreNetwork(types.SimpleNamespace(config=None, receptor_cache=("tower",)))
        host._confidence_receptor = ("key", "centre", "receptor")
        assert enc.cache
        account_state.drop_all()
        assert not enc.cache and host._confidence_receptor == (None, None, None)
        assert host.model.receptor_cache is None
    finally:
        del esm._ENCODERS["test"]


def test_a_conditioning_memo_is_freed(monkeypatch):
    """AdaLN's `(s_scale, s_bias)` memo and a transformer layer's output gate are projections of one
    input's conditioning; RF3 builds these modules bare, so each drops its own."""
    pytest.importorskip("ttnn")
    from tt_bio import tenstorrent as T

    freed = []
    monkeypatch.setattr(account_state, "free", lambda *ts: freed.extend(ts))
    adaln, layer = object.__new__(T.AdaLN), object.__new__(T.DiffusionTransformerLayer)
    trans = object.__new__(T.ConditionedTransitionBlock)
    adaln._s_memo, adaln._s_memo_src = ("scale", "bias"), "s"
    adaln._sig_memo = ("sig", adaln._s_memo)
    layer.s_o, layer._s_o_src = "gate", "s"
    trans._s_o, trans._s_o_src = "tgate", "s"
    adaln.drop(), layer.drop(), trans.drop()
    assert freed == ["scale", "bias", "sig", "gate", "tgate"]
    assert adaln._s_memo is adaln._s_memo_src is adaln._sig_memo is None
    assert layer.s_o is layer._s_o_src is trans._s_o is trans._s_o_src is None
    adaln.drop(), layer.drop(), trans.drop()  # nothing kept: nothing to free
    assert freed == ["scale", "bias", "sig", "gate", "tgate", None, None]
