"""Card-free unit tests for rfn-bh-nontrunk-gap fixes."""
import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from tt_bio.rfd4 import network as N

ROOT = Path(__file__).resolve().parents[1]


def _make_stub_net(batch: dict, *, pair_on_card: bool = True, depth_cond: bool = True, cond_b1: bool = False):
    seen_cond_b = []
    seen_mod_b = []

    class _Glue:
        condition_on_recycle_remaining = depth_cond
        custom_channel_names = ()

        def __init__(self):
            self.pair_split = SimpleNamespace(modulation=self._modulation)

        def conditioning(self, b, recycle_remaining):
            n_b = int(b["padding_mask"].shape[0])
            seen_cond_b.append(n_b)
            t_val = b["t"]["bb_ca"][:, None, None]
            rem = 0.0 if recycle_remaining is None else float(recycle_remaining)
            tok = b["padding_mask"].float()[..., None]
            return tok * (t_val + 0.1 * rem) + torch.arange(4, dtype=torch.float32).view(1, 1, 4)

        def _modulation(self, b):
            n_b = int(b["padding_mask"].shape[0])
            seen_mod_b.append(n_b)
            t_val = b["t"]["bb_ca"][:, None]
            return t_val + torch.tensor([[1.0, 2.0]]), t_val + torch.tensor([[3.0, 4.0]])

    class _Trunk:
        builds_pair = pair_on_card

    net = N.FlowNetwork(_Glue(), _Trunk(), batch, condition_on_recycle_remaining=depth_cond, cond_b1=cond_b1)
    net._like = torch.zeros((1, 0, 3), dtype=torch.float32)
    return net, seen_cond_b, seen_mod_b


def test_batch_is_b1_nested():
    assert N._batch_is_b1({"a": torch.zeros(1, 4), "nested": {"b": torch.ones(1, 2, 3)}, "s": "x"})
    assert not N._batch_is_b1({"a": torch.zeros(2, 4)})
    assert not N._batch_is_b1({"a": torch.zeros(1, 4), "nested": {"b": torch.ones(3, 2)}})


def test_conditioning_default_keeps_full_b():
    batch = {
        "padding_mask": torch.ones(1, 6, dtype=torch.bool),
        "cond": {"cath": torch.zeros(1, 6, dtype=torch.long)},
    }
    net, seen_cond_b, seen_mod_b = _make_stub_net(batch, pair_on_card=True, depth_cond=True)
    conds, (gamma, beta) = net._conditioning({"bb_ca": 0.25}, depth=3, n_designs=8)
    assert seen_cond_b == [8, 8, 8]
    assert seen_mod_b == [8]
    assert len(conds) == 3
    for c in conds:
        assert tuple(c.shape) == (8, 6, 4)
        assert c.stride(0) != 0
    assert tuple(gamma.shape) == (8, 2) and gamma.stride(0) != 0
    assert tuple(beta.shape) == (8, 2) and beta.stride(0) != 0


def test_conditioning_dedups_b1_batch():
    batch = {
        "padding_mask": torch.ones(1, 6, dtype=torch.bool),
        "cond": {"cath": torch.zeros(1, 6, dtype=torch.long)},
    }
    net, seen_cond_b, seen_mod_b = _make_stub_net(batch, pair_on_card=True, depth_cond=True, cond_b1=True)
    conds, (gamma, beta) = net._conditioning({"bb_ca": 0.25}, depth=3, n_designs=8)
    assert seen_cond_b == [1, 1, 1]
    assert seen_mod_b == [1]
    assert len(conds) == 3
    for c in conds:
        assert tuple(c.shape) == (8, 6, 4)
        assert c.stride(0) == 0
        assert torch.equal(c, c[:1].expand(8, -1, -1))
    assert tuple(gamma.shape) == (8, 2) and gamma.stride(0) == 0
    assert tuple(beta.shape) == (8, 2) and beta.stride(0) == 0


def test_conditioning_keeps_full_b_when_batch_varies():
    batch = {
        "padding_mask": torch.tensor([[True, True, False], [True, False, False]]),
    }
    net, seen_cond_b, seen_mod_b = _make_stub_net(batch, pair_on_card=True, depth_cond=False, cond_b1=True)
    conds, (gamma, beta) = net._conditioning({"bb_ca": 0.5}, depth=2, n_designs=2)
    assert seen_cond_b == [2]
    assert seen_mod_b == [2]
    assert tuple(conds[0].shape) == (2, 3, 4)
    assert not torch.equal(conds[0][0], conds[0][1])
    assert tuple(gamma.shape) == (2, 2) and tuple(beta.shape) == (2, 2)


def _extract_frozenset_assign(path: Path, name: str) -> frozenset[str]:
    tree = ast.parse(path.read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            if isinstance(node.value, ast.Call) and node.value.args:
                return frozenset(ast.literal_eval(node.value.args[0]))
            return frozenset(ast.literal_eval(node.value))
    raise AssertionError(f"{name} not found in {path}")


def test_nontrunk_levers_opt_in_only():
    levers = ("ae_fast_decoder", "cond_b1")
    try:
        from tt_bio import tenstorrent as TT
        from tt_bio.rfd4 import trunk as TR
    except ModuleNotFoundError:
        tt_src = ROOT / "tt_bio" / "tenstorrent.py"
        tr_src = ROOT / "tt_bio" / "rfd4" / "trunk.py"
        for lv in levers:
            assert lv in _extract_frozenset_assign(tt_src, "LEVERS")
            assert lv in _extract_frozenset_assign(tt_src, "UNGRADED_LEVERS")
            assert lv in _extract_frozenset_assign(tr_src, "TRAIN_DROPS")
            for line in tr_src.read_text().splitlines():
                if any(k in line for k in ("NORMAL_LEVERS", "FAST_LEVERS")) and lv in line:
                    raise AssertionError(f"{lv} leaked into default set: {line}")
        return

    for lv in levers:
        assert lv in TT.LEVERS
        assert lv in TT.UNGRADED_LEVERS
        assert lv in TR.TRAIN_DROPS
        for s in (
            TT.NORMAL_LEVERS,
            TT.FAST_LEVERS,
            TR.NORMAL_LEVERS,
            TR.FAST_LEVERS,
            TR.BH_NORMAL_LEVERS,
            TR.BH_FAST_LEVERS,
            TR.WH_NORMAL_LEVERS,
            TR.WH_FAST_LEVERS,
        ):
            assert lv not in s


def test_pack_conds_host_stride0_fast_path():
    TR = pytest.importorskip("tt_bio.rfd4.trunk")
    stub = object.__new__(TR.Trunk)
    stub._all_adaln_gw = True
    stub._levers = frozenset({"mask_at_mix"})
    stub.dtype = "bf16"

    base = torch.tensor([[[1.0, 2.0, 3.0]]]).expand(1, 5, 3)
    c_bcast = base.expand(8, 5, 3)
    mask_all = torch.ones(1, 5, dtype=torch.bool).expand(8, 5)
    mask_part = torch.tensor([[True, True, True, False, False]]).expand(8, 5)
    mask_diff = torch.tensor(
        [[True, True, False, False, False]] + [[True, True, True, False, False]] * 7
    )
    c_bad = torch.tensor([[[1.0, 2.0, 3.0], [1.0, 2.0, 3.0], [9.0, 2.0, 3.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]])
    c_bad_bcast = c_bad.expand(8, 5, 3)

    captured = []

    def fake_upload(t, dtype, device):
        captured.append(t.clone())
        return t

    with patch.object(TR, "upload", side_effect=fake_upload):
        res = stub.pack_conds_host([c_bcast, c_bcast], mask_all, device=None)
        assert res is not None and res[1] == (2, 1)
        assert tuple(captured[-1].shape) == (2, 32, 3)

        res_p = stub.pack_conds_host([c_bcast], mask_part, device=None)
        assert res_p is not None and res_p[1] == (1, 1)

        res_bad = stub.pack_conds_host([c_bad_bcast], mask_diff, device=None)
        assert res_bad is None


def test_autoencoder_fast_decoder_flag_forwarding():
    AE = pytest.importorskip("tt_bio.rfd4.autoencoder")
    seen = {}

    def fake_half(folded, *, fast_on_device=False):
        seen[folded] = fast_on_device
        return SimpleNamespace(device=None)

    with (
        patch.object(AE.AF, "tables", return_value={}),
        patch.object(AE.AF, "fold", side_effect=lambda sd, p, dt: p),
        patch.object(AE, "AEHalf", side_effect=fake_half),
    ):
        AE.RFD4AutoEncoder({}, parts=("encoder", "decoder"), fast_encoder=False, fast_decoder=True)
    assert seen == {"encoder": False, "decoder": True}
