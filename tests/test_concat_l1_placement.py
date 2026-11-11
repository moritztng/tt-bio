"""An L1 join destination is checked against what L1 holds at the join, and goes to DRAM when it does not fit.

The case it was written from, Wormhole Galaxy chip (72 L1 banks of 1395424 B), c_z 512 refiner at Ns 224
(118 aa, msa_free): the pair transition's static gate admitted an L1 destination for its update, and the
join of its row blocks then asked for "51380224 B L1 buffer across 72 banks, where each bank needs to store
714752 B ... allocated: 716800 B, free: 678624 B, largest free block: 678624 B" and the fold died. The
numbers below are that allocator line. Host-only: ttnn's memory view and concat are stubbed.
"""
from __future__ import annotations

import types

import pytest
import ttnn

from tt_bio import tenstorrent as T

WH_BANKS = 72
WH_BANK = 1395424
PAIR = (1, 224, 224, 512)


class _Part:
    def __init__(self, shape):
        self.padded_shape = shape
        self.dtype = ttnn.bfloat16

    def device(self):
        return "dev"


@pytest.fixture
def chip(monkeypatch):
    state = {"lcf": WH_BANK, "views": 0, "concat_mc": "unset"}

    def view(device, buffer_type):
        state["views"] += 1
        assert buffer_type == ttnn.BufferType.L1
        return types.SimpleNamespace(num_banks=WH_BANKS, largest_contiguous_bytes_free_per_bank=state["lcf"])

    def concat(parts, dim, memory_config=None):
        state["concat_mc"] = memory_config
        return "joined"

    monkeypatch.setattr(ttnn, "get_memory_view", view)
    monkeypatch.setattr(ttnn, "concat", concat)
    return state


def _halves():
    return [_Part((1, 112, 224, 512)), _Part((1, 112, 224, 512))]


def test_bank_share_is_the_allocators_own_number(chip):
    """The per-bank size the check prices is the 714752 B the allocator asked for."""
    chip["lcf"] = 714752
    assert T._l1_placeable_now("dev", PAIR, ttnn.bfloat16)
    chip["lcf"] = 714752 - 2048
    assert not T._l1_placeable_now("dev", PAIR, ttnn.bfloat16)


def test_occupied_l1_sends_the_join_to_dram(chip):
    chip["lcf"] = 678624
    before = T.CONCAT_L1_DECLINED[0]
    assert T._concat_to(_halves(), 1, ttnn.L1_MEMORY_CONFIG) == "joined"
    assert chip["concat_mc"] == ttnn.DRAM_MEMORY_CONFIG
    assert T.CONCAT_L1_DECLINED[0] == before + 1


def test_room_in_l1_keeps_the_callers_destination(chip):
    before = T.CONCAT_L1_DECLINED[0]
    T._concat_to(_halves(), 1, ttnn.L1_MEMORY_CONFIG)
    assert chip["concat_mc"] == ttnn.L1_MEMORY_CONFIG
    assert T.CONCAT_L1_DECLINED[0] == before


def test_dram_and_default_destinations_never_read_the_allocator(chip):
    T._concat_to(_halves(), 1, ttnn.DRAM_MEMORY_CONFIG)
    assert chip["concat_mc"] == ttnn.DRAM_MEMORY_CONFIG
    T._concat_to(_halves(), 1, None)
    assert chip["concat_mc"] is None
    assert chip["views"] == 0
