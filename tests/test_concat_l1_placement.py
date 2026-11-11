"""An L1 join destination is a hint: when the allocator refuses it at the join, the join is redone in DRAM.

The case it was written from, Wormhole Galaxy chip (72 L1 banks of 1395424 B), c_z 512 refiner at Ns 224
(118 aa, msa_free): the pair transition's static gate admitted an L1 destination for its update, and the
join of its row blocks then asked for "51380224 B L1 buffer across 72 banks, where each bank needs to store
714752 B ... allocated: 716800 B, free: 678624 B, largest free block: 678624 B" and the fold died. A
`get_memory_view` check before the join read the whole bank as free on that chip, so the allocator's own
refusal is what decides. The message below is that allocator line. Host-only: ttnn's concat is stubbed.
"""
from __future__ import annotations

import pytest
import ttnn

from tt_bio import tenstorrent as T

WH_REFUSAL = ("TT_FATAL @ /project/tt_metal/impl/allocator/bank_manager.cpp:439: false\n"
              "Out of Memory: Not enough space to allocate 51380224 B L1 buffer across 72 banks, where each bank "
              "needs to store 714752 B, but bank size is 1395424 B (allocated: 716800 B, free: 678624 B, "
              "largest free block: 678624 B)")


class _Part:
    def __init__(self, shape):
        self.padded_shape = shape
        self.dtype = ttnn.bfloat16


@pytest.fixture
def chip(monkeypatch):
    state = {"refuse_l1": None, "calls": []}

    def concat(parts, dim, memory_config=None):
        state["calls"].append(memory_config)
        if memory_config is not None and memory_config.buffer_type == ttnn.BufferType.L1 and state["refuse_l1"]:
            raise state["refuse_l1"]
        return "joined"

    monkeypatch.setattr(ttnn, "concat", concat)
    return state


def _halves():
    return [_Part((1, 112, 224, 512)), _Part((1, 112, 224, 512))]


def test_refused_l1_join_is_redone_in_dram(chip):
    chip["refuse_l1"] = RuntimeError(WH_REFUSAL)
    before = T.CONCAT_L1_DECLINED[0]
    assert T._concat_to(_halves(), 1, ttnn.L1_MEMORY_CONFIG) == "joined"
    assert chip["calls"] == [ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG]
    assert T.CONCAT_L1_DECLINED[0] == before + 1


def test_room_in_l1_keeps_the_callers_destination(chip):
    before = T.CONCAT_L1_DECLINED[0]
    T._concat_to(_halves(), 1, ttnn.L1_MEMORY_CONFIG)
    assert chip["calls"] == [ttnn.L1_MEMORY_CONFIG]
    assert T.CONCAT_L1_DECLINED[0] == before


def test_other_errors_are_not_retried(chip):
    chip["refuse_l1"] = RuntimeError("TT_THROW: Statically allocated circular buffers clash with L1 buffers")
    with pytest.raises(RuntimeError, match="circular buffers"):
        T._concat_to(_halves(), 1, ttnn.L1_MEMORY_CONFIG)
    assert chip["calls"] == [ttnn.L1_MEMORY_CONFIG]


def test_dram_and_default_destinations_pass_through(chip):
    T._concat_to(_halves(), 1, ttnn.DRAM_MEMORY_CONFIG)
    T._concat_to(_halves(), 1, None)
    assert chip["calls"] == [ttnn.DRAM_MEMORY_CONFIG, None]
