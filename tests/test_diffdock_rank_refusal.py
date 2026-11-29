"""A ranking pass the card refuses beside the rollout's cached graphs frees them and runs again."""

import types

import pytest
import torch


def test_a_refused_ranking_pass_frees_the_cached_graphs_and_runs_again():
    """7R6J_2I7 on a Blackhole: the rollout left 30.8 GB of graphs on the card and the ranking
    pass died on its first upload. Any other error still propagates."""
    from tt_bio.diffdock.device import DeviceScoreNetwork, GraphCache
    cache, calls = GraphCache(), []
    cache.get("k", torch.zeros(2, 4), lambda: {"t": None})
    net = object.__new__(DeviceScoreNetwork)
    net.convs = {"a": types.SimpleNamespace(graphs=cache)}
    net.confidence_convs, net._confidence = {}, None

    def confidence(graph, poses, convolve=None):
        calls.append(len(cache.entries))
        if len(calls) == 1:
            raise RuntimeError(
                "TT_FATAL @ bank_manager.cpp:439: false\nOut of Memory: Not enough space to "
                "allocate 2363514880 B DRAM buffer across 8 banks, where each bank needs to store "
                "295440384 B, but bank size is 4278190016 B (allocated: 3847776256 B, free: "
                "430413760 B, largest free block: 288260736 B)")
        return "ranked"
    net.host = types.SimpleNamespace(confidence=confidence)
    assert net.confidence(None, None) == "ranked" and calls == [1, 0]
    net.host = types.SimpleNamespace(confidence=lambda *a, **k: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        net.confidence(None, None)
