"""A ranking pass or a denoising chunk the card refuses beside cached graphs frees them and runs again."""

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


def test_a_refused_denoising_chunk_frees_the_cached_graphs_before_the_narrower_one():
    """7A9H_TPP after 6M2B_EZO on a Wormhole: the last complex's graphs stayed on the card, every
    width down to one pose was refused beside them and the dock failed. `run._roll_out` hands the
    chunker `model.drop_trace`, so the network has to offer it."""
    from tt_bio.diffdock.device import DeviceScoreNetwork, GraphCache
    from tt_bio.sample_chunks import denoise_in_chunks
    cache, seen = GraphCache(), []
    cache.get("last complex", torch.zeros(2, 4), lambda: {"t": None})
    net = object.__new__(DeviceScoreNetwork)
    net.convs, net.confidence_convs = {"a": types.SimpleNamespace(graphs=cache)}, {}

    def run(chunk, width):
        seen.append((chunk.shape[0], len(cache.entries)))
        if cache.entries:
            raise RuntimeError(
                "TT_FATAL @ bank_manager.cpp:439: false\nOut of Memory: Not enough space to "
                "allocate 241238016 B DRAM buffer across 12 banks, where each bank needs to store "
                "20103168 B, but bank size is 1073741792 B (allocated: 1062847456 B, free: "
                "10894336 B, largest free block: 6384128 B)")
        return chunk
    x = torch.arange(10.0)[:, None]
    out, width = denoise_in_chunks(x, 10, run, reset=net.drop_trace)
    assert torch.equal(out, x) and width == 5 and seen[:2] == [(10, 1), (5, 0)]
