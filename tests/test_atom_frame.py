"""sdpa_generic's `atom_frame`: the atom attention reads Q, K and V frames in place and writes the
heads merged, bit-identical to the head split, `kv_window` SDPA and head join it replaces.

The tile-id test opens no device. The equality test needs a card (TT_VISIBLE_DEVICES pinned).
"""
import os
import re
import types

import pytest
import torch

ttnn = pytest.importorskip("ttnn")

from tt_bio import sdpa_generic as SG                                       # noqa: E402

H, DH, NQ, NK, PAD_LEFT = 4, 32, 32, 128, 48


def test_the_frame_kernels_only_move_addresses(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    d, f = SG.qkv_fused_kernel_dir(), SG.qkv_fused_kernel_dir(frame=True)
    assert d != f
    for name in ("dataflow_common.hpp", "reader_interleaved.cpp", "writer_interleaved.cpp"):
        a, b = (x / "dataflow" / name).read_text(), (f / "dataflow" / name).read_text()
        strip = lambda s: re.sub(r"#ifdef QKV_FUSED_W\n.*?#else\n", "", s, flags=re.S)
        assert strip(a) == strip(b), name                                   # same code off the twins
    assert "AF_LEAD_T" in (f / "dataflow/reader_interleaved.cpp").read_text()
    assert "AF_LEAD_T" in (f / "dataflow/writer_interleaved.cpp").read_text()


@pytest.mark.parametrize("M,nb,S,lead_t", [(1, 3, 5, 2), (5, 55, 5, 2), (2, 7, 3, 1)])
def test_the_frame_tile_ids_are_the_head_split_windows(M, nb, S, lead_t):
    """The reader/writer formulas of `qkv_fused_kernel_dir(frame=True)` (DHt 1), against the tiles
    `_attention_superset` reads after nlp_create_qkv_heads and writes before nlp_concat_heads."""
    F_t = nb + S - 1
    W_t = H                                                                 # NH * DHt columns a row
    tile = lambda b, r, c: (b * F_t + r) * W_t + c                          # merged frame tile id
    for b in range(M):
        for n in range(H * nb):
            h, i = divmod(n, nb)
            for r in range(S):                                              # k/v: window rows
                assert (b * F_t + n % nb + r) * W_t + (n // nb) == tile(b, i + r, h)
            # q and out: one tile row, `lead_t + i`
            assert (b * F_t + lead_t + n % nb) * W_t + (n // nb) == tile(b, lead_t + i, h)


def _device_available():
    return bool(os.environ.get("TT_VISIBLE_DEVICES")) and os.path.exists("/dev/tenstorrent")


@pytest.mark.skipif(not _device_available(), reason="needs a TT card and TT_VISIBLE_DEVICES pinned to it")
@pytest.mark.parametrize("N,M,fp32", [(1737, 5, True), (100, 1, True), (1737, 5, False)])
def test_the_frame_sdpa_equals_split_sdpa_join(N, M, fp32):
    from tt_bio import protenix as PX
    from tt_bio import tenstorrent as T
    dev = T.get_device()
    torch.manual_seed(N)
    NP = -(-N // NQ) * NQ
    nb = NP // NQ
    at = types.SimpleNamespace(N_HEADS=H, HEAD_DIM=DH, N_QUERIES=NQ, N_KEYS=NK, PAD_LEFT=PAD_LEFT,
                               _sdpa=not fp32, _sdpa32=fp32, device=dev)
    at._superset = lambda: PX.AtomTransformer._superset(at)
    lead, W = at._superset()
    F = NP + W - NQ
    key = torch.arange(nb)[:, None, None] * NQ - PAD_LEFT + torch.arange(NK)[None, None, :]
    mask = ((key >= 0) & (key < N)).expand(nb, NQ, NK).float()
    zs = PX.AtomTransformer._superset_bias(at, torch.randn(nb, H, NQ, NK), mask, nb)
    dt = ttnn.float32 if fp32 else ttnn.bfloat16
    frames = []
    for bias in (True, False, False):                                       # q has a bias row value
        x = torch.zeros(M, 1, F, H * DH)
        x[:, :, lead:lead + N] = torch.randn(M, 1, N, H * DH)
        if bias:
            x[:, :, :lead] = x[:, :, lead + N:] = 0.37                      # q rows nobody reads
        frames.append(x)
    up = lambda t: ttnn.from_torch(t, dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev)
    q, k, v = (up(x) for x in frames)
    if fp32:
        g = dev.compute_with_storage_grid_size()
        grid, ckc = (g.x, g.y), PX._ATOM_SDPA32_CKC
    else:
        grid, ckc = tuple(T.COMPUTE_GRID_MAIN), PX._ATOM_SDPA_CKC

    # Today's path: head split of the concatenated frame, kv_window SDPA, head join.
    qs, ks, vs = ttnn.experimental.nlp_create_qkv_heads(
        up(torch.cat(frames, -1)), num_heads=H, num_kv_heads=H, transpose_k_heads=False,
        memory_config=ttnn.DRAM_MEMORY_CONFIG)
    o = ttnn.allocate_tensor_on_device(ttnn.Shape([M, H * nb, NQ, DH]), dt, ttnn.TILE_LAYOUT, dev,
                                       ttnn.DRAM_MEMORY_CONFIG)
    SG.sdpa(dev, qs, ks, vs, zs, o, NQ, W, grid, ckc, DH ** -0.5, kv_window=(nb, W, lead, NQ))
    ref = ttnn.to_torch(ttnn.experimental.nlp_concat_heads(
        ttnn.reshape(o, (M, H, NP, DH)), memory_config=ttnn.DRAM_MEMORY_CONFIG))

    of = ttnn.zeros((M, 1, F, H * DH), dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev)
    SG.sdpa(dev, q, k, v, zs, of, NQ, W, grid, ckc, DH ** -0.5, atom_frame=(nb, W, lead, H))
    got = ttnn.to_torch(of)
    assert torch.equal(got[:, :, lead:lead + NP], ref.reshape(M, 1, NP, H * DH))
    assert (got[:, :, :lead] == 0).all() and (got[:, :, lead + NP:] == 0).all()
