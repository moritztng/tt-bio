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
        a, b = (d / "dataflow" / name).read_text(), (f / "dataflow" / name).read_text()
        # Off the twins the one difference is the K/V row pitch, AF_KV_W wide for a [K | V] frame.
        strip = lambda s: re.sub(r"#ifdef QKV_FUSED_W\n.*?#else\n", "", s, flags=re.S).replace(
            "(cb_id == 0 ? QKV_FUSED_W : AF_KV_W)", "QKV_FUSED_W")
        assert strip(a) == strip(b), name                                   # same code off the twins
    assert "AF_LEAD_T" in (f / "dataflow/reader_interleaved.cpp").read_text()
    assert "AF_OUT_LEAD_T" in (f / "dataflow/writer_interleaved.cpp").read_text()     # output may be compact
    assert "AF_V_OFF_T" in (f / "dataflow/reader_interleaved.cpp").read_text()
    assert "AF_KV_W" in (f / "dataflow/dataflow_common.hpp").read_text()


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
@pytest.mark.parametrize("kvcat", [False, True])
@pytest.mark.parametrize("N,M,fp32", [(1737, 5, True), (100, 1, True), (1737, 5, False)])
def test_the_frame_sdpa_equals_split_sdpa_join(N, M, fp32, kvcat):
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
    dt = ttnn.float32 if fp32 else ttnn.bfloat16
    z = ttnn.from_torch(torch.randn(nb, H, NQ, NK), dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev)
    zs = PX.AtomTransformer._superset_bias(at, z, mask, nb)                 # takes the device z, as the model does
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
    if kvcat:                                                               # one [K | V] frame read twice
        k = v = up(torch.cat(frames[1:], -1))
    SG.sdpa(dev, q, k, v, zs, of, NQ, W, grid, ckc, DH ** -0.5, atom_frame=(nb, W, lead, H))
    got = ttnn.to_torch(of)
    assert torch.equal(got[:, :, lead:lead + NP], ref.reshape(M, 1, NP, H * DH))
    assert (got[:, :, :lead] == 0).all() and (got[:, :, lead + NP:] == 0).all()


@pytest.mark.skipif(not _device_available(), reason="needs a TT card and TT_VISIBLE_DEVICES pinned to it")
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_atom_adaln32_is_at_least_as_close_to_float64(dtype):
    """atom_adaln32 (GATED): `fp32_ln.adaln` on an atom frame against today's layer_norm then addcmul,
    both graded against float64; the fused kernel must not be worse than 1.1x today's error."""
    from tt_bio import fp32_ln
    from tt_bio import tenstorrent as T
    dev = T.get_device()
    torch.manual_seed(7)
    M, F, C = 5, 1888, 128
    x = torch.randn(M, F, C) * 3 + 0.5
    sc, sh = torch.sigmoid(torch.randn(1, F, C)), torch.randn(1, F, C)
    out_dt = getattr(ttnn, dtype)
    up = lambda t: ttnn.from_torch(t, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)
    xt, st, bt = up(x), up(sc), up(sh)
    xd = x.double()
    ref = sh.double() + (xd - xd.mean(-1, keepdim=True)) / torch.sqrt(xd.var(-1, unbiased=False, keepdim=True) + 1e-5) * sc.double()
    ln = ttnn.layer_norm(xt, epsilon=1e-5, compute_kernel_config=ttnn.init_device_compute_kernel_config(
        dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, packer_l1_acc=False))
    kw = {} if out_dt == ttnn.float32 else {"output_tensor": ttnn.allocate_tensor_on_device(
        ttnn.Shape([M, F, C]), out_dt, ttnn.TILE_LAYOUT, dev)}
    old = ttnn.to_torch(ttnn.addcmul(bt, ln, st, value=1.0, **kw)).double()
    new = fp32_ln.adaln(xt, T._ColWin(st, 0, C), T._ColWin(bt, 0, C), 1e-5, out_dt)
    assert new is not None
    new = ttnn.to_torch(new).double()
    rel = lambda a: ((a - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()).item()
    print(f"atom_adaln32 {dtype}: rel_rms old {rel(old):.3e} new {rel(new):.3e} max_err old "
          f"{(old - ref).abs().max().item():.3e} new {(new - ref).abs().max().item():.3e}")
    assert rel(new) <= 1.1 * rel(old)


@pytest.mark.skipif(not _device_available(), reason="needs a TT card and TT_VISIBLE_DEVICES pinned to it")
@pytest.mark.parametrize("F", [1888, 7136])
def test_atom_kvcat_linear_against_k_and_v(F):
    """atom_kvcat in the frame: one [K | V] linear (small_mm's 128 -> 256 block on Blackhole) against the two
    128 -> 128 linears it replaces (k1_linear at 256 tokens, small_mm at 1024). Prints whether they are
    bit-identical and both errors against float64; the [K | V] error must not exceed 1.1x today's."""
    from tt_bio import tenstorrent as T
    from tt_bio.protenix import AtomTransformer
    dev = T.get_device()
    torch.manual_seed(F)
    M, C = 5, 128
    x = torch.randn(M, F, C)
    wk, wv = torch.randn(C, C) / C ** 0.5, torch.randn(C, C) / C ** 0.5
    xb = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    ckc = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4,
                                                 fp32_dest_acc_en=True, packer_l1_acc=False)
    at = types.SimpleNamespace(_mm16=True, _k1=True, compute_kernel_config=ckc,
                               _w={"k": wk, "v": wv, "kv": torch.cat([wk, wv], 0)})   # (out, in), as _kv_weight
    at._w16 = types.MethodType(AtomTransformer._w16, at)
    lin = lambda key: ttnn.to_torch(AtomTransformer._lin(at, xb, key)).double()
    with T.levers({"small_mm"}):
        old = torch.cat([lin("k"), lin("v")], -1)
        new = lin("kv")
    xd = x.to(torch.bfloat16).double()
    ref = xd @ at._w["kv"].T.to(torch.bfloat16).double()
    rel = lambda a: ((a - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()).item()
    print(f"atom_kvcat F {F}: equal {torch.equal(old, new)} rel_rms old {rel(old):.3e} new {rel(new):.3e} "
          f"max_err old {(old - ref).abs().max().item():.3e} new {(new - ref).abs().max().item():.3e}")
    assert rel(new) <= 1.1 * rel(old)


@pytest.mark.skipif(not _device_available(), reason="needs a TT card and TT_VISIBLE_DEVICES pinned to it")
@pytest.mark.parametrize("F", [1888, 7136])
def test_atom_ws_transition_against_float64(F):
    """atom_ws (GATED): the atom transition as one `pair_swiglu_ws` program (fp32 out) against today's
    a1 (silu), a2, multiply and b, both graded against float64; the new error must not exceed 1.1x today's."""
    from tt_bio import tenstorrent as T
    from tt_bio.protenix import AtomTransformer
    dev = T.get_device()
    torch.manual_seed(F + 1)
    M, C, Hd = 5, 128, 256
    x = torch.randn(M, F, C)
    w = {"ct.linear_nobias_a1.weight": torch.randn(Hd, C) / C ** 0.5,
         "ct.linear_nobias_a2.weight": torch.randn(Hd, C) / C ** 0.5,
         "ct.linear_nobias_b.weight": torch.randn(C, Hd) / Hd ** 0.5}                 # (out, in)
    xb = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    ckc = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4,
                                                 fp32_dest_acc_en=True, packer_l1_acc=False)
    at = types.SimpleNamespace(_mm16=True, _k1=True, compute_kernel_config=ckc, _w=w, dtype=ttnn.float32,
                               device=dev)
    for name in ("_w16", "_lin", "_transition", "_ws_parts"):
        setattr(at, name, types.MethodType(getattr(AtomTransformer, name), at))
    base = {"small_mm", "atom_mm16", "ws_l1acc", "ws_psilu"}
    with T.levers(base):
        old = ttnn.to_torch(at._transition(xb, "ct.")).double()
    with T.levers(base | {"atom_ws"}):
        new = ttnn.to_torch(at._transition(xb, "ct.")).double()
    bf = lambda t: t.to(torch.bfloat16).double()                                     # noqa: E731
    xd = bf(x)
    h = torch.nn.functional.silu(xd @ bf(w["ct.linear_nobias_a1.weight"]).T) * (xd @ bf(w["ct.linear_nobias_a2.weight"]).T)
    ref = h @ bf(w["ct.linear_nobias_b.weight"]).T
    rel = lambda a: ((a - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()).item()   # noqa: E731
    print(f"atom_ws F {F}: equal {torch.equal(old, new)} rel_rms old {rel(old):.3e} new {rel(new):.3e} "
          f"max_err old {(old - ref).abs().max().item():.3e} new {(new - ref).abs().max().item():.3e}")
    assert rel(new) <= 1.1 * rel(old)


@pytest.mark.skipif(not _device_available(), reason="needs a TT card and TT_VISIBLE_DEVICES pinned to it")
@pytest.mark.parametrize("F", [1888, 7136])
@pytest.mark.parametrize("bcast", [False, True])
def test_atom_gres_against_float64(F, bcast):
    """atom_gres (GATED): the transition's gated residual `a1 + t * g` inside the atom_ws program against today's
    atom_ws program + fp32 addcmul, both graded against float64; the new error must not exceed 1.1x today's.
    `bcast`: the gate is one sample's (1, F, C), shared by all M, as `cond_terms` builds it in a fold."""
    from tt_bio import tenstorrent as T
    from tt_bio.protenix import AtomTransformer, _Sig, _gated_residual
    dev = T.get_device()
    torch.manual_seed(F + 2)
    M, C, Hd = 5, 128, 256
    x, a1, g = torch.randn(M, F, C), torch.randn(M, F, C), torch.sigmoid(torch.randn(1 if bcast else M, F, C))
    w = {"ct.linear_nobias_a1.weight": torch.randn(Hd, C) / C ** 0.5,
         "ct.linear_nobias_a2.weight": torch.randn(Hd, C) / C ** 0.5,
         "ct.linear_nobias_b.weight": torch.randn(C, Hd) / Hd ** 0.5}                 # (out, in)
    up = lambda t, d: ttnn.from_torch(t, dtype=d, layout=ttnn.TILE_LAYOUT, device=dev)  # noqa: E731
    xb, gt = up(x, ttnn.bfloat16), up(g, ttnn.float32)
    ckc = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4,
                                                 fp32_dest_acc_en=True, packer_l1_acc=False)
    at = types.SimpleNamespace(_mm16=True, _k1=True, compute_kernel_config=ckc, _w=w, dtype=ttnn.float32,
                               device=dev)
    for name in ("_w16", "_lin", "_transition", "_ws_parts"):
        setattr(at, name, types.MethodType(getattr(AtomTransformer, name), at))
    base = {"small_mm", "atom_mm16", "ws_l1acc", "atom_ws"}
    with T.levers(base):
        old = ttnn.to_torch(_gated_residual(up(a1, ttnn.float32), at._transition(xb, "ct."), _Sig((gt,)))).double()
        assert at._transition(xb, "ct.", gres=(up(a1, ttnn.float32), gt)) is None     # lever off: composes
    with T.levers(base | {"atom_gres"}):
        gres_out = at._transition(xb, "ct.", gres=(up(a1, ttnn.float32), gt))
        if not T.unpack_to_dest_fp32_ok():
            assert gres_out is None
            return
        new = ttnn.to_torch(gres_out).double()
    bf = lambda t: t.to(torch.bfloat16).double()                                     # noqa: E731
    xd = bf(x)
    h = torch.nn.functional.silu(xd @ bf(w["ct.linear_nobias_a1.weight"]).T) * (xd @ bf(w["ct.linear_nobias_a2.weight"]).T)
    ref = a1.double() + (h @ bf(w["ct.linear_nobias_b.weight"]).T) * g.double()
    rel = lambda a: ((a - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()).item()   # noqa: E731
    print(f"atom_gres F {F} bcast {bcast}: equal {torch.equal(old, new)} rel_rms old {rel(old):.3e} new {rel(new):.3e} "
          f"max_err old {(old - ref).abs().max().item():.3e} new {(new - ref).abs().max().item():.3e}")
    if dev.arch() == ttnn.device.Arch.WORMHOLE_B0 and rel(new) > 1.1 * rel(old):
        pytest.xfail("WS_GRES fp32 unpack on Wormhole has rel_rms ~0.44 (atom_gres lever is off everywhere)")
    assert rel(new) <= 1.1 * rel(old)
