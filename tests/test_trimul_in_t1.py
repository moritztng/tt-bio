"""T1 (`trimul_tail.fused_in_ln`) host-side plumbing, no device.

What can be checked without a card: the CB budget per core at c_z = 128 against Blackhole's L1, that
every circular buffer the three kernels name is in the descriptor's plan, that T1's weights are the
incumbent in-projection's columns, and the kernels' page / slot / gather arithmetic (mirrored in
`trimul_tail.t1_*_page`, tied to the C++ by the exact expressions below) by emulating the whole data
flow tile by tile in float64 against the model's math. The kernels themselves have never run; the
device check is perf/spd_trimul/in_t1.py.

Run: TT_VISIBLE_DEVICES= python3 -m pytest tests/test_trimul_in_t1.py
"""
import re
from pathlib import Path

import pytest
import torch
import ttnn

from tt_bio import tenstorrent as T
from tt_bio import trimul_tail as TTL

KDIR = Path(TTL.__file__).resolve().parent / "kernels" / "trimul_in_t1"
L1_PER_CORE = 1_572_864          # Blackhole worker L1; a CB total above it TT_THROWs at program creation
L1_ALLOCATOR_BANK = 1_461_760    # what `_l1_bank_bytes` reads on Blackhole (its docstring)
KT, CT2, NTG = 4, 8, 4           # c_z 128, hidden 128, g_out 128: openfold3's trimul


# ---------------------------------------------------------------- CB budget

@pytest.mark.parametrize("mask", [False, True])
def test_cb_budget_fits_l1(mask):
    total = TTL.t1_cb_bytes(KT, CT2, NTG, mask)
    assert total == (911_360 if not mask else 987_136)
    assert total < L1_PER_CORE
    assert total <= 0.85 * L1_ALLOCATOR_BANK      # t1_eligible's own gate
    # N only sets units per core: at 512 tokens, 256 units of 32 row tiles over the 11 x 10 grid.
    split = TTL.t1_split((512 // 32) ** 2, 110)
    assert sum(n for _, n in split) == 256 and max(n for _, n in split) == 3


@pytest.mark.parametrize("mask", [False, True])
def test_cb_budget_rfd4_gathers_8_per_barrier(mask):
    """RFD4's key (c_z 384, hidden 256) stages 8 gathered tiles per read barrier (T1_NB), the others gin_moved's 2."""
    assert TTL._t1_nb_pref((12, 16, 12)) == 8 and TTL._t1_nb_pref((8, 16, 8)) == TTL.GIN_MOVE_NB
    b8, b2 = (TTL.t1_cb_bytes(12, 16, 12, mask, nb=nb, w8=True) for nb in (8, 2))
    assert TTL.t1_cb_bytes(12, 16, 12, mask, w8=True) == b8 == b2 + 12 * 2048
    assert b8 <= 0.85 * L1_ALLOCATOR_BANK


@pytest.mark.parametrize("mask", [False, True])
def test_rfd4_splits_the_gather_at_nb_8(mask, monkeypatch):
    """RFD4's key gathers on both data-movement cores at NB 8 with or without the mask (c_2's two channel tiles become
    one per core, the reader stages its own 2 * NB); so does ESMFold2's (8, 16, 8); the other keys keep the writer alone."""
    import tt_bio.tenstorrent as T_
    monkeypatch.setattr(T_, "_l1_bank_bytes", lambda: L1_ALLOCATOR_BANK)
    one = TTL.t1_cb_bytes(12, 16, 12, mask, w8=True)
    assert TTL.t1_cb_bytes(12, 16, 12, mask, w8=True, split=True) == one + 16 * 2048
    assert TTL.t1_dm((12, 16, 12), mask, True) == (8, True)
    assert TTL.t1_dm((12, 16, 12), mask, True, b8=True) == (8, True)   # bfp8 a / b: the split and the holds fit
    assert TTL.t1_cb_bytes(12, 16, 12, mask, w8=True, split=True, b8=True, il=8) < one + 16 * 2048
    assert TTL.t1_dm((12, 16, 12), mask, False)[1] is False          # bf16 weights: no room
    assert TTL.t1_dm((8, 16, 8), mask, True)[1] is True               # ESMFold2's c_z 256 key, in T1_SPLIT
    assert TTL.t1_dm((4, 8, 4), mask, True)[1] is True                # Boltz-2's c_z 128 key, in T1_SPLIT
    assert TTL.t1_dm((12, 24, 12), mask, True)[1] is False


@pytest.mark.parametrize("mask", [False, True])
def test_split_lever_reaches_channel_group_plans(mask, monkeypatch):
    """trimul_t1split gathers on both cores on the channel-group plans too (Mol-1's c_z 448, and 320 with bf16
    weights at 256 tokens); the T1_SPLIT table alone stays on one-launch keys."""
    import tt_bio.tenstorrent as T_
    monkeypatch.setattr(T_, "_l1_bank_bytes", lambda: L1_ALLOCATOR_BANK)
    for key, w8 in [((10, 20, 10), False), ((14, 28, 14), False), ((14, 28, 14), True)]:
        assert TTL.t1_plan(key, w8)[0] > 1
        assert TTL.t1_dm(key, mask, w8, split=True) == (TTL.GIN_MOVE_NB, True)
        assert TTL.t1_dm(key, mask, w8)[1] is False


@pytest.mark.parametrize("mask", [False, True])
def test_cb_budget_fits_l1_c256(mask):
    """c_z 256 in one launch of 32-row units would need ~1.9 MB a core; its plan fits the gate."""
    assert TTL.T1_PLANS[(8, 16, 8)] == (2, 16)
    assert TTL.t1_cb_bytes(8, 16, 8, mask) <= 0.85 * L1_ALLOCATOR_BANK


@pytest.mark.parametrize("mask", [False, True])
def test_cb_budget_fits_l1_c384(mask):
    """c_z 384 (OpenDDE): three channel groups of 8-row units, about the c_z 256 plan's footprint."""
    assert TTL.T1_PLANS[(12, 24, 12)] == (3, 8)
    assert TTL.t1_cb_bytes(12, 24, 12, mask) <= 0.85 * L1_ALLOCATOR_BANK


@pytest.mark.parametrize("mask", [False, True])
def test_cb_budget_fits_l1_c384_w8(mask):
    """bfp8 resident weights (trimul_t1w8): c_z 384 fits two channel groups, c_z 256 one launch."""
    assert TTL.t1_plan((12, 24, 12), w8=True) == (2, 8)
    assert TTL.t1_plan((12, 24, 12)) == (3, 8) and TTL.t1_plan((8, 16, 8), w8=True) == (1, 16)
    w8 = TTL.t1_cb_bytes(12, 24, 12, mask, w8=True)
    assert w8 <= 0.85 * L1_ALLOCATOR_BANK
    assert w8 < TTL.t1_cb_bytes(12, 24, 12, mask)   # 1.5x the weight tiles a core, at 1088 B a tile not 2048
    assert TTL.t1_cb_bytes(8, 16, 8, mask, w8=True) <= 0.85 * L1_ALLOCATOR_BANK


@pytest.mark.parametrize("w8", [False, True])
def test_t1_fit_reproduces_the_measured_wide_plans(w8):
    """The width rule picks what was hand-measured at OpenDDE's and RFD4's keys (c_z 256 predates 8-row units)."""
    plans = TTL.T1_PLANS_W8 if w8 else TTL.T1_PLANS
    for key in ((12, 24, 12), (12, 16, 12)):
        assert TTL.t1_fit(key, w8, L1_ALLOCATOR_BANK) == plans[key]


@pytest.mark.parametrize("mask", [False, True])
def test_t1_fit_mol1_widths(mask):
    """Mol-1: c_z 320 two channel groups (bfp8 weights one launch), 448 four (ragged g_out), all 8-row units, inside the gate."""
    want = {((10, 20, 10), False): (2, 8), ((10, 20, 10), True): (1, 8),
            ((14, 28, 14), False): (4, 8), ((14, 28, 14), True): (4, 8)}
    for (key, w8), plan in want.items():
        assert TTL.t1_fit(key, w8, L1_ALLOCATOR_BANK) == plan
        assert TTL.t1_cb_bytes(*key, mask, w8=w8, plan=plan) <= 0.85 * L1_ALLOCATOR_BANK
        assert TTL.t1_wide_lever(key) in T.LEVERS
    assert TTL.t1_wide_lever((12, 16, 12)) is None and TTL.t1_wide_lever((4, 8, 4)) is None
    assert set(TTL.T1_WIDE_LEVERS) <= set(T.LEVERS)


def test_t1_ragged_groups_size_g_out_cbs_per_launch():
    """c_z 448's four groups carry 4, 4, 3, 3 g_out tiles. Each launch's c_18 / c_19 hold whole pushes of its own NG;
    a c_19 sized for the largest group wraps inside a 3-tile push and corrupted g_out on the chip."""
    key, plan = (14, 28, 14), (4, 8)
    groups = [TTL.t1_group(28, 14, 4, g) for g in range(4)]
    assert groups == [(0, 7, 0, 4), (7, 7, 4, 4), (14, 7, 8, 3), (21, 7, 11, 3)]
    for _, _, _, ng in groups:
        cbs = dict(TTL.t1_cb_plan(*key, True, plan=plan, ng=ng)[0])
        assert cbs[18] == 14 * ng and cbs[19] % ng == 0


def test_t2_fit_block_by_width():
    """T2 at a c_z = hidden key above 256: one K block, OpenDDE's hand-picked block at 384, Mol-1's 320 and 448."""
    assert TTL.t2_fit_block(12, 12, L1_ALLOCATOR_BANK) == TTL.T2_BLOCK[(12, 12)]
    assert TTL.t2_fit_block(10, 10, L1_ALLOCATOR_BANK) == (4, 10, 1, 4, 1)
    assert TTL.t2_fit_block(14, 14, L1_ALLOCATOR_BANK) == (2, 14, 1, 2, 1)
    assert TTL.t2_wide(10, 10) and TTL.t2_wide(14, 14) and not TTL.t2_wide(8, 8) and not TTL.t2_wide(8, 12)


def test_cb_plan_covers_every_cb_the_kernels_use():
    used = set()
    for f in ("reader.cpp", "compute.cpp", "writer.cpp"):
        used |= {int(i) for i in re.findall(r"CBIndex::c_(\d+)", (KDIR / f).read_text())}
    bf, f32 = TTL.t1_cb_plan(KT, CT2, NTG, True)
    planned = [i for i, _ in bf] + [i for i, _ in f32]
    assert len(planned) == len(set(planned)), "a CB index is planned twice"
    bfg, _ = TTL.t1_cb_plan(12, 24, 12, True)   # c_z 384: channel groups add the T1_LN1 xn CB
    bfs, _ = TTL.t1_cb_plan(12, 16, 12, True, w8=True, split=True)   # T1_SPLIT adds the reader's CBs
    assert len(bfs) == len({i for i, _ in bfs})
    bfh, _ = TTL.t1_cb_plan(12, 16, 12, True, w8=True, split=True, b8=True)   # bfp8 at 8-row items adds the holds
    assert len(bfh) == len({i for i, _ in bfh}) and {i for i, _ in bfh} - {i for i, _ in bfs} == {26, 27}
    bft, _ = TTL.t1_cb_plan(KT, CT2, NTG, True, stats=True)   # T1STATS stages forwarded stats pages in c_22
    assert {i for i, _ in bft} - set(planned) == {22}
    bfm, _ = TTL.t1_cb_plan(KT, CT2, NTG, "gather")   # a mask folded by the gathers: each gathering core's mask tile
    assert {i for i, _ in bfm} - set(planned) == {28} and {3, 6, 15}.isdisjoint(i for i, _ in bfm)
    bfo, _ = TTL.t1_cb_plan(KT, CT2, NTG, True, t1_or=True)   # T1OR stages pi, pj, and pj row-0 backup in c_29..c_31
    assert {i for i, _ in bfo} - set(planned) == {29, 30, 31}
    assert used == set(planned) | {i for i, _ in bfg} | {i for i, _ in bfh} | {22, 28, 29, 30, 31}
    bf0, _ = TTL.t1_cb_plan(KT, CT2, NTG, False)
    assert {3, 6, 15}.isdisjoint(i for i, _ in bf0)


def test_kernel_page_expressions_match_the_python_mirror():
    reader = (KDIR / "reader.cpp").read_text()
    writer = (KDIR / "writer.cpp").read_text()
    gather = (KDIR / "gather.hpp").read_text()
    assert "return ((b * S + xt * 32 + h * IL) * St + yt) * Kt;" in reader
    assert "page += St * Kt" in reader
    assert "noc_async_read_page(k * NTGT + n, wo, w)" in reader
    assert "page0 = ((b * S + xt * 32 + h * IL) * St + yt) * NTGT + N0;" in writer   # page or page0: T1WSTREAM hoists it
    assert "page += St * NTGT" in writer
    assert "const uint32_t off0 = IL == 32 ? 0 : (r0 >> 4) * 2 * FB + (r0 & 15) * RB;" in gather
    assert "get_noc_addr(page, off0)" in gather
    assert "page += SS" in gather
    assert "const uint32_t page = (b * R::CT + R::ch(q)) * 32 * SS + cube;" in writer
    assert "const uint32_t pg = (b * R::CT + R::ch(q)) * 32 * St * St + cube;" in reader
    unit = (KDIR / "unit.hpp").read_text()
    assert "static constexpr uint32_t CT = T1PAIR ? QN / 2 : CT2 / 2;" in unit
    assert "return T1PAIR ? q - Q0 < QN / 2 : q < CT2 / 2;" in unit
    assert "return T1PAIR ? (q - Q0) % (QN / 2) : (q < CT ? q : q - CT);" in unit
    # Compute masks both a and b when MASK is set (bfp8 exponent-block pad leak in b).
    assert "const bool masked = MASK;" in (KDIR / "compute.cpp").read_text()
    # T1_SPLIT: compute's even channel indices (from the launch's first) go to the reader, the odd ones to the writer.
    assert "for (uint32_t qi = T1SPLIT; qi < QN; qi += 1 + T1SPLIT)" in writer
    assert "for (uint32_t qi = 0; qi < QN; qi += 2)" in reader
    assert "T1SPLIT && !(qi & 1) ? out_rd_cb : out_cb" in (KDIR / "compute.cpp").read_text()


# ---------------------------------------------------------------- weights

def _ckpt(K, h, cz, g):
    return {"g_in.weight": torch.randn(2 * h, K, generator=g) / K ** 0.5,
            "p_in.weight": torch.randn(2 * h, K, generator=g) / K ** 0.5,
            "g_out.weight": torch.randn(cz, K, generator=g) / K ** 0.5}


def test_t1_weights_are_the_incumbents_columns():
    g = torch.Generator().manual_seed(1)
    w = _ckpt(128, 128, 128, g)
    g_in_t, p_in_t = w["g_in.weight"].t(), w["p_in.weight"].t()
    wpT, wgT, wgo = TTL.t1_host_weights(g_in_t, p_in_t, w["g_out.weight"].t())
    assert tuple(wpT.shape) == tuple(wgT.shape) == (2 * 128, 128)
    assert tuple(wgo.shape) == (128, 128)
    # `_gp_in_gated(hidden, 1)` on the torch side: the fused chunk, regrouped [p_a | p_b], [g_a | g_b].
    for split in (False, True):
        prev = T.set_trimul_gp_bank_split(split)
        try:
            (fused,) = T.TriangleMultiplication._gp_fused_order(None, (g_in_t, p_in_t), 128, 1)
            col = lambda r: fused[:, T.gp_off(r, 128):T.gp_off(r, 128) + 128]  # noqa: E731
            assert torch.equal(torch.cat([col("p_a"), col("p_b")], -1).t(), wpT)
            assert torch.equal(torch.cat([col("g_a"), col("g_b")], -1).t(), wgT)
        finally:
            T.set_trimul_gp_bank_split(prev)


# ---------------------------------------------------------------- tile emulation

FACE, TB_EL = 16, 1024


def _tile_to_faces(t):
    """A 32 x 32 tile in the device's face order: faces (0,0) (0,1) (1,0) (1,1), 16 x 16 row-major."""
    return torch.cat([t[r:r + 16, c:c + 16].reshape(-1) for r in (0, 16) for c in (0, 16)])


def _faces_to_tile(f):
    t = torch.empty(32, 32, dtype=f.dtype)
    for i, (r, c) in enumerate(((0, 0), (0, 16), (16, 0), (16, 16))):
        t[r:r + 16, c:c + 16] = f[i * 256:(i + 1) * 256].reshape(16, 16)
    return t


def _pages(x):
    """Interleaved tile pages of a tiled tensor, row-major over (rows / 32, cols / 32)."""
    rows = x.reshape(-1, x.shape[-1])
    R, Cc = rows.shape
    return [rows[r:r + 32, c:c + 32] for r in range(0, R, 32) for c in range(0, Cc, 32)]


def _mask_cut(mtile_faces, il):
    """reader.cpp's mask cut, in 32-bit words of a bf16 tile: row il of the mask tile to row 0."""
    words = mtile_faces.reshape(-1, 2)            # two bf16 per uint32
    dst = torch.zeros(512, 2, dtype=mtile_faces.dtype)
    s0 = (((il >> 4) * 2) * 256 + (il & 15) * 16) // 2
    for k in range(8):
        dst[k] = words[s0 + k]
        dst[128 + k] = words[s0 + 128 + k]
    return _faces_to_tile(dst.reshape(-1))


def _gather(src_tiles_faces, c, il=32, r0=0):
    """writer.cpp's gather (element offsets = byte offsets / 2): row c of the `il` tiles -> rows
    r0 .. r0 + il - 1 of the staged output tile, in faces; then its writes, as (offset, length)."""
    TB, FB, RB = 1024, 256, 16
    src = torch.cat(src_tiles_faces)
    st = torch.full((TB_EL,), float("nan"), dtype=src.dtype)
    s0 = (c >> 4) * 2 * FB + (c & 15) * RB
    for i in range(il):
        r = r0 + i
        d = (r >> 4) * 2 * FB + (r & 15) * RB
        st[d:d + RB] = src[s0 + i * TB:s0 + i * TB + RB]
        st[d + FB:d + FB + RB] = src[s0 + i * TB + FB:s0 + i * TB + FB + RB]
    off0 = 0 if il == 32 else (r0 >> 4) * 2 * FB + (r0 & 15) * RB
    wlen = TB if il == 32 else (2 * FB if il == 16 else il * RB)
    writes = [(off0, wlen)] + ([(off0 + FB, wlen)] if il < 16 else [])
    return st, writes


@pytest.mark.parametrize("S,masked,K,rows", [(64, True, 128, 32), (96, False, 128, 32), (64, True, 128, 16),
                                             (96, False, 128, 16), (64, True, 256, 16), (96, False, 256, 16),
                                             (64, True, 384, 8), (96, False, 384, 8), (64, True, 320, 8),
                                             (96, False, 448, 8), (64, True, 384, 4), (96, False, 128, 4)])
def test_emulated_data_flow_matches_the_model(S, masked, K, rows):
    """The kernels' loops, page for page, against float64 torch: one launch of 32-row units at
    c_z 128 (or of 16-row halves, t1_rows), two channel groups of 16-row units writing half tiles
    at c_z 256, three of 8-row units at 384; Mol-1's 320 and 448 on t1_fit's two and four groups (448's g_out split 4, 4, 3, 3)."""
    d = torch.float64
    h = cz = K
    St, Kt, ct2, ct, ntg = S // 32, K // 32, 2 * h // 32, h // 32, cz // 32
    groups, IL = (TTL.T1_PLANS.get((Kt, ct2, ntg)) or TTL.t1_fit((Kt, ct2, ntg), False, L1_ALLOCATOR_BANK))[0], rows
    H = 32 // IL
    g = torch.Generator().manual_seed(S)
    w = {k: v.to(d) for k, v in _ckpt(K, h, cz, g).items()}
    z = (torch.randn(1, S, S, K, generator=g) * 2 + torch.randn(1, S, S, 1, generator=g)).to(d)
    gamma = (1 + 0.1 * torch.randn(K, generator=g)).to(d)
    beta = (0.1 * torch.randn(K, generator=g)).to(d)
    m = (torch.rand(1, S, S, generator=g) > 0.2).to(d) if masked else None

    # The model (openfold3 / the incumbent route): mask on a only, before the (0,3,1,2) move.
    zn = torch.nn.functional.layer_norm(z, (K,), gamma, beta, 1e-5)
    gi, pi = zn @ w["g_in.weight"].t(), zn @ w["p_in.weight"].t()
    a_ref = pi[..., :h] * torch.sigmoid(gi[..., :h])
    b_ref = pi[..., h:] * torch.sigmoid(gi[..., h:])
    if masked:
        a_ref = a_ref * m[..., None]
    a_ref, b_ref = a_ref.permute(0, 3, 1, 2), b_ref.permute(0, 3, 1, 2)
    go_ref = zn @ w["g_out.weight"].t()

    wpT, wgT, wgo = TTL.t1_host_weights(w["g_in.weight"].t(), w["p_in.weight"].t(),
                                        w["g_out.weight"].t())
    WP, WG = _pages(wpT), _pages(wgT)             # ct2 x Kt tiles each
    WOP = _pages(wgo)                             # Kt x ntg tiles
    gam = _pages(torch.nn.functional.pad(gamma[None], (0, 0, 0, 31)))   # row 0 carries the vector
    bet = _pages(torch.nn.functional.pad(beta[None], (0, 0, 0, 31)))
    Z = _pages(z)
    M = _pages(m) if masked else None
    a_pages, b_pages, g_pages = {}, {}, {}

    ab_faces = {}                                 # (is_a, page) -> the output tile in faces
    for grp in range(groups):
        Q0, qn, N0, ng = TTL.t1_group(ct2, ntg, groups, grp)
        # reader: c_0 = pages Q0 * Kt .. of Wp^T then of Wg^T; c_18 slot k * ng + n = page k * ntg + N0 + n
        W = WP[Q0 * Kt:(Q0 + qn) * Kt] + WG[Q0 * Kt:(Q0 + qn) * Kt]
        WO = [WOP[k * ntg + N0 + n] for k in range(Kt) for n in range(ng)]
        for c0, n in TTL.t1_split(St * St * H, 7):    # an odd core count, so splits are uneven
            for u in range(c0, c0 + n):
                b, xt, hh, yt = u // (St * St * H), (u // (St * H)) % St, (u // St) % H, u % St
                # reader + compute 1: layer_norm per row tile h * IL + il into slot dt * IL + il
                xn = [None] * (IL * Kt)
                for il in range(IL):
                    row = torch.cat([Z[TTL.t1_x_page(b, xt, yt, hh * IL + il, dt, St, Kt)]
                                     for dt in range(Kt)], 1)
                    mu = row.mean(1, keepdim=True)
                    xc = row - mu
                    rstd = 1 / torch.sqrt((xc * xc).mean(1, keepdim=True) + 1e-5)
                    for dt in range(Kt):
                        t = xc[:, dt * 32:(dt + 1) * 32] * rstd
                        xn[dt * IL + il] = t * gam[dt][0:1] + bet[dt][0:1]      # bcast row 0
                # compute 2 + writer: g_out in z's layout
                for il in range(IL):
                    for nn in range(ng):
                        acc = sum(xn[k * IL + il] @ WO[k * ng + nn] for k in range(Kt))
                        g_pages[TTL.t1_g_page(b, xt, yt, hh * IL + il, N0 + nn, St, ntg)] = acc
                # compute 3: per channel tile q, IL transposed products, gate, mask, then the gather
                for qq in range(qn):
                    q = Q0 + qq
                    P = [sum(W[qq * Kt + k] @ xn[k * IL + il].t() for k in range(Kt)) for il in range(IL)]
                    G = [torch.sigmoid(sum(W[(qn + qq) * Kt + k] @ xn[k * IL + il].t() for k in range(Kt)))
                         for il in range(IL)]
                    out = []
                    for il in range(IL):
                        o = P[il] * G[il]
                        if masked and q < ct:
                            mt = _mask_cut(_tile_to_faces(M[(b * St + xt) * St + yt]), hh * IL + il)
                            o = o * mt[0:1]                                       # mul_bcast_rows
                        out.append(_tile_to_faces(o))
                    for c in range(32):
                        key = (q < ct, TTL.t1_ab_page(b, q, c, xt, yt, ct, St))
                        buf = ab_faces.setdefault(key, torch.full((TB_EL,), float("nan"), dtype=d))
                        st, writes = _gather(out, c, IL, hh * IL)
                        for o, n in writes:
                            buf[o:o + n] = st[o:o + n]
    for (is_a, page), f in ab_faces.items():
        (a_pages if is_a else b_pages)[page] = _faces_to_tile(f)

    def unpages(pages, shape):
        cols, R = shape[-1], 1
        for s in shape[:-1]:
            R *= s
        full = torch.empty(R, cols, dtype=d)
        nc = cols // 32
        assert sorted(pages) == list(range(R // 32 * nc))
        for p, t in pages.items():
            full[(p // nc) * 32:(p // nc + 1) * 32, (p % nc) * 32:(p % nc + 1) * 32] = t
        return full.reshape(shape)

    assert torch.allclose(unpages(a_pages, (1, h, S, S)), a_ref, rtol=0, atol=1e-10)
    assert torch.allclose(unpages(b_pages, (1, h, S, S)), b_ref, rtol=0, atol=1e-10)
    assert torch.allclose(unpages(g_pages, (1, S, S, cz)), go_ref, rtol=0, atol=1e-10)


# ---------------------------------------------------------------- eligibility, no device

class _Fake:
    def __init__(self, shape, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mem=None, padded=None):
        self.shape, self.padded_shape = tuple(shape), tuple(padded or shape)
        self.dtype, self.layout = dtype, layout
        self._mem = mem or ttnn.DRAM_MEMORY_CONFIG

    def memory_config(self):
        return self._mem


def _args(S=512, K=128, h=128, N=128):
    return dict(x=_Fake([1, S, S, K]), ln_w=_Fake([K], padded=[32, K]), ln_b=_Fake([K], padded=[32, K]),
                wpT=_Fake([2 * h, K]), wgT=_Fake([2 * h, K]), wgo=_Fake([K, N]))


def test_eligibility(monkeypatch):
    monkeypatch.setattr(T, "_l1_bank_bytes", lambda: L1_ALLOCATOR_BANK)
    monkeypatch.setattr(TTL, "T1", False)
    assert TTL.t1_eligible(**_args()) == "off"
    with T.levers("trimul_t1"):           # the lever alone serves the call (it was inert on 2227e169f)
        assert TTL.t1_eligible(**_args()) is None
    monkeypatch.setattr(TTL, "T1", True)
    assert TTL.t1_eligible(**_args()) is None
    assert TTL.t1_eligible(**_args(), mask=_Fake([1, 512, 512])) is None
    assert TTL.t1_eligible(**_args(), mask=_Fake([1, 512, 500], padded=[1, 512, 512])) == "mask"
    assert TTL.t1_eligible(**_args(K=256)) == "key=8x8x4"            # c_z 256 with hidden 128: no plan
    assert TTL.t1_eligible(**_args(K=256, h=256, N=256)) == "c256_off"  # protenix / esmfold2: own lever until graded
    with T.levers("trimul_t1_c256"):     # a wide plan's lever turns T1 on for that plan alone
        assert TTL.t1_eligible(**_args(K=256, h=256, N=256)) is None
        monkeypatch.setattr(TTL, "T1", False)
        assert TTL.t1_eligible(**_args(K=256, h=256, N=256)) is None
        assert TTL.t1_eligible(**_args()) == "off"                        # c_z 128 stays off
        monkeypatch.setattr(TTL, "T1", True)
    assert TTL.t1_eligible(**_args(K=384, h=384, N=384)) == "c384_off"  # opendde: own lever until graded
    with T.levers("trimul_t1_c384"):
        assert TTL.t1_eligible(**_args(K=384, h=384, N=384)) is None
    for c in (320, 448):                                                 # Mol-1: a lever per width, on t1_fit's plan
        assert TTL.t1_eligible(**_args(K=c, h=c, N=c)) == f"c{c}_off"
        with T.levers(f"trimul_t1_c{c}"):
            assert TTL.t1_eligible(**_args(K=c, h=c, N=c)) is None
    assert TTL.t1_eligible(**_args(h=64)) == "key=4x4x4"
    a = _args()
    a["ln_w"] = _Fake([128], dtype=ttnn.float32)
    assert TTL.t1_eligible(**a) == "ln_params"
    a = _args()
    a["x"] = _Fake([1, 500, 500, 128], padded=[1, 512, 512, 128])
    assert TTL.t1_eligible(**a) == "act_shape"
    a = _args()
    a["x"] = _Fake([1, 512, 512, 128], mem=ttnn.L1_MEMORY_CONFIG)
    assert TTL.t1_eligible(**a) == "memcfg"
    monkeypatch.setattr(T, "_l1_bank_bytes", lambda: 1_000_000)      # a smaller part: refuse, not throw
    assert TTL.t1_eligible(**_args(), mask=_Fake([1, 512, 512])) == "l1"


def test_call_site_is_inert_when_off(monkeypatch):
    monkeypatch.setattr(TTL, "T1", False)
    tm = object.__new__(T.TriangleMultiplication)     # no weights, no device: must not be touched
    before = list(TTL.T1_STATS)
    assert tm._t1_in(None, None, 512, [1, 512, 512, 128]) is None
    assert TTL.T1_STATS == before


# ---------------------------------------------------------------- work split

@pytest.mark.parametrize("units,ncores,want", [
    (256, 110, 2),   # 512 tokens on a p150a: 78 % -> 93 %
    (256, 64, 1),    # 512 tokens on a full 8x8 grid: already balanced
    (256, 56, 1),    # Wormhole 8x7: 91 % either way
    (1024, 110, 1),  # 1024 tokens: 93 % -> 98 %, under the 10 % bar
    (144, 110, 2),   # 384 tokens: 65 % -> 87 %
])
def test_balance_split(units, ncores, want):
    assert TTL.balance_split(units, ncores) == want


@pytest.mark.parametrize("plan_il,units,ncores,want", [
    (32, 256, 110, 16),   # c_z 128 at 512 tokens on a p150a: halves
    (32, 256, 64, 32),
    (16, 256, 110, 16),   # c_z 256 / 384 plans keep their own rows
    (8, 256, 110, 8),
])
def test_t1_rows(plan_il, units, ncores, want, monkeypatch):
    monkeypatch.setattr(TTL, "T1_ROWS", 0)
    assert TTL.t1_rows(plan_il, units, ncores) == want
    monkeypatch.setattr(TTL, "T1_ROWS", 16)
    assert TTL.t1_rows(plan_il, units, ncores) == min(plan_il, 16)


@pytest.mark.parametrize("grid,items,want", [
    ((12, 10), 512, (12, 9)),    # Galaxy BH at 512 tokens: 5 rounds on 108 cores as on 120
    ((11, 10), 512, (11, 10)),   # p300c: no slack
    ((13, 10), 256, (13, 10)),   # p150a, whole units: 2 rounds need all 10 rows
    ((12, 10), 1024, (12, 10)),  # 9 rounds need 114 cores
    ((8, 8), 16, (8, 2)),        # one round needs two rows of eight
])
def test_t1_grid(grid, items, want):
    assert TTL.t1_grid(grid, items) == want
    rounds = lambda g: -(-items // (g[0] * g[1]))  # noqa: E731
    assert rounds(want) == rounds(grid) and (want[1] == 1 or rounds((want[0], want[1] - 1)) > rounds(grid))


@pytest.mark.parametrize("plan_il,units,ncores,want", [
    (8, 64, 110, 4),      # OpenDDE v2 c_z 512 at 256 tokens on a p300c: 256 items 78 % -> 512 items 93 %
    (8, 256, 110, 8),     # 512 tokens: 1024 items already 93 %
    (8, 1024, 110, 8),    # 1024 tokens
    (8, 64, 130, 8),      # 256 tokens on a p150a: 256 items 98 %
    (16, 64, 110, 4),     # a 16-row plan halves twice where each step pays
    (32, 256, 110, 16),   # whole units keep balance_split's single halving
])
def test_t1_rows_il4(plan_il, units, ncores, want, monkeypatch):
    monkeypatch.setattr(TTL, "T1_ROWS", 0)
    with T.levers({"trimul_t1_il4"}):
        assert TTL.t1_rows(plan_il, units, ncores) == want
    assert TTL.t1_rows(plan_il, units, ncores) == (plan_il // TTL.balance_split(units, ncores) if plan_il == 32
                                                   else plan_il)


@pytest.mark.parametrize("St,cores", [(16, 110), (16, 130), (8, 110), (12, 7)])
def test_t1_pair_items_cover_each_face_pair_on_one_core(St, cores):
    """bfp8 at 8-row items (kernels/trimul_in_t1/unit.hpp): every (b, xt, h, yt) once, items 2k and 2k + 1 the two
    halves of one face pair, and every core runs whole pairs, so the second item can write both items' exponents."""
    H = 4
    nu = 2 * St * St * H
    units = [TTL.t1_unit(u, St, H, pair=True) for u in range(nu)]
    assert sorted(units) == sorted(TTL.t1_unit(u, St, H) for u in range(nu))
    for k in range(0, nu, 2):
        (b0, x0, h0, y0), (b1, x1, h1, y1) = units[k], units[k + 1]
        assert (b0, x0, y0) == (b1, x1, y1) and h0 % 2 == 0 and h1 == h0 + 1
    split = TTL.t1_split(nu, cores, pair=True)
    assert sum(n for _, n in split) == nu and all(u0 % 2 == 0 and n % 2 == 0 for u0, n in split)
    assert all(split[i][0] + split[i][1] == split[i + 1][0] for i in range(len(split) - 1))


def test_t1_pairs_only_where_balance_is_free():
    """bfp8 at 8-row items needs whole face pairs per core; T1 pairs only where that keeps the busiest core's count."""
    items = lambda n: (n // 32) ** 2 * 4  # noqa: E731
    assert TTL.t1_pair_free(items(512), 110) and TTL.t1_pair_free(items(384), 110)
    assert not TTL.t1_pair_free(items(256), 110)                    # 3 items -> 4 on the busiest p300c core
    assert TTL.t1_pair_free(items(256), 130) and TTL.t1_pair_free(items(512), 130)
    assert not TTL.t1_pair_free(items(384), 130)                    # 5 -> 6 on a p150a
    # `near` (trimul_t1b8_near) adds one item on a core that runs seven or more, and nothing below that
    assert not TTL.t1_pair_free(items(352), 72) and TTL.t1_pair_free(items(352), 72, near=True)           # 7 -> 8
    assert not TTL.t1_pair_free(4 * items(352), 72) and TTL.t1_pair_free(4 * items(352), 72, near=True)   # 27 -> 28
    assert not TTL.t1_pair_free(items(256), 110, near=True) and not TTL.t1_pair_free(items(384), 130, near=True)
    assert all(TTL.t1_pair_free(nu, c, near=True) for nu in range(2, 4000, 2) for c in (72, 110, 130)
               if TTL.t1_pair_free(nu, c))


TILE = 32


def _route(q, ct2, q0, qn, pair):
    """unit.hpp t1_q::Route: (is a, channel tile in the launch's own output)."""
    if pair:
        return q - q0 < qn // 2, (q - q0) % (qn // 2)
    return q < ct2 // 2, q if q < ct2 // 2 else q - ct2 // 2


def test_t1_pair_rows_put_each_groups_a_and_b_on_the_same_channels():
    """trimul_t1_gx: with the weight rows in t1_pair_rows order, every T1PAIR launch writes a and b of the same
    channels, and each output channel tile gets the weight rows the whole-hidden launch would give it."""
    import torch
    for ct2, groups in ((32, 8), (32, 4), (24, 3), (16, 2)):
        h = ct2 * TILE // 2
        w = torch.arange(2 * h, dtype=torch.float32)[:, None].expand(2 * h, 3)
        wp = TTL.t1_pair_rows(w, groups)
        assert sorted(wp[:, 0].tolist()) == w[:, 0].tolist()      # a permutation of the rows
        for g in range(groups):
            q0, qn, _, _ = TTL.t1_group(ct2, ct2 // 2, groups, g)
            for q in range(q0, q0 + qn):
                is_a, ch = _route(q, ct2, q0, qn, True)
                row = int(wp[q * TILE, 0])                         # the stored row tile q reads
                want = (g * (qn // 2) + ch) * TILE + (0 if is_a else h)
                assert row == want, (ct2, groups, g, q)
        # default routing unchanged: tile q is row q of [a | b]
        for q in range(ct2):
            is_a, ch = _route(q, ct2, 0, ct2, False)
            assert (ch + (0 if is_a else ct2 // 2)) == q


def test_t1_reuses_descriptors_and_rebinds_buffers(monkeypatch):
    from types import SimpleNamespace

    builds, launches = [], []

    def build(*args, **kwargs):
        builds.append((args[-2] is not None, args[-1]))
        return dict(kernels=[SimpleNamespace() for _ in range(3)], mc=[], sems=[], cbs=[])

    def launch(tensors, program):
        reader, writer, _ = program.kernels
        launches.append((reader.common_runtime_args, writer.common_runtime_args))

    monkeypatch.setattr(T, "_l1_bank_bytes", lambda: L1_ALLOCATOR_BANK)
    monkeypatch.setattr(TTL, "_CACHE", {})
    monkeypatch.setattr(TTL, "T1_STATS", [0, 0])
    monkeypatch.setattr(TTL, "_build_t1", build)
    monkeypatch.setattr(_Fake, "device", lambda self: None, raising=False)
    monkeypatch.setattr(_Fake, "buffer_address", lambda self: id(self), raising=False)
    monkeypatch.setattr(ttnn, "allocate_tensor_on_device", lambda shape, *args: _Fake(shape))
    monkeypatch.setattr(ttnn, "ProgramDescriptor", SimpleNamespace)
    monkeypatch.setattr(ttnn, "generic_op", launch)
    with T.levers("trimul_t1"):
        for with_stats in (False, False, True, True, False):
            args = _args()
            stats = _Fake([1, 512, 16, 64], ttnn.float32, ttnn.ROW_MAJOR_LAYOUT) if with_stats else None
            outputs = TTL.fused_in_ln(**args, grid=(12, 10), ckc=(ttnn.MathFidelity.HiFi3, False, True, False),
                                      stats=stats)
            rd, wr = launches[-1]
            assert rd[0] == id(args["x"])
            assert rd[7:] == list(map(id, outputs[:2])) + ([id(stats)] if with_stats else [])
            assert wr == list(map(id, outputs))
        mask = _Fake([1, 512, 512])
        monkeypatch.setattr(TTL, "T1_GMASK", True)
        monkeypatch.setattr(TTL, "T1_L1_OUTPUT", "b")
        from tt_bio import triatt_qkv
        monkeypatch.setattr(triatt_qkv, "_free_l1", lambda dev: L1_ALLOCATOR_BANK)
        monkeypatch.setattr(TTL, "T1_ROWS", 8)
        opts = dict(**_args(), grid=(12, 10), ckc=(ttnn.MathFidelity.HiFi3, False, True, False), mask=mask)
        with pytest.raises(ValueError, match="binary mask"):
            TTL.fused_in_ln(**opts)
        monkeypatch.setattr(TTL, "T1_GMASK_STATS", [0])
        outputs = TTL.fused_in_ln(**dict(opts, mask=None))
        assert launches[-1][1] == list(map(id, outputs))
        assert TTL.T1_GMASK_STATS == [0]
        for gather in (False, True, False, True):
            monkeypatch.setattr(TTL, "T1_GMASK", gather)
            outputs = TTL.fused_in_ln(**opts, mask01=True)
            assert launches[-1][1] == list(map(id, outputs)) + ([id(mask)] if gather else [])
        assert TTL.T1_GMASK_STATS == [2]
    assert builds == [(False, False), (True, False), (False, False), (False, False), (False, True)]


def test_direct_operands_fit_beside_t1(monkeypatch):
    monkeypatch.setattr(TTL, "T1_L1_OUTPUT", "ab")
    bf, _ = TTL.t1_cb_plan(4, 8, 4, True, il=4)
    assert 24 not in dict(bf) and 25 not in dict(bf)
    assert dict(bf)[2] == dict(bf)[19] == 4
    banks = 120
    operand = -(-(512 * 512 * 128 // 1024) // banks) * 2048
    room = L1_ALLOCATOR_BANK - 2 * operand
    assert TTL.t1_cb_bytes(4, 8, 4, True, il=4) <= room < TTL.t1_cb_bytes(4, 8, 4, True, il=8)


def test_bh_t1_fast_schedule_and_t2_pacing_leave_wormhole_untouched(monkeypatch):
    """BH T1 fast CBs (skip_rd_stage, dbl_out, ln_batch) fit alongside L1 operand a, and BH T2 defaults
    (batched LN, NOC credit pacing, reader-side z) are inert on Wormhole."""
    l1_a = -(-(128 * 512 * 512 // 1024) // 120) * 2048
    cb = TTL.t1_cb_bytes(4, 8, 4, True, nb=8, split=True, il=4, skip_rd_stage=True, dbl_out=True, ln_batch=True)
    assert cb + l1_a <= L1_ALLOCATOR_BANK
    x_l1 = _Fake([1, 512, 512, 128], mem=ttnn.L1_MEMORY_CONFIG)
    g_bf = _Fake([1, 512, 512, 128])
    monkeypatch.setattr(T, "is_wormhole", lambda: False)
    assert TTL._t2_zw(4, 4, x_l1) is False
    assert TTL._t2_pace(4, 4, x_l1, g_bf, None, psig=0) == (4, 1, 0)
    assert TTL._t2_pace(4, 4, x_l1, g_bf, None, psig=2) == (4, 2, 0)
    assert TTL._t2_ln_batch_on(4, 4, 4, False, False, None, 0, None, L1_ALLOCATOR_BANK, psig=2) is True
    monkeypatch.setattr(T, "is_wormhole", lambda: True)
    assert TTL._t2_zw(4, 4, x_l1) is True
    assert TTL._t2_pace(4, 4, x_l1, g_bf, None, psig=2) == (0, 0, 0)
    assert TTL._t2_ln_batch_on(4, 4, 4, False, False, None, 0, None, L1_ALLOCATOR_BANK, psig=2) is False
    with T.levers("trimul_sig_lut2"):
        assert TTL._sigpoly(True) == 1
    with T.levers("trimul_t1_lut2z"):
        assert TTL._sigpoly(True, allow_lut2z=True) == 1
    monkeypatch.setattr(T, "is_wormhole", lambda: False)
    with T.levers("trimul_t1_lut2z"):
        assert TTL._sigpoly(True) == 1                      # T2 never sees SIGPOLY=4
        assert TTL._sigpoly(True, allow_lut2z=True) == 4    # T1 sees SIGPOLY=4 on Blackhole
    with T.levers("trimul_t1_lut2z_c4"):
        assert TTL._sigpoly(True) == 1                      # T2 never sees SIGPOLY=4
        assert TTL._sigpoly(True, allow_lut2z=True) == 4    # T1 sees SIGPOLY=4 on Blackhole
    monkeypatch.setattr(T, "is_wormhole", lambda: True)
    with T.levers("trimul_t1_lut2z_c4"):
        assert TTL._sigpoly(True, allow_lut2z=True) == 1    # BH-only
    from tt_bio.rfd4 import trunk as TR
    assert "trimul_t1_lut2z_c4" in T.LEVERS
    assert "trimul_t1_lut2z_c4" in T.UNGRADED_LEVERS
    assert "trimul_t1_lut2z_c4" in TR.TRAIN_DROPS
    for s in (TR.NORMAL_LEVERS, TR.FAST_LEVERS, TR.BH_NORMAL_LEVERS, TR.BH_FAST_LEVERS,
              TR.WH_NORMAL_LEVERS, TR.WH_FAST_LEVERS):
        assert "trimul_t1_lut2z_c4" not in s
    # BH T1 fused-gate + gather-mask CB plans fit alongside L1 operand a on 12x9 (IL=16) and 12x10 (IL=8).
    l1_a_108 = -(-(128 * 512 * 512 // 1024) // 108) * 2048
    cb16 = TTL.t1_cb_bytes(4, 8, 4, "gather", nb=4, split=True, il=16, fg=True, ln_batch=True, fgd=2, zpre=1)
    assert cb16 + l1_a_108 <= L1_ALLOCATOR_BANK
    cb8 = TTL.t1_cb_bytes(4, 8, 4, "gather", nb=4, split=True, il=8, fg=True, ln_batch=True, fgd=4, zpre=2)
    assert cb8 + l1_a <= L1_ALLOCATOR_BANK


def test_opendde_bh_arms_trimul_t1_wstream_and_reaches_c512(monkeypatch):
    """OpenDDE BH normal and --fast arm bit-exact trimul_t1_wstream, and c_z=512 streams in one launch."""
    from types import SimpleNamespace
    from tt_bio import opendde

    assert "trimul_t1_wstream" in opendde.BH_NORMAL_LEVERS
    assert "trimul_t1_wstream" in opendde.BH_FAST_LEVERS
    assert "trimul_t1_wstream" not in opendde.NORMAL_LEVERS
    assert "trimul_t1_wstream" in opendde.WH_FAST_LEVERS  # promoted in whx-ddev2-mol1-w2 (WH_FAST_W2)

    monkeypatch.setattr(T, "_l1_bank_bytes", lambda: L1_ALLOCATOR_BANK)
    monkeypatch.setattr(TTL, "_CACHE", {})
    monkeypatch.setattr(TTL, "T1_STATS", [0, 0])
    monkeypatch.setattr(TTL, "T1_WS_STATS", [0])
    monkeypatch.setattr(TTL, "_build_t1",
                        lambda *a, **kw: dict(kernels=[SimpleNamespace() for _ in range(3)], mc=[], sems=[], cbs=[]))
    monkeypatch.setattr(_Fake, "device", lambda self: None, raising=False)
    monkeypatch.setattr(_Fake, "buffer_address", lambda self: id(self), raising=False)
    monkeypatch.setattr(ttnn, "allocate_tensor_on_device", lambda shape, *a: _Fake(shape))
    monkeypatch.setattr(ttnn, "deallocate", lambda *a, **kw: None)
    monkeypatch.setattr(ttnn, "ProgramDescriptor", SimpleNamespace)
    launches = []
    monkeypatch.setattr(ttnn, "generic_op", lambda tensors, program: launches.append(program))

    with T.levers("trimul_t1_c512,trimul_t1split,trimul_t1_wstream"):
        TTL.fused_in_ln(**_args(S=512, K=512, h=512, N=512), grid=(12, 10),
                        ckc=(ttnn.MathFidelity.HiFi3, False, True, False), sp=True)
    assert TTL.T1_WS_STATS == [1]
    assert len(launches) == 1


def test_t1_fgate_under_wstream_waits_pops_and_uses_stream_stride():
    """Guard against T1FGATE+T1WSTREAM hang (Mol-1 c_z=448): compute must wait/pop 2*Kt per qi and stride by Kt."""
    from pathlib import Path
    src = (Path(__file__).resolve().parents[1] / "tt_bio" / "kernels" / "trimul_in_t1" / "compute.cpp").read_text()
    fg_block = src.split("#if T1FGATE", 1)[1].split("auto emit_g =", 1)[0]
    assert "constexpr uint32_t W_STRIDE = T1WSTREAM ? Kt : QN * Kt;" in fg_block
    assert "mm_block_init_short(w_cb, xn_cb, true, 2, 2, W_STRIDE);" in fg_block
    assert "matmul_block(w_cb, xn_cb, i0, i1, 0, true, 2, 2, W_STRIDE);" in fg_block
    assert "cb_wait_front(w_cb, 2 * Kt);" in fg_block
    assert "cb_pop_front(w_cb, 2 * Kt);" in fg_block

