"""Training-side taped wrapper for RFD4 PairOnCard (r4t-perf P2) and zero-pair-PCIe
ResidentPairBuilder (r4t-resident D89).

Lives under `tt_bio/train/` so inference module `tt_bio/rfd4/pair.py` never imports `autograd`.
"""
from __future__ import annotations

from dataclasses import dataclass
import os

import torch
import ttnn

from .. import autograd as ag
from ..rfd4.pair import STEP_FEATURE, PairInputs, PairOnCard, split_bf16


def pair_taped(pc: PairOnCard, p: PairInputs, bridge, batch: dict, dtype=None):
    """The training winner's z_init: the program `pc.__call__` runs, taped. Its backward stays on the card
    and hands the builder's projection and norm weights and the AdaLN's gamma and beta their gradients, so
    neither the pair nor its gradient crosses PCIe and the host never runs a pair-sized backward.

        n1 = x r1,  a = n1 w,  b = a r2,  z = b gamma + beta
        dgamma = sum g b,  dbeta = sum g,  da = r2 (g gamma - b mean(g gamma b)),  dw = sum da n1
        dx = r1 (da w - n1 mean(da w n1)),  dW = dx^T F
    """
    b = int(p.bins.shape[0])
    assert b == 1, "one taped winner a step"
    z = pc(p, 0)
    if dtype is not None and z.dtype != dtype:
        z32, z = z, ttnn.typecast(z, dtype)
        ttnn.deallocate(z32)
    fac = pc.split.builder.init_repr_factory
    W, lnw = fac.linear_out.weight, fac.ln_out.weight
    n, c = int(p.bins.shape[1]), int(W.shape[0])
    leaves = [bridge.up(t, ttnn.float32) for t in (W, lnw.view(1, c), p.gamma.reshape(1, c), p.beta.reshape(1, c))]
    if not any(t.requires_grad for t in leaves):
        return ag.Tensor(z)
    e1, e2 = float(fac.ln_out.eps), float(pc.split.builder.adaln.norm.eps)
    feats = pc.split.features(batch).reshape(n * n, -1)
    k = int(feats.shape[-1])
    kp = -(-k // 32) * 32
    F = ttnn.from_torch(torch.nn.functional.pad(feats, [0, kp - k]).contiguous(), dtype=ttnn.float32,
                        layout=ttnn.TILE_LAYOUT, device=pc.device)
    const = pc._const[2]
    bins = p.bins
    row = lambda v: ttnn.from_torch(v.detach().float().reshape(1, 1, 1, c), dtype=ttnn.float32,
                                    layout=ttnn.TILE_LAYOUT, device=pc.device)
    w_tt, g_tt = row(lnw), row(p.gamma)

    def make():
        def bw(g):
            cfg = ag.precise_config()
            mean = lambda v: ag._row_mean(v, cfg, c)
            if g.dtype != ttnn.float32:
                g = ttnn.typecast(g, ttnn.float32)
            x = pc._x(const, bins)
            r1 = ttnn.rsqrt(ttnn.add(mean(ttnn.multiply(x, x)), e1))
            n1 = ttnn.multiply(x, r1)
            ttnn.deallocate(x)
            a = ttnn.multiply(n1, w_tt)
            r2 = ttnn.rsqrt(ttnn.add(mean(ttnn.multiply(a, a)), e2))
            bb = ttnn.multiply(a, r2)
            ttnn.deallocate(a)
            Wl, Ll, Gl, Bl = leaves
            if Bl.requires_grad:
                Bl.add_grad(ag._sum_leading(g, Bl.value.shape))
            if Gl.requires_grad:
                Gl.add_grad(ag._sum_leading(ttnn.multiply(g, bb), Gl.value.shape))
            db = ttnn.multiply(g, g_tt)
            da = ttnn.multiply(ttnn.subtract(db, ttnn.multiply(bb, mean(ttnn.multiply(db, bb)))), r2)
            for t in (db, bb, r2):
                ttnn.deallocate(t)
            if Ll.requires_grad:
                Ll.add_grad(ag._sum_leading(ttnn.multiply(da, n1), Ll.value.shape))
            if Wl.requires_grad:
                dn1 = ttnn.multiply(da, w_tt)
                dx = ttnn.multiply(ttnn.subtract(dn1, ttnn.multiply(n1, mean(ttnn.multiply(dn1, n1)))), r1)
                dW = ttnn.matmul(ttnn.reshape(dx, [n * n, c]), F, transpose_a=True, dtype=ttnn.float32,
                                 compute_kernel_config=cfg)
                Wl.add_grad(ttnn.slice(dW, [0, 0], [c, k]) if kp != k else dW)
                for t in (dn1, dx):
                    ttnn.deallocate(t)
            for t in (da, n1, r1, F, w_tt, g_tt):
                ttnn.deallocate(t)
        return bw

    return ag._tape(z, leaves, make, reads=())


@dataclass
class EncodedPair:
    """Compact batch-only integer indices for on-card pair construction (zero [N,N,C] floats)."""

    k: int
    n: int
    bins_step: torch.Tensor        # [k, n*n] int32 (0..step_dim)
    idx_onehot: list               # list[(name, [b_c, n*n] int32)]
    idx_scalar: torch.Tensor       # [b_c, n*n] int32 (packed binary/ternary)
    dedup: bool
    gamma: torch.Tensor            # [k, c] fp32
    beta: torch.Tensor             # [k, c] fp32
    fallback_const: torch.Tensor | None = None  # optional [b_c, n*n, const_w] bf16 if non-compact
    packed_u32: torch.Tensor | None = None      # optional [k*n*n//32, 32*w_u32] int32 for 1-op pair_embed_pack


class _PairStepCache:
    """Device-resident pair tensors shared between the candidate pass and winner taped pass."""

    __slots__ = ("k", "n", "dedup", "C", "F_const", "F_step_k", "ws_parts", "owns_ws")

    def __init__(self, k: int, n: int, dedup: bool, C, F_const, F_step_k, ws_parts, *, owns_ws: bool = True):
        self.k = k
        self.n = n
        self.dedup = dedup
        self.C = C
        self.F_const = F_const
        self.F_step_k = F_step_k
        self.ws_parts = ws_parts
        self.owns_ws = owns_ws

    def release(self) -> None:
        for attr in ("C", "F_const", "F_step_k"):
            t = getattr(self, attr, None)
            if t is not None and t.is_allocated():
                ttnn.deallocate(t)
            setattr(self, attr, None)
        if self.ws_parts is not None:
            if self.owns_ws:
                for t in self.ws_parts:
                    if t is not None and t.is_allocated():
                        ttnn.deallocate(t)
            self.ws_parts = None


def _permute_exact_f32(t, dims: tuple[int, ...]):
    """Bit-exact ``permute`` of a float32 TILE tensor via 3-part bf16 decomposition.

    Direct ``ttnn.permute`` on float32 (and ``uint32`` bitcast round-trip on ttnn 0.68.0)
    truncates mantissa bits (~5.9e-4 rel_l2). Splitting an IEEE float32 (24 significand bits)
    into three 8-bit bf16 slices ``hi + mid + lo``, permuting each losslessly in bf16 TILE
    layout, and summing back in float32 preserves all 24 bits bit-exactly (0.0 error).
    """
    bf16, f32 = ttnn.bfloat16, ttnn.float32
    hi = ttnn.typecast(t, bf16)
    hi_f = ttnn.typecast(hi, f32)
    r1 = ttnn.subtract(t, hi_f)
    ttnn.deallocate(hi_f)
    mid = ttnn.typecast(r1, bf16)
    mid_f = ttnn.typecast(mid, f32)
    r2 = ttnn.subtract(r1, mid_f)
    ttnn.deallocate(r1)
    ttnn.deallocate(mid_f)
    lo = ttnn.typecast(r2, bf16)
    ttnn.deallocate(r2)

    hp = ttnn.permute(hi, dims)
    ttnn.deallocate(hi)
    mp = ttnn.permute(mid, dims)
    ttnn.deallocate(mid)
    lp = ttnn.permute(lo, dims)
    ttnn.deallocate(lo)

    h32 = ttnn.typecast(hp, f32)
    ttnn.deallocate(hp)
    m32 = ttnn.typecast(mp, f32)
    ttnn.deallocate(mp)
    l32 = ttnn.typecast(lp, f32)
    ttnn.deallocate(lp)

    hm = ttnn.add(h32, m32)
    ttnn.deallocate(h32)
    ttnn.deallocate(m32)
    out = ttnn.add(hm, l32)
    ttnn.deallocate(hm)
    ttnn.deallocate(l32)
    return out


def _exact_fp32_row_mean(x, c: int, cfg=None):
    """Exact IEEE-754 fp32 mean along last dim of ``[b, n1, n2, c]`` (zero TF32 / FPU loss).

    ``ttnn.sum`` unpacks fp32 to TF32 (~2.7e-4 rel_l2) and even a 2-part bf16 matmul
    against a ones column loses ~1.4e-4 when channels span 400x dynamic range (post-``lnw``
    squares). This reduces ``c -> 32`` via tile-aligned SFPU fp32 adds, bit-exact permutes
    the single remaining tile to ``[b, 32, n1, n2]``, reduces ``32 -> 1`` via 5 pure SFPU
    fp32 adds, and bit-exact permutes back to ``[b, n1, n2, 1]`` (~2.7e-8 rel_l2, 3.5 ms at
    B=1, pure TILE_LAYOUT, 0 PCIe bytes).
    """
    b, n1, n2, ch = (int(d) for d in x.shape)
    if ch != c or ch % 32 != 0:
        raise ValueError(f"_exact_fp32_row_mean expects last dim == {c} (multiple of 32), got {x.shape}")

    cur = x
    owned = False
    while ch > 32:
        n_tiles = ch // 32
        if n_tiles == 3:
            a = ttnn.slice(cur, [0, 0, 0, 0], [b, n1, n2, 32])
            b_part = ttnn.slice(cur, [0, 0, 0, 32], [b, n1, n2, 64])
            c_part = ttnn.slice(cur, [0, 0, 0, 64], [b, n1, n2, 96])
            ab = ttnn.add(a, b_part)
            ttnn.deallocate(a)
            ttnn.deallocate(b_part)
            nxt = ttnn.add(ab, c_part)
            ttnn.deallocate(ab)
            ttnn.deallocate(c_part)
        else:
            half = (n_tiles // 2) * 32
            a = ttnn.slice(cur, [0, 0, 0, 0], [b, n1, n2, half])
            b_part = ttnn.slice(cur, [0, 0, 0, half], [b, n1, n2, 2 * half])
            s = ttnn.add(a, b_part)
            ttnn.deallocate(a)
            ttnn.deallocate(b_part)
            if 2 * half < ch:
                rem = ttnn.slice(cur, [0, 0, 0, 2 * half], [b, n1, n2, ch])
                nxt = ttnn.concat([s, rem], dim=-1)
                ttnn.deallocate(s)
                ttnn.deallocate(rem)
            else:
                nxt = s
        if owned:
            ttnn.deallocate(cur)
        cur, owned = nxt, True
        ch = int(cur.shape[-1])

    p = _permute_exact_f32(cur, (0, 3, 1, 2))
    if owned:
        ttnn.deallocate(cur)
    cur = p
    k = 32
    while k > 1:
        half = k // 2
        a = ttnn.slice(cur, [0, 0, 0, 0], [b, half, n1, n2])
        b_part = ttnn.slice(cur, [0, half, 0, 0], [b, k, n1, n2])
        nxt = ttnn.add(a, b_part)
        ttnn.deallocate(a)
        ttnn.deallocate(b_part)
        ttnn.deallocate(cur)
        cur = nxt
        k = half
    s_col = _permute_exact_f32(cur, (0, 2, 3, 1))
    ttnn.deallocate(cur)
    out = ttnn.multiply(s_col, 1.0 / float(c))
    ttnn.deallocate(s_col)
    return out


def _rsqrt_exact_f32(s):
    """Exact IEEE-754 fp32 rsqrt via accurate SFPU seed + 1 Newton-Raphson step."""
    y = ttnn.rsqrt(s, fast_and_approximate_mode=False)
    yy = ttnn.multiply(y, y)
    syy = ttnn.multiply(s, yy)
    ttnn.deallocate(yy)
    nh = ttnn.multiply(syy, -0.5)
    ttnn.deallocate(syy)
    fac = ttnn.add(nh, 1.5)
    ttnn.deallocate(nh)
    out = ttnn.multiply(y, fac)
    ttnn.deallocate(y)
    ttnn.deallocate(fac)
    return out


def _norm_adaln_on_card(x, lnw_tt, gamma_tt, beta_tt, e1: float, e2: float, c: int, cfg, cg=None,
                        *, return_saved: bool = False):
    """Run PairReprBuilder's RMSNorm -> ln_out -> AdaLN RMSNorm -> gamma/beta strictly on card."""
    x2 = ttnn.multiply(x, x)
    mx2 = ag._row_mean(x2, cfg, c)
    ttnn.deallocate(x2)
    s1 = ttnn.add(mx2, e1)
    ttnn.deallocate(mx2)
    r1 = ttnn.rsqrt(s1, fast_and_approximate_mode=False)
    ttnn.deallocate(s1)
    n1 = ttnn.multiply(x, r1)
    if not return_saved:
        ttnn.deallocate(r1)
    a = ttnn.multiply(n1, lnw_tt)
    if not return_saved:
        ttnn.deallocate(n1)
    a2 = ttnn.multiply(a, a)
    ma2 = ag._row_mean(a2, cfg, c)
    ttnn.deallocate(a2)
    s2 = ttnn.add(ma2, e2)
    ttnn.deallocate(ma2)
    r2 = ttnn.rsqrt(s2, fast_and_approximate_mode=False)
    ttnn.deallocate(s2)
    bb = ttnn.multiply(a, r2)
    ttnn.deallocate(a)
    if not return_saved:
        ttnn.deallocate(r2)
    z1 = ttnn.multiply(bb, gamma_tt)
    if not return_saved:
        ttnn.deallocate(bb)
    z = ttnn.add(z1, beta_tt)
    ttnn.deallocate(z1)
    if return_saved:
        return z, n1, r1, bb, r2
    return z


class ResidentPairBuilder:
    """Device-resident RFD4 pair builder (fwd + taped bwd) with zero pair-sized PCIe transfers.

    Replaces the 100.66 MB ``PairOnCard._constant`` upload, the 33.55 MB ``pair_taped`` ``F``
    upload, the per-step host ``PairSplit``/``PairOnCard`` rebuild, and CPU ``constant``/``scales``
    compute with ~1.83 MB of integer feature indices per step (batch input only):
      - ``bins_step`` ([K, N, N] uint32, 1.05 MB for K=4)
      - one-hot const indices (e.g. TokenBondPathLength 0..64, BondOrder 0..5: 0.26 MB each)
      - bit-packed scalar const index (7 binary + 1 ternary feature: 0.26 MB)

    Reconstructs exact ``{-1, 0, 1}`` features in bf16 TILE layout via ``ttnn.embedding``,
    computes ``C = F_const @ W_const^T`` and ``rows = F_step @ W_step^T`` on card in split-bf16
    -> fp32, runs both RMSNorms + AdaLN on card, and reuses the resident ``F_const`` + ``F_step``
    for the winner's taped backward ``dW = dx^T @ F`` (0 extra PCIe bytes).
    """

    def __init__(self, builder, device):
        fac = builder.init_repr_factory
        if builder.cond_factory is None or fac.ret_zero:
            raise ValueError("ResidentPairBuilder requires AdaLN and active pair features")
        self.builder = builder
        self.device = device
        self.c = int(fac.linear_out.weight.shape[0])
        self.k_orig = int(fac.linear_out.weight.shape[1])
        self.e1 = float(fac.ln_out.eps)
        self.e2 = float(builder.adaln.norm.eps)

        # Classify upstream feature creators without hardcoding column offsets.
        self.step_creator = None
        self.step_orig_cols: list[int] = []
        self.onehot_creators: list[tuple[object, list[int]]] = []
        self.scalar_creators: list[tuple[object, list[int], bool]] = []
        off = 0
        for fc in fac.feat_creators:
            d = int(fc.get_dim())
            cols = list(range(off, off + d))
            name = type(fc).__name__
            if name == STEP_FEATURE:
                self.step_creator = fc
                self.step_orig_cols = cols
            elif d >= 4:
                self.onehot_creators.append((fc, cols))
            else:
                is_ternary = ("CanonicalPolymerOrdering" in name)
                self.scalar_creators.append((fc, cols, is_ternary))
            off += d
        if self.step_creator is None or off != self.k_orig:
            raise ValueError(f"Unexpected pair feature layout: step={self.step_creator}, off={off}, k={self.k_orig}")

        # Pack columns into 32-aligned blocks:
        #   [0 : step_w]             step one-hot (dim 30 -> 32)
        #   [step_w : step_w+cw]     const blocks: large 1-hot (>=32) get own 32-aligned block;
        #                            small 1-hot (<32) + scalars share one 32-aligned misc block.
        self.step_dim = len(self.step_orig_cols)
        self.step_w = -(-self.step_dim // 32) * 32

        self.large_oh: list[tuple[object, list[int], int, int]] = []   # (fc, orig_cols, blk_off, blk_w)
        self.small_oh: list[tuple[object, list[int], int]] = []        # (fc, orig_cols, misc_col_off)
        self.scalar_meta: list[tuple[object, list[int], bool, int]] = []  # (fc, orig_cols, is_tern, misc_col_off)

        pack_to_orig: dict[int, int] = {}
        for i, oc in enumerate(self.step_orig_cols):
            pack_to_orig[i] = oc

        cur_const = 0
        for fc, cols in self.onehot_creators:
            d = len(cols)
            if d >= 32:
                bw = -(-d // 32) * 32
                for i, oc in enumerate(cols):
                    pack_to_orig[self.step_w + cur_const + i] = oc
                self.large_oh.append((fc, cols, cur_const, bw))
                cur_const += bw

        misc_off = cur_const
        misc_cursor = 0
        for fc, cols in self.onehot_creators:
            d = len(cols)
            if d < 32:
                for i, oc in enumerate(cols):
                    pack_to_orig[self.step_w + misc_off + misc_cursor + i] = oc
                self.small_oh.append((fc, cols, misc_cursor))
                misc_cursor += d

        self._scalar_bin_slots: list[int] = []
        self._scalar_tern_slot: int | None = None
        for fc, cols, is_tern in self.scalar_creators:
            for j, oc in enumerate(cols):
                slot = misc_cursor + j
                pack_to_orig[self.step_w + misc_off + slot] = oc
                if is_tern and self._scalar_tern_slot is None:
                    self._scalar_tern_slot = slot
                else:
                    self._scalar_bin_slots.append(slot)
            self.scalar_meta.append((fc, cols, is_tern, misc_cursor))
            misc_cursor += len(cols)

        self.misc_w = -(-misc_cursor // 32) * 32 if misc_cursor > 0 else 0
        self.const_w = cur_const + self.misc_w
        self.k_pack = self.step_w + self.const_w
        assert self.k_pack % 32 == 0 and self.const_w % 32 == 0 and self.step_w % 32 == 0

        # Host permutation indices (pack_col -> orig_col) and device inverse permutation [k_pack, k_orig_pad]
        self._pack_cols = sorted(pack_to_orig.keys())
        self._orig_cols = [pack_to_orig[p] for p in self._pack_cols]

        k_orig_pad = -(-self.k_orig // 32) * 32
        self._k_orig_pad = k_orig_pad
        p_inv = torch.zeros(self.k_pack, k_orig_pad, dtype=torch.bfloat16)
        for pc, oc in pack_to_orig.items():
            p_inv[pc, oc] = 1.0
        self._P_pack_to_orig = ttnn.from_torch(
            p_inv, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device,
        )

        # Static ROW_MAJOR bf16 embedding tables for ttnn.embedding(..., layout=TILE_LAYOUT)
        def _up_tbl(t: torch.Tensor):
            return ttnn.from_torch(t.bfloat16().contiguous(), dtype=ttnn.bfloat16,
                                   layout=ttnn.ROW_MAJOR_LAYOUT, device=device)

        tbl_step = torch.zeros(self.step_dim + 1, self.step_w, dtype=torch.bfloat16)
        tbl_step[torch.arange(self.step_dim), torch.arange(self.step_dim)] = 1.0
        self._tbl_step = _up_tbl(tbl_step)

        self._tbl_large_oh = []
        for _fc, cols, _boff, bw in self.large_oh:
            d = len(cols)
            t = torch.zeros(d + 1, bw, dtype=torch.bfloat16)
            t[torch.arange(d), torch.arange(d)] = 1.0
            self._tbl_large_oh.append(_up_tbl(t))

        n_bin = len(self._scalar_bin_slots)
        n_tern = 3 if self._scalar_tern_slot is not None else 1
        n_states = (1 << n_bin) * n_tern
        assert n_states <= 4096, f"Too many packed scalar states: {n_states}"
        tbl_s_base = torch.zeros(n_states, self.misc_w, dtype=torch.bfloat16)
        tern_vals = (0.0, 1.0, -1.0)
        for st in range(n_states):
            bmask = st & ((1 << n_bin) - 1)
            for bi, slot in enumerate(self._scalar_bin_slots):
                if (bmask >> bi) & 1:
                    tbl_s_base[st, slot] = 1.0
            if self._scalar_tern_slot is not None:
                tv = st >> n_bin
                tbl_s_base[st, self._scalar_tern_slot] = tern_vals[tv]

        n_so_prod = 1
        for _fc, cols, _moff in self.small_oh:
            n_so_prod *= (len(cols) + 1)

        self._fuse_small_oh = bool(self.small_oh and n_states * n_so_prod <= 16384)
        self._n_scalar_states = n_states
        self._tbl_small_oh = []
        if self._fuse_small_oh:
            # Fuse small one-hot features (e.g. BondOrder, 6 states) with scalar states into
            # one combined lookup table to eliminate a full [world, N*N] uint32 PCIe upload,
            # one ttnn.embedding, and one ttnn.add per step.
            tbl_fused = tbl_s_base.repeat(n_so_prod, 1)
            stride = n_states
            for _fc, cols, moff in self.small_oh:
                d = len(cols)
                rad = d + 1
                rows = torch.arange(n_states * n_so_prod)
                so_val = (rows // stride) % rad
                valid = so_val < d
                tbl_fused[rows[valid], moff + so_val[valid]] = 1.0
                stride *= rad
            self._tbl_scalar = _up_tbl(tbl_fused)
        else:
            for _fc, cols, moff in self.small_oh:
                d = len(cols)
                t = torch.zeros(d + 1, self.misc_w, dtype=torch.bfloat16)
                t[torch.arange(d), moff + torch.arange(d)] = 1.0
                self._tbl_small_oh.append(_up_tbl(t))
            self._tbl_scalar = _up_tbl(tbl_s_base)
        self._n_bin = n_bin
        self.misc_off = self.step_w + misc_off
        self._embed_oh_specs: list[tuple[int, int]] = (
            [(0, self.step_dim)]
            + [(self.step_w + boff, len(cols)) for _fc, cols, boff, _bw in self.large_oh]
            + [(self.misc_off + moff, len(cols)) for _fc, cols, moff in self.small_oh]
        )
        self._embed_has_scalar = bool(self.scalar_meta)
        self._embed_n_u16 = len(self._embed_oh_specs) + int(self._embed_has_scalar)
        # Packing modes for pair_embed_pack:
        #   1 = 4x uint8 per uint32 (when every index <=254 and scalar_states <=255)
        #   3 = 1-word bitfield [oh0:8][oh1:8][oh2:4][scalar:12] (RFD4 default: 1 uint32/elem!)
        #   2 = 2x uint16 per uint32 (general fallback)
        max_oh_dim = max((d for _o, d in self._embed_oh_specs), default=0)
        if max_oh_dim <= 254 and self._n_scalar_states <= 255:
            self._embed_pack_bytes = 1
            self._embed_w_u32 = (self._embed_n_u16 + 3) // 4
        elif (
            len(self._embed_oh_specs) == 3
            and self._embed_has_scalar
            and self._embed_oh_specs[0][1] <= 254
            and self._embed_oh_specs[1][1] <= 254
            and self._embed_oh_specs[2][1] <= 14
            and self._n_scalar_states <= 2048
        ):
            self._embed_pack_bytes = 3
            self._embed_w_u32 = 1
        else:
            self._embed_pack_bytes = 2
            self._embed_w_u32 = (self._embed_n_u16 + 1) // 2
        self._can_pair_embed = bool(
            len(self._embed_oh_specs) <= 8
            and len(self._scalar_bin_slots) <= 16
            and self._n_scalar_states < 32768
            and self.k_pack % 32 == 0
        )
        self._w_cache_key: tuple | None = None
        self._w_cache_parts: tuple | None = None
        self._w_cat_t_cache: dict[tuple[int, int], object] = {}
        self._lnw_cache_key: tuple | None = None
        self._lnw_cache_tt = None
        self._bins_grid = torch.linspace(
            self.step_creator.min_dist, self.step_creator.max_dist, self.step_dim - 1
        )
        self._k1_traces: dict[tuple, dict] = {}

    def modulation(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-design AdaLN `(gamma, beta)` [b, c] fp32 (with autograd when enabled)."""
        ada = self.builder.adaln
        nc = ada.norm_cond(self.builder.cond_factory(batch))
        return ada.to_gamma(nc).float(), ada.to_beta(nc).float()

    def extract_pair_cond_feats(self, batch: dict) -> torch.Tensor | None:
        """Extract weight-free static features for ``builder.cond_factory`` (returns None if non-static)."""
        cf = self.builder.cond_factory
        if cf is None or getattr(cf, "ret_zero", False):
            return None
        if any(any(True for _ in fc.parameters()) for fc in cf.feat_creators):
            return None
        with torch.no_grad():
            parts = [fc(batch) for fc in cf.feat_creators]
            if not (getattr(cf, "compact", False) and all(p.ndim == 2 for p in parts)):
                return None
            feats = torch.cat(parts, dim=-1)
            return cf.apply_padding_mask(feats, batch["padding_mask"])

    def modulation_from_cond_feats(
        self,
        cond_feats: torch.Tensor,
        padding_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute AdaLN `(gamma, beta)` [B, c] from pre-extracted static ``cond_feats`` [B, 512]."""
        cf = self.builder.cond_factory
        ada = self.builder.adaln
        projected = cf.linear_out(cond_feats)
        features_proc = cf.ln_out(projected).to(projected.dtype)
        c_cond = cf.apply_padding_mask(features_proc, padding_mask)
        nc = ada.norm_cond(c_cond)
        return ada.to_gamma(nc).float(), ada.to_beta(nc).float()

    def _bins_step(self, batch: dict) -> torch.Tensor:
        x = batch["x_t"]["bb_ca"].float()
        d = torch.cdist(x, x, p=2.0, compute_mode="donot_use_mm_for_euclid_dist")
        grid = self._bins_grid.to(device=x.device, dtype=d.dtype)
        return torch.bucketize(d, grid).to(torch.int32)

    @staticmethod
    def _slice_b1(batch: dict) -> dict:
        out = {}
        for k, v in batch.items():
            if torch.is_tensor(v):
                out[k] = v[:1]
            elif isinstance(v, dict):
                out[k] = {sk: (sv[:1] if torch.is_tensor(sv) else sv) for sk, sv in v.items()}
            else:
                out[k] = v
        return out

    @staticmethod
    def _is_const_dedup(batch: dict, k: int) -> bool:
        if k <= 1:
            return True
        for key in ("padding_mask", "bond_mask", "token_bond_path_length", "canonical_polymer_ordering"):
            v = batch.get(key)
            if torch.is_tensor(v) and v.shape[0] == k and not torch.equal(v, v[:1].expand_as(v)):
                return False
        return True

    @staticmethod
    def _direct_scalar_acc(
        fc,
        cols,
        is_tern: bool,
        cb: dict,
        b_c: int,
        n: int,
        idx_s: torch.Tensor,
        bit_i: int,
        n_bin: int,
    ) -> tuple[int, bool, bool]:
        """Direct zero-float32-allocation scalar accumulator for standard RFD4 pair creators.

        Returns ``(new_bit_i, handled, compact_ok)``. When ``handled`` is False, the caller falls
        back to evaluating ``fc(cb)``.
        """
        nm = type(fc).__name__
        n_cols = len(cols)
        if not is_tern and n_cols == 1:
            if nm == "BondMaskPairFeat":
                if "bond_mask" not in cb:
                    return bit_i + 1, True, True
                bm = cb["bond_mask"]
                if bm.shape == (b_c, n, n):
                    if bm.dtype == torch.bool:
                        idx_s.add_(bm, alpha=(1 << bit_i))
                        return bit_i + 1, True, True
                    if bm.dtype in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
                        if bool(((bm == 0) | (bm == 1)).all()):
                            idx_s.add_(bm != 0, alpha=(1 << bit_i))
                            return bit_i + 1, True, True
                        return bit_i + 1, True, False
            elif nm == "IsAromaticPairFeat":
                if "is_aromatic" not in cb:
                    return bit_i + 1, True, True
                ia = cb["is_aromatic"]
                if ia.shape == (b_c, n, n):
                    if ia.dtype == torch.bool:
                        idx_s.add_(ia, alpha=(1 << bit_i))
                        return bit_i + 1, True, True
                    if ia.dtype in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
                        if bool(((ia == 0) | (ia == 1)).all()):
                            idx_s.add_(ia != 0, alpha=(1 << bit_i))
                            return bit_i + 1, True, True
                        return bit_i + 1, True, False
            elif nm == "IndexGroupPairFeat":
                ig = cb.get("condition_index-group_1_token")
                if ig is not None and ig.shape == (b_c, n):
                    igl = ig if ig.dtype == torch.int64 else ig.long()
                    idx_s.add_(igl[:, :, None] == igl[:, None, :], alpha=(1 << bit_i))
                    return bit_i + 1, True, True
            elif nm == "MoleculeIdxPairFeat":
                mi = cb.get("molecule_iid")
                if mi is not None and mi.shape == (b_c, n):
                    mil = mi if mi.dtype == torch.int64 else mi.long()
                    idx_s.add_(mil[:, :, None] == mil[:, None, :], alpha=(1 << bit_i))
                    return bit_i + 1, True, True
            elif nm == "MoleculeEntityPairFeat":
                me = cb.get("molecule_entity_id")
                if me is not None and me.shape == (b_c, n):
                    mel = me if me.dtype == torch.int64 else me.long()
                    idx_s.add_(mel[:, :, None] == mel[:, None, :], alpha=(1 << bit_i))
                    return bit_i + 1, True, True
        elif not is_tern and nm == "NucleicSecondaryStructurePairFeat" and n_cols == 2:
            if "na_ss_pair" not in cb or "na_ss_pair_mask" not in cb:
                return bit_i + 2, True, True
        elif is_tern and nm == "CanonicalPolymerOrderingPairFeat" and n_cols == 1:
            if "canonical_polymer_ordering" not in cb:
                return bit_i, True, True
            cpo = cb["canonical_polymer_ordering"]
            if cpo.shape == (b_c, n, n):
                if cpo.dtype == torch.bool:
                    idx_s.add_(cpo, alpha=(1 << n_bin))
                    return bit_i, True, True
                if cpo.dtype in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
                    if bool(((cpo >= -1) & (cpo <= 1)).all()):
                        idx_s.add_(cpo > 0, alpha=(1 << n_bin))
                        idx_s.add_(cpo < 0, alpha=(2 << n_bin))
                        return bit_i, True, True
                    return bit_i, True, False
        return bit_i, False, True

    def encode_static(self, batch: dict) -> EncodedPair:
        """Encode weight-independent pair indices (safe to run ahead-of-time in a background prefetcher)."""
        n = int(batch["padding_mask"].shape[-1])
        k = int(batch["padding_mask"].shape[0])
        with torch.no_grad():
            bins_step = self._bins_step(batch).reshape(k, n * n).contiguous()

            dedup = self._is_const_dedup(batch, k)
            cb = self._slice_b1(batch) if dedup else batch
            b_c = 1 if dedup else k

            def _eval_fc(fc):
                f = fc(cb)
                if f.ndim == 2:
                    f = f.reshape(f.shape[0], 1, 1, -1).expand(-1, n, n, -1)
                return f

            def _fast_onehot_idx(f: torch.Tensor, d: int):
                """Single-pass one-hot verification & index extraction (equivalent to exact {0,1} & sum<=1)."""
                if f.dtype == torch.bool:
                    mx, idx = f.max(-1)
                    if bool((f.sum(-1, dtype=torch.int32) <= 1).all()):
                        return torch.where(mx, idx, d).reshape(b_c, n * n).to(torch.int32).contiguous()
                    return None
                ff = f if f.dtype == torch.float32 else f.float()
                mx, idx = ff.max(-1)
                s = ff.sum(-1)
                if bool(((mx == 0) | (mx == 1)).all() and (s == mx).all() and (ff.min() >= 0)):
                    return torch.where(mx > 0.5, idx, d).reshape(b_c, n * n).to(torch.int32).contiguous()
                return None

            def _direct_onehot_idx(fc, d: int):
                """Direct integer-index fast path avoiding [b, n, n, d] one-hot materialization."""
                nm = type(fc).__name__
                if nm == "TokenBondPathLengthPairFeat" and "token_bond_path_length" in cb and int(getattr(fc, "dim", -1)) == d:
                    pl = cb["token_bond_path_length"]
                    if pl.shape == (b_c, n, n) and bool((pl >= 0).all()):
                        return pl.clamp(max=d - 1).to(torch.int32).reshape(b_c, n * n).contiguous()
                elif nm == "BondOrderPairFeat" and int(getattr(fc, "num_bond_orders", -1)) == d:
                    if "bond_order" not in cb:
                        return torch.full((b_c, n * n), d, dtype=torch.int32)
                    bo = cb["bond_order"]
                    if bo.shape == (b_c, n, n) and bool(((bo >= 0) & (bo < d)).all()):
                        return bo.to(torch.int32).reshape(b_c, n * n).contiguous()
                return None

            idx_oh = []
            compact_ok = True
            for fc, cols, _boff, _bw in self.large_oh:
                idx_t = _direct_onehot_idx(fc, len(cols))
                if idx_t is None:
                    f = _eval_fc(fc)
                    idx_t = _fast_onehot_idx(f, len(cols))
                if idx_t is not None:
                    idx_oh.append(("large", idx_t))
                else:
                    compact_ok = False

            small_oh_idxs = []
            for fc, cols, _moff in self.small_oh:
                idx_t = _direct_onehot_idx(fc, len(cols))
                if idx_t is None:
                    f = _eval_fc(fc)
                    idx_t = _fast_onehot_idx(f, len(cols))
                if idx_t is not None:
                    if self._fuse_small_oh:
                        small_oh_idxs.append((idx_t, len(cols) + 1))
                    else:
                        idx_oh.append(("small", idx_t))
                else:
                    compact_ok = False

            idx_s = torch.zeros(b_c, n, n, dtype=torch.int32)
            bit_i = 0
            for fc, cols, is_tern, _moff in self.scalar_meta:
                bit_i, handled, ok_sc = self._direct_scalar_acc(
                    fc, cols, is_tern, cb, b_c, n, idx_s, bit_i, self._n_bin,
                )
                if handled:
                    if not ok_sc:
                        compact_ok = False
                    continue
                f = _eval_fc(fc)
                is_bool = f.dtype == torch.bool
                ff = f if (is_bool or f.dtype == torch.float32) else f.float()
                for j in range(len(cols)):
                    ch = ff[..., j]
                    if is_tern:
                        if is_bool:
                            idx_s.add_(ch, alpha=(1 << self._n_bin))
                        elif not bool(((ch == 0) | (ch == 1) | (ch == -1)).all()):
                            compact_ok = False
                        else:
                            idx_s.add_(ch > 0.5, alpha=(1 << self._n_bin))
                            idx_s.add_(ch < -0.5, alpha=(2 << self._n_bin))
                    else:
                        if is_bool:
                            idx_s.add_(ch, alpha=(1 << bit_i))
                        elif not bool(((ch == 0) | (ch == 1)).all()):
                            compact_ok = False
                        else:
                            idx_s.add_(ch > 0.5, alpha=(1 << bit_i))
                        bit_i += 1
            packed_u32 = None
            nn2 = n * n
            total_elems = k * nn2
            if compact_ok and self._can_pair_embed and (total_elems % 32 == 0):
                const_fields: list[torch.Tensor] = [t for kind, t in idx_oh if kind == "large"]
                if self._fuse_small_oh:
                    const_fields.extend(t for t, _rad in small_oh_idxs)
                else:
                    const_fields.extend(t for kind, t in idx_oh if kind != "large")
                if self._embed_has_scalar:
                    const_fields.append(idx_s.reshape(b_c, nn2))
                if self._embed_pack_bytes == 3 and len(const_fields) == 3:
                    c_acc = (
                        const_fields[0].bitwise_left_shift(8)
                        .bitwise_or(const_fields[1].bitwise_left_shift(16))
                        .bitwise_or(const_fields[2].bitwise_left_shift(20))
                    )
                    packed_u32 = bins_step.bitwise_or(c_acc).reshape(total_elems // 32, 32).contiguous()
                elif self._embed_pack_bytes == 1 and self._embed_w_u32 == 1 and len(const_fields) <= 3:
                    if not const_fields:
                        packed_u32 = bins_step.reshape(total_elems // 32, 32).contiguous()
                    else:
                        c_acc = const_fields[0].bitwise_left_shift(8)
                        if len(const_fields) >= 2:
                            c_acc = c_acc.bitwise_or(const_fields[1].bitwise_left_shift(16))
                        if len(const_fields) >= 3:
                            c_acc = c_acc.bitwise_or(const_fields[2].bitwise_left_shift(24))
                        packed_u32 = bins_step.bitwise_or(c_acc).reshape(total_elems // 32, 32).contiguous()
                else:
                    u16_fields = [bins_step.reshape(1, total_elems)]
                    for cf in const_fields:
                        if cf.shape[0] == 1 and k > 1:
                            cf = cf.expand(k, nn2)
                        u16_fields.append(cf.reshape(1, total_elems))
                    packed_u32 = self._pack_u32_fields(u16_fields, 1, total_elems)[0]

            if self._fuse_small_oh and compact_ok:
                stride = self._n_scalar_states
                for idx_t, rad in small_oh_idxs:
                    idx_s.add_(idx_t.reshape(b_c, n, n), alpha=stride)
                    stride *= rad

            fallback_const = None
            if not compact_ok:
                fb = torch.zeros(b_c, n, n, self.const_w, dtype=torch.float32)
                off_c = 0
                for fc, _cols, _boff, bw in self.large_oh:
                    f = _eval_fc(fc).float()
                    fb[..., off_c:off_c + f.shape[-1]] = f
                    off_c += bw
                for fc, _cols, moff in self.small_oh:
                    f = _eval_fc(fc).float()
                    fb[..., off_c + moff:off_c + moff + f.shape[-1]] = f
                for fc, _cols, _is_tern, moff in self.scalar_meta:
                    f = _eval_fc(fc).float()
                    fb[..., off_c + moff:off_c + moff + f.shape[-1]] = f
                fallback_const = fb.reshape(b_c, n * n, self.const_w).bfloat16().contiguous()

            return EncodedPair(
                k=k, n=n, bins_step=bins_step, idx_onehot=idx_oh,
                idx_scalar=idx_s.reshape(b_c, n * n).contiguous(),
                dedup=dedup, gamma=None, beta=None, fallback_const=fallback_const,
                packed_u32=packed_u32,
            )

    def _pack_u32_fields(self, u16_fields: list[torch.Tensor], world: int, total_elems: int) -> torch.Tensor:
        """Pack list of ``[world, total_elems]`` int32 fields into ``[world, total_elems//32, 32*w_u32]`` int32.

        Uses 4x uint8 per uint32 (``pack_bytes==1``), 1-word bitfield ``[f0:8][f1:8][f2:4][f3:12]``
        (``pack_bytes==3``, RFD4 default -> w_u32=1), or 2x uint16 per uint32 (``pack_bytes==2``).
        """
        w_u32 = self._embed_w_u32
        pb = self._embed_pack_bytes
        n_f = len(u16_fields)
        total_trs = total_elems // 32
        if pb == 3:
            w = (
                u16_fields[0]
                .bitwise_or(u16_fields[1].bitwise_left_shift(8))
                .bitwise_or(u16_fields[2].bitwise_left_shift(16))
                .bitwise_or(u16_fields[3].bitwise_left_shift(20))
            )
            return w.reshape(world, total_trs, 32).contiguous()
        words = []
        if pb == 1:
            for wi in range(w_u32):
                b0 = 4 * wi
                w = u16_fields[b0]
                if b0 + 1 < n_f:
                    w = w.bitwise_or(u16_fields[b0 + 1].bitwise_left_shift(8))
                if b0 + 2 < n_f:
                    w = w.bitwise_or(u16_fields[b0 + 2].bitwise_left_shift(16))
                if b0 + 3 < n_f:
                    w = w.bitwise_or(u16_fields[b0 + 3].bitwise_left_shift(24))
                words.append(w)
        else:
            for wi in range(w_u32):
                lo = u16_fields[2 * wi]
                if 2 * wi + 1 < n_f:
                    hi = u16_fields[2 * wi + 1]
                    w = lo.bitwise_or(hi.bitwise_left_shift(16))
                else:
                    w = lo
                words.append(w)
        if w_u32 == 1:
            return words[0].reshape(world, total_trs, 32).contiguous()
        return torch.stack(words, dim=-1).reshape(world, total_trs, 32 * w_u32).contiguous()

    def _pack_u32_from_pair_stacked(self, pair_stacked: dict, encs: list[EncodedPair]) -> torch.Tensor:
        """Fast packer directly from pre-stacked ``pair_stacked`` (skips 32-rank ``torch.cat``)."""
        world = len(encs)
        k, n = encs[0].k, encs[0].n
        nn2 = n * n
        total_elems = k * nn2
        dedup_all = bool(pair_stacked.get("dedup_all", False))
        bins_full = pair_stacked["bins"].reshape(world, k, nn2)

        large_list: list[torch.Tensor] = []
        small_list: list[torch.Tensor] = []
        for kind, t in pair_stacked["onehot"]:
            t_shp = t.reshape(world, 1 if (dedup_all and k > 1) else k, nn2)
            if kind == "large":
                large_list.append(t_shp)
            else:
                small_list.append(t_shp)

        raw_sc = None
        if self.misc_w > 0 and pair_stacked.get("scalar") is not None:
            sc_t = pair_stacked["scalar"].reshape(world, 1 if (dedup_all and k > 1) else k, nn2)
            if self._fuse_small_oh:
                stride = self._n_scalar_states
                raw_sc = torch.remainder(sc_t, stride)
                for _fc, cols, _moff in self.small_oh:
                    rad = len(cols) + 1
                    small_list.append(torch.remainder(torch.div(sc_t, stride, rounding_mode="floor"), rad))
                    stride *= rad
            else:
                raw_sc = sc_t

        const_fields = [*large_list, *small_list]
        if self._embed_has_scalar and raw_sc is not None:
            const_fields.append(raw_sc)

        # Fast path: single uint32 word (pack_bytes=3 RFD4 bitfield or pack_bytes=1 <=3 const fields).
        # Compute constant bitfield on [world, 1, nn2] when dedup_all=True (4x fewer ops!),
        # then broadcast-OR with bins_full [world, k, nn2] in a single allocation.
        if self._embed_pack_bytes == 3 and len(const_fields) == 3:
            c_acc = (
                const_fields[0].bitwise_left_shift(8)
                .bitwise_or(const_fields[1].bitwise_left_shift(16))
                .bitwise_or(const_fields[2].bitwise_left_shift(20))
            )
            return bins_full.bitwise_or(c_acc).reshape(world, total_elems // 32, 32).contiguous()
        if self._embed_pack_bytes == 1 and self._embed_w_u32 == 1 and len(const_fields) <= 3:
            if not const_fields:
                return bins_full.reshape(world, total_elems // 32, 32).contiguous()
            c_acc = const_fields[0].bitwise_left_shift(8)
            if len(const_fields) >= 2:
                c_acc = c_acc.bitwise_or(const_fields[1].bitwise_left_shift(16))
            if len(const_fields) >= 3:
                c_acc = c_acc.bitwise_or(const_fields[2].bitwise_left_shift(24))
            return bins_full.bitwise_or(c_acc).reshape(world, total_elems // 32, 32).contiguous()

        u16_fields = [bins_full.reshape(world, total_elems)]
        for cf in const_fields:
            if cf.shape[1] == 1 and k > 1:
                cf = cf.expand(world, k, nn2)
            u16_fields.append(cf.reshape(world, total_elems))
        return self._pack_u32_fields(u16_fields, world, total_elems)

    def _pack_u32_from_encs(self, encs: list[EncodedPair]) -> torch.Tensor:
        """Build ``packed_u32_full`` from a list of per-rank ``EncodedPair`` objects."""
        if all(e.packed_u32 is not None for e in encs):
            if len(encs) == 1:
                return encs[0].packed_u32.unsqueeze(0)
            return torch.stack([e.packed_u32 for e in encs], dim=0).contiguous()

        world = len(encs)
        k, n = encs[0].k, encs[0].n
        nn2 = n * n
        total_elems = k * nn2

        def _exp_full(t: torch.Tensor, e_dedup: bool) -> torch.Tensor:
            if e_dedup and k > 1:
                return t.expand(k, nn2).reshape(1, total_elems)
            return t.reshape(1, total_elems)

        bins_full = torch.cat([e.bins_step.reshape(1, total_elems) for e in encs], dim=0)
        large_list = []
        small_list = []
        for idx_pos, (kind, _) in enumerate(encs[0].idx_onehot):
            t_full = torch.cat([_exp_full(e.idx_onehot[idx_pos][1], e.dedup) for e in encs], dim=0)
            if kind == "large":
                large_list.append(t_full)
            else:
                small_list.append(t_full)

        raw_sc = None
        if self.misc_w > 0:
            sc_full = torch.cat([_exp_full(e.idx_scalar, e.dedup) for e in encs], dim=0)
            if self._fuse_small_oh:
                stride = self._n_scalar_states
                raw_sc = torch.remainder(sc_full, stride)
                for _fc, cols, _moff in self.small_oh:
                    rad = len(cols) + 1
                    small_list.append(torch.remainder(torch.div(sc_full, stride, rounding_mode="floor"), rad))
                    stride *= rad
            else:
                raw_sc = sc_full

        u16_fields = [bins_full, *large_list, *small_list]
        if self._embed_has_scalar and raw_sc is not None:
            u16_fields.append(raw_sc)
        return self._pack_u32_fields(u16_fields, world, total_elems)

    def encode_static_batch(
        self,
        rank_bts: list[dict],
        *,
        stacked: Optional[dict] = None,
        force: bool = False,
    ):
        """Vectorized batched ``encode_static`` across ``world`` ranks for any ``k >= 1``.

        Replaces ``world`` separate Python loops (``cdist`` + ``bucketize`` + ``large_oh`` +
        ``small_oh`` + ``scalar_meta``) with one batched C++ PyTorch pass over ``[world*k, n, ...]``,
        returning ``(static_encs, pair_stacked)`` including pre-packed ``packed_u32_full`` for the
        1-op ``pair_embed_pack`` Blackhole kernel. Returns ``None`` if shapes mismatch or any creator
        declines compact encoding so callers fall back cleanly to per-rank encoding.

        Set ``TT_BIO_PAIR_ENC_BATCH=0`` to disable and fall back to per-rank ``encode_static``.
        """
        if not force and os.environ.get("TT_BIO_PAIR_ENC_BATCH", "1").lower() in ("0", "false", "no"):
            return None
        world = len(rank_bts)
        if world <= 1:
            return None
        k = int(rank_bts[0]["padding_mask"].shape[0])
        n = int(rank_bts[0]["padding_mask"].shape[-1])
        if k < 1:
            return None
        for b in rank_bts:
            if int(b["padding_mask"].shape[0]) != k or int(b["padding_mask"].shape[-1]) != n:
                return None

        nn2 = n * n
        b_tot = world * k
        total_elems = k * nn2
        with torch.no_grad():
            if stacked is None:
                from .mesh_dp import stack_batches
                cb = stack_batches(rank_bts)
            else:
                cb = stacked

            # Check per-rank constant-feature deduplication BEFORE cdist/creators so:
            #  - non-dedup multi-example batches (live mbs>1) return None in <0.3 ms and use
            #    SPMDPrefetcher's 4-thread per-rank encode_static (~2x faster on L3-sized chunks),
            #  - dedup batches (k==1 or repeated/K>1 candidates) evaluate creators 4x smaller (b_c=world).
            pre_dedup_all = (k == 1)
            if k > 1:
                pre_dedup_all = True
                for dkey in (
                    "padding_mask",
                    "bond_mask",
                    "bond_order",
                    "is_aromatic",
                    "token_bond_path_length",
                    "canonical_polymer_ordering",
                    "na_ss_pair",
                    "na_ss_pair_mask",
                    "molecule_iid",
                    "molecule_entity_id",
                    "condition_index-group_1_token",
                ):
                    v = cb.get(dkey)
                    if torch.is_tensor(v) and v.shape[0] == b_tot:
                        vr = v.reshape(world, k, *v.shape[1:])
                        if not torch.equal(vr, vr[:, :1].expand_as(vr)):
                            pre_dedup_all = False
                            break

            if (not pre_dedup_all) and k > 1 and (not force):
                return None

            x = cb["x_t"]["bb_ca"].float()
            d = torch.cdist(x, x, p=2.0, compute_mode="donot_use_mm_for_euclid_dist")
            grid = self._bins_grid.to(device=x.device, dtype=d.dtype)
            bins_stacked = torch.bucketize(d, grid).to(torch.int32).reshape(world, total_elems).contiguous()

            if pre_dedup_all and k > 1:
                cb_c = {}
                for ck, cv in cb.items():
                    if torch.is_tensor(cv) and cv.shape[0] == b_tot:
                        cb_c[ck] = cv[::k].contiguous()
                    elif isinstance(cv, dict):
                        cb_c[ck] = {
                            sk: (sv[::k].contiguous() if (torch.is_tensor(sv) and sv.shape[0] == b_tot) else sv)
                            for sk, sv in cv.items()
                        }
                    else:
                        cb_c[ck] = cv
                k_c = 1
            else:
                cb_c = cb
                k_c = k
            b_c_tot = world * k_c
            elems_c = k_c * nn2

            def _eval_fc(fc):
                f = fc(cb_c)
                if f.ndim == 2:
                    f = f.reshape(f.shape[0], 1, 1, -1).expand(-1, n, n, -1)
                return f

            def _fast_onehot_idx(f: torch.Tensor, d_dim: int):
                if f.dtype == torch.bool:
                    mx, idx = f.max(-1)
                    if bool((f.sum(-1, dtype=torch.int32) <= 1).all()):
                        return torch.where(mx, idx, d_dim).reshape(world, elems_c).to(torch.int32).contiguous()
                    return None
                ff = f if f.dtype == torch.float32 else f.float()
                mx, idx = ff.max(-1)
                s = ff.sum(-1)
                if bool(((mx == 0) | (mx == 1)).all() and (s == mx).all() and (ff.min() >= 0)):
                    return torch.where(mx > 0.5, idx, d_dim).reshape(world, elems_c).to(torch.int32).contiguous()
                return None

            def _direct_onehot_idx(fc, d_dim: int):
                nm = type(fc).__name__
                if nm == "TokenBondPathLengthPairFeat" and "token_bond_path_length" in cb_c and int(getattr(fc, "dim", -1)) == d_dim:
                    pl = cb_c["token_bond_path_length"]
                    if pl.shape == (b_c_tot, n, n) and bool((pl >= 0).all()):
                        return pl.clamp(max=d_dim - 1).to(torch.int32).reshape(world, elems_c).contiguous()
                elif nm == "BondOrderPairFeat" and int(getattr(fc, "num_bond_orders", -1)) == d_dim:
                    if "bond_order" not in cb_c:
                        return torch.full((world, elems_c), d_dim, dtype=torch.int32)
                    bo = cb_c["bond_order"]
                    if bo.shape == (b_c_tot, n, n) and bool(((bo >= 0) & (bo < d_dim)).all()):
                        return bo.to(torch.int32).reshape(world, elems_c).contiguous()
                return None

            large_oh_full: list[tuple[str, torch.Tensor]] = []
            for fc, cols, _boff, _bw in self.large_oh:
                idx_t = _direct_onehot_idx(fc, len(cols))
                if idx_t is None:
                    idx_t = _fast_onehot_idx(_eval_fc(fc), len(cols))
                if idx_t is None:
                    return None
                large_oh_full.append(("large", idx_t))

            small_oh_full: list[tuple[str, torch.Tensor, int]] = []
            for fc, cols, _moff in self.small_oh:
                idx_t = _direct_onehot_idx(fc, len(cols))
                if idx_t is None:
                    idx_t = _fast_onehot_idx(_eval_fc(fc), len(cols))
                if idx_t is None:
                    return None
                small_oh_full.append(("small", idx_t, len(cols) + 1))

            idx_s = torch.zeros(b_c_tot, n, n, dtype=torch.int32)
            bit_i = 0
            for fc, cols, is_tern, _moff in self.scalar_meta:
                bit_i, handled, ok_sc = self._direct_scalar_acc(
                    fc, cols, is_tern, cb_c, b_c_tot, n, idx_s, bit_i, self._n_bin,
                )
                if handled:
                    if not ok_sc:
                        return None
                    continue
                f = _eval_fc(fc)
                is_bool = f.dtype == torch.bool
                ff = f if (is_bool or f.dtype == torch.float32) else f.float()
                for j in range(len(cols)):
                    ch = ff[..., j]
                    if is_tern:
                        if is_bool:
                            idx_s.add_(ch, alpha=(1 << self._n_bin))
                        elif not bool(((ch == 0) | (ch == 1) | (ch == -1)).all()):
                            return None
                        else:
                            idx_s.add_(ch > 0.5, alpha=(1 << self._n_bin))
                            idx_s.add_(ch < -0.5, alpha=(2 << self._n_bin))
                    else:
                        if is_bool:
                            idx_s.add_(ch, alpha=(1 << bit_i))
                        elif not bool(((ch == 0) | (ch == 1)).all()):
                            return None
                        else:
                            idx_s.add_(ch > 0.5, alpha=(1 << bit_i))
                        bit_i += 1

            raw_sc_all = idx_s.reshape(world, elems_c).contiguous()

            # Build compact packed uint32 buffer for 1-op pair_embed_pack kernel.
            packed_u32_full = None
            if self._can_pair_embed and (total_elems % 32 == 0):
                const_fields = (
                    [t.reshape(world, k_c, nn2) for _, t in large_oh_full]
                    + [t.reshape(world, k_c, nn2) for _, t, _ in small_oh_full]
                )
                if self._embed_has_scalar:
                    const_fields.append(raw_sc_all.reshape(world, k_c, nn2))
                bins_3d = bins_stacked.reshape(world, k, nn2)
                if self._embed_pack_bytes == 3 and len(const_fields) == 3:
                    c_acc = (
                        const_fields[0].bitwise_left_shift(8)
                        .bitwise_or(const_fields[1].bitwise_left_shift(16))
                        .bitwise_or(const_fields[2].bitwise_left_shift(20))
                    )
                    packed_u32_full = bins_3d.bitwise_or(c_acc).reshape(world, total_elems // 32, 32).contiguous()
                elif self._embed_pack_bytes == 1 and self._embed_w_u32 == 1 and len(const_fields) <= 3:
                    if not const_fields:
                        packed_u32_full = bins_3d.reshape(world, total_elems // 32, 32).contiguous()
                    else:
                        c_acc = const_fields[0].bitwise_left_shift(8)
                        if len(const_fields) >= 2:
                            c_acc = c_acc.bitwise_or(const_fields[1].bitwise_left_shift(16))
                        if len(const_fields) >= 3:
                            c_acc = c_acc.bitwise_or(const_fields[2].bitwise_left_shift(24))
                        packed_u32_full = bins_3d.bitwise_or(c_acc).reshape(world, total_elems // 32, 32).contiguous()
                else:
                    u16_fields = [bins_stacked]
                    for cf in const_fields:
                        if cf.shape[1] == 1 and k > 1:
                            cf = cf.expand(world, k, nn2)
                        u16_fields.append(cf.reshape(world, total_elems))
                    packed_u32_full = self._pack_u32_fields(u16_fields, world, total_elems)

            # Match encode_static's _fuse_small_oh representation for fallback / EncodedPair fields.
            if self._fuse_small_oh:
                fused_sc_all = raw_sc_all.clone()
                stride = self._n_scalar_states
                for _, idx_t, rad in small_oh_full:
                    fused_sc_all.add_(idx_t, alpha=stride)
                    stride *= rad
                oh_full = large_oh_full
            else:
                fused_sc_all = raw_sc_all
                oh_full = large_oh_full + [(kind, t) for kind, t, _ in small_oh_full]

            if pre_dedup_all:
                dedup_all = True
                rank_dedup = [True] * world
            else:
                rank_dedup_mask = torch.ones(world, dtype=torch.bool)
                for _, t in oh_full:
                    v = t.reshape(world, k, nn2)
                    rank_dedup_mask &= (v == v[:, :1]).all(dim=(1, 2))
                if self.misc_w > 0:
                    v = fused_sc_all.reshape(world, k, nn2)
                    rank_dedup_mask &= (v == v[:, :1]).all(dim=(1, 2))
                dedup_all = bool(rank_dedup_mask.all().item())
                rank_dedup = [bool(x) for x in rank_dedup_mask.tolist()]

            if pre_dedup_all:
                oh_stacked = oh_full
                sc_stacked = fused_sc_all if self.misc_w > 0 else None
            elif dedup_all and k > 1:
                oh_stacked = [(kind, t.reshape(world, k, nn2)[:, 0].contiguous()) for kind, t in oh_full]
                sc_stacked = fused_sc_all.reshape(world, k, nn2)[:, 0].contiguous() if self.misc_w > 0 else None
            else:
                oh_stacked = oh_full
                sc_stacked = fused_sc_all if self.misc_w > 0 else None

            pair_stacked: dict = {
                "dedup_all": dedup_all,
                "onehot": oh_stacked,
                "scalar": sc_stacked,
                "bins": bins_stacked,
                "packed_u32_full": packed_u32_full,
            }
            if k == 1:
                idx_list = [t for _, t in oh_stacked]
                if sc_stacked is not None:
                    idx_list.append(sc_stacked)
                idx_list.append(bins_stacked)
                pair_stacked["idx_all"] = torch.stack(idx_list, dim=1).contiguous()

            static_encs = []
            for r in range(world):
                rd = rank_dedup[r]
                b_c_r = 1 if rd else k
                static_encs.append(
                    EncodedPair(
                        k=k,
                        n=n,
                        bins_step=bins_stacked[r].reshape(k, nn2),
                        idx_onehot=[
                            (kind, st[r].reshape(k_c, nn2)[:b_c_r])
                            for kind, st in oh_full
                        ],
                        idx_scalar=fused_sc_all[r].reshape(k_c, nn2)[:b_c_r],
                        dedup=rd,
                        gamma=None,
                        beta=None,
                        fallback_const=None,
                        packed_u32=None if packed_u32_full is None else packed_u32_full[r],
                    )
                )
            return static_encs, pair_stacked

    def encode_step(self, batch: dict) -> EncodedPair:
        """Encode one training step's batch into compact integer indices (no [N, N, C] floats)."""
        enc = self.encode_static(batch)
        with torch.no_grad():
            enc.gamma, enc.beta = self.modulation(batch)
        return enc

    def _pack_weights_on_card(self, *, split: bool = True, cached: bool = False):
        """Pack current ``linear_out.weight`` [c, k_orig] into 2-part bf16 weights on card (~15-bit mantissa)."""
        W = self.builder.init_repr_factory.linear_out.weight
        if cached:
            key = (int(W.data_ptr()), int(W._version), bool(split))
            if self._w_cache_key == key and self._w_cache_parts is not None:
                p0, p1 = self._w_cache_parts
                all_live = all(t.is_allocated() for t in p0) and (p1 is None or all(t.is_allocated() for t in p1))
                if all_live:
                    return p0, p1
            if self._w_cache_parts is not None:
                for grp in self._w_cache_parts:
                    if grp is not None:
                        for t in grp:
                            if t is not None and t.is_allocated():
                                ttnn.deallocate(t)
                self._w_cache_parts = None
                self._w_cache_key = None
            if self._w_cat_t_cache:
                for t in self._w_cat_t_cache.values():
                    if t is not None and t.is_allocated():
                        ttnn.deallocate(t)
                self._w_cat_t_cache.clear()

        w_host = W.detach().float()
        w_pack = torch.zeros(self.c, self.k_pack, dtype=torch.float32)
        w_pack[:, self._pack_cols] = w_host[:, self._orig_cols]

        multi = getattr(self.device, "get_num_devices", lambda: 1)() > 1

        def _up_bf16_rep(p: torch.Tensor):
            pc = p.contiguous()
            if multi and hasattr(ttnn, "to_layout") and pc.ndim >= 2 and int(pc.shape[-1]) % 32 == 0:
                rm = ttnn.from_torch(pc, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device)
                tl = ttnn.to_layout(rm, ttnn.TILE_LAYOUT)
                if tl is not rm:
                    ttnn.deallocate(rm)
                return tl
            return ttnn.from_torch(pc, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.device)

        def _split2(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            hi = w.to(torch.bfloat16)
            lo = (w - hi.float()).to(torch.bfloat16)
            return hi, lo

        if not split:
            hi_p, lo_p = _split2(w_pack.contiguous())
            p0 = (_up_bf16_rep(hi_p), _up_bf16_rep(lo_p))
            if cached and (self.k_pack % 32 == 0) and (self.c % 32 == 0):
                self._w_cat_t_cache[(id(p0[0]), id(p0[1]))] = _up_bf16_rep(
                    torch.cat([hi_p, lo_p], dim=1).T
                )
            res = (p0, None)
        else:
            ws_parts = tuple(_up_bf16_rep(p) for p in _split2(w_pack[:, :self.step_w].contiguous()))
            wc_parts = tuple(_up_bf16_rep(p) for p in _split2(w_pack[:, self.step_w:].contiguous()))
            res = (ws_parts, wc_parts)

        if cached:
            self._w_cache_key = (int(W.data_ptr()), int(W._version), bool(split))
            self._w_cache_parts = res
        return res

    def _get_lnw_tt(self, lnw: torch.Tensor):
        """Return cached replicated ``[1, 1, 1, c]`` fp32 TILE ``ln_out.weight`` on card."""
        key = (int(lnw.data_ptr()), int(lnw._version))
        if (
            self._lnw_cache_key == key
            and self._lnw_cache_tt is not None
            and self._lnw_cache_tt.is_allocated()
        ):
            return self._lnw_cache_tt
        if self._lnw_cache_tt is not None and self._lnw_cache_tt.is_allocated():
            ttnn.deallocate(self._lnw_cache_tt)
        t = ttnn.from_torch(
            lnw.detach().float().reshape(1, 1, 1, self.c).contiguous(),
            dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.device,
        )
        self._lnw_cache_key = key
        self._lnw_cache_tt = t
        return t

    def _dw_pack_matmul(self, dx_hi, dx_lo, F_all, m_tot: int, cfg, cg_kw: dict):
        """Compute ``dW_pack = (dx_hi + dx_lo)^T @ F_all`` in fp32 using split-K on full core grid."""
        from .device_optim import _safe_dealloc

        c, k_pack = self.c, self.k_pack
        # Split-K=64 (fallback 32) on full core grid saturates all Tensix cores for narrow [384, 128]
        # outputs (~5x faster than ungridded split-K=32, bit-equivalent IEEE fp32 tree reduction).
        split_k = 64 if (m_tot % (64 * 32) == 0) else 32
        if (m_tot % (split_k * 32) == 0) and (c % 32 == 0) and (k_pack % 32 == 0):
            m_sub = m_tot // split_k
            dx_hi_3d = ttnn.reshape(dx_hi, [split_k, m_sub, c])
            dx_lo_3d = ttnn.reshape(dx_lo, [split_k, m_sub, c])
            F_3d = ttnn.reshape(F_all, [split_k, m_sub, k_pack])
            dw0_b = ttnn.matmul(
                dx_hi_3d, F_3d, transpose_a=True, dtype=ttnn.float32, compute_kernel_config=cfg, **cg_kw,
            )
            dw1_b = ttnn.matmul(
                dx_lo_3d, F_3d, transpose_a=True, dtype=ttnn.float32, compute_kernel_config=cfg, **cg_kw,
            )
            _safe_dealloc(dx_hi_3d, keep=dx_hi)
            _safe_dealloc(dx_lo_3d, keep=dx_lo)
            _safe_dealloc(F_3d, keep=F_all)
            ttnn.deallocate(dx_hi)
            ttnn.deallocate(dx_lo)
            ttnn.deallocate(F_all)
            ttnn.add(dw0_b, dw1_b, output_tensor=dw0_b)
            ttnn.deallocate(dw1_b)
            cur = dw0_b
            s = split_k
            while s > 1:
                h = s // 2
                a = ttnn.slice(cur, [0, 0, 0], [h, c, k_pack])
                b = ttnn.slice(cur, [h, 0, 0], [s, c, k_pack])
                ttnn.add(a, b, output_tensor=a)
                ttnn.deallocate(b)
                ttnn.deallocate(cur)
                cur = a
                s = h
            dW_pack = ttnn.reshape(cur, [c, k_pack])
            _safe_dealloc(cur, keep=dW_pack)
            return dW_pack

        F_2d = ttnn.reshape(F_all, [m_tot, k_pack])
        dw0 = ttnn.matmul(dx_hi, F_2d, transpose_a=True, dtype=ttnn.float32, compute_kernel_config=cfg, **cg_kw)
        dw1 = ttnn.matmul(dx_lo, F_2d, transpose_a=True, dtype=ttnn.float32, compute_kernel_config=cfg, **cg_kw)
        ttnn.deallocate(dx_hi)
        ttnn.deallocate(dx_lo)
        _safe_dealloc(F_2d, keep=F_all)
        ttnn.deallocate(F_all)
        ttnn.add(dw0, dw1, output_tensor=dw0)
        ttnn.deallocate(dw1)
        return dw0

    def _mm_f_wt(self, F_bf16, w_parts, cfg):
        """Compute ``F_bf16 @ sum(w_parts)^T`` in fp32 (HiFi4 + fp32_dest_acc, full core grid).

        When ``w_parts`` is a 2-part bf16 residual pair ``(hi, lo)`` on a real Blackhole device
        with tile-aligned dimensions, fuses both passes into one ``minimal_matmul`` over
        ``[F, F] @ [hi, lo]^T``: halves fp32 output DRAM traffic (saves ~403 MB peak DRAM at
        ``mbs=4``), runs ~3.3x faster, and preserves full HiFi4 + fp32_dest_acc accuracy.
        """
        from .device_optim import _core_grid, _safe_dealloc
        from ..rfd4 import nontrunk_fused as _ntf

        if (
            len(w_parts) == 2
            and hasattr(ttnn, "experimental")
            and hasattr(ttnn.experimental, "minimal_matmul")
            and _ntf.is_real_device(self.device)
            and F_bf16.dtype == ttnn.bfloat16
            and F_bf16.layout == ttnn.TILE_LAYOUT
            and len(F_bf16.shape) in (2, 3)
            and (len(F_bf16.shape) == 2 or int(F_bf16.shape[0]) == 1)
        ):
            m = int(F_bf16.shape[-2])
            k = int(F_bf16.shape[-1])
            n = int(w_parts[0].shape[0])
            if (
                m % 32 == 0
                and k % 32 == 0
                and n % 32 == 0
                and int(w_parts[0].shape[1]) == k
                and int(w_parts[1].shape[0]) == n
                and int(w_parts[1].shape[1]) == k
            ):
                key = (id(w_parts[0]), id(w_parts[1]))
                w_cat_t = self._w_cat_t_cache.get(key)
                w_cat_t_owned = False
                if w_cat_t is None or not w_cat_t.is_allocated():
                    wc = ttnn.concat([w_parts[0], w_parts[1]], dim=-1)
                    w_cat_t = ttnn.transpose(wc, -2, -1)
                    ttnn.deallocate(wc)
                    w_cat_t_owned = True
                is_3d = len(F_bf16.shape) == 3
                F_2d = ttnn.reshape(F_bf16, [m, k]) if is_3d else F_bf16
                F2 = ttnn.concat([F_2d, F_2d], dim=-1)
                if is_3d:
                    _safe_dealloc(F_2d, keep=F_bf16)
                cg_grid = self.device.compute_with_storage_grid_size()
                kt = (2 * k) // 32
                mmc_cls = getattr(ttnn, "MinimalMatmulConfig", None)
                mc = (
                    mmc_cls(
                        M_block_size=4,
                        K_block_size=min(8, max(1, kt)),
                        N_block_size=4,
                        subblock_h=1,
                        subblock_w=4,
                        compute_with_storage_grid_size=cg_grid,
                    )
                    if mmc_cls is not None
                    else None
                )
                out_2d = ttnn.experimental.minimal_matmul(
                    F2, w_cat_t, dtype=ttnn.float32, compute_kernel_config=cfg, config=mc,
                )
                ttnn.deallocate(F2)
                if w_cat_t_owned:
                    ttnn.deallocate(w_cat_t)
                if is_3d:
                    out_3d = ttnn.reshape(out_2d, [1, m, n])
                    _safe_dealloc(out_2d, keep=out_3d)
                    return out_3d
                return out_2d

        cg = _core_grid(self.device)
        acc = None
        for wp in w_parts:
            p = ttnn.matmul(F_bf16, wp, transpose_b=True, dtype=ttnn.float32,
                            compute_kernel_config=cfg, core_grid=cg)
            if acc is None:
                acc = p
            else:
                ttnn.add(acc, p, output_tensor=acc)
                ttnn.deallocate(p)
        return acc

    def _build_f_const(self, enc: EncodedPair):
        """Reconstruct exact ``[b_c, n*n, const_w]`` bf16 TILE const features strictly on card."""
        b_c = 1 if enc.dedup else enc.k
        nn2 = enc.n * enc.n
        if enc.fallback_const is not None:
            return ttnn.from_torch(enc.fallback_const, dtype=ttnn.bfloat16,
                                   layout=ttnn.TILE_LAYOUT, device=self.device)

        def _embed(idx_t: torch.Tensor, tbl):
            idx_tt = ttnn.from_torch(
                idx_t.reshape(1, b_c * nn2).contiguous(),
                dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device,
            )
            e = ttnn.embedding(idx_tt, tbl, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            ttnn.deallocate(idx_tt)
            return e

        blocks = []
        li, si = 0, 0
        misc_acc = None
        for kind, idx_t in enc.idx_onehot:
            if kind == "large":
                blocks.append(_embed(idx_t, self._tbl_large_oh[li]))
                li += 1
            else:
                e = _embed(idx_t, self._tbl_small_oh[si])
                si += 1
                if misc_acc is None:
                    misc_acc = e
                else:
                    nxt = ttnn.add(misc_acc, e)
                    ttnn.deallocate(misc_acc)
                    ttnn.deallocate(e)
                    misc_acc = nxt

        if self.misc_w > 0:
            es = _embed(enc.idx_scalar, self._tbl_scalar)
            if misc_acc is None:
                misc_acc = es
            else:
                nxt = ttnn.add(misc_acc, es)
                ttnn.deallocate(misc_acc)
                ttnn.deallocate(es)
                misc_acc = nxt
            blocks.append(misc_acc)

        if len(blocks) == 1:
            f_c = blocks[0]
        else:
            f_c = ttnn.concat(blocks, dim=-1)
            for bl in blocks:
                ttnn.deallocate(bl)
        return f_c  # [1, b_c * n*n, const_w] bf16 TILE

    def candidates(self, enc: EncodedPair, dtype=None) -> tuple[object, _PairStepCache]:
        """Build grad-off candidate ``z_init`` [K, n, n, c] on card and cache const state for winner."""
        from .device_optim import _core_grid, _safe_dealloc

        with ag.no_grad():
            cfg = ag.precise_config()
            cg = _core_grid(self.device)
            k, n, c = enc.k, enc.n, self.c
            b_c = 1 if enc.dedup else k
            nn2 = n * n

            ws_parts, wc_parts = self._pack_weights_on_card()
            F_const = self._build_f_const(enc)  # [1, b_c * nn2, const_w] bf16 TILE
            C_flat = self._mm_f_wt(F_const, wc_parts, cfg)  # [1, b_c * nn2, c] fp32
            for t in wc_parts:
                ttnn.deallocate(t)
            C = ttnn.reshape(C_flat, (b_c, n, n, c))
            _safe_dealloc(C_flat, keep=C)

            bins_tt = ttnn.from_torch(
                enc.bins_step.reshape(1, k * nn2).contiguous(),
                dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device,
            )
            F_step_k = ttnn.embedding(
                bins_tt, self._tbl_step, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )  # [1, k * nn2, step_w] bf16 TILE
            ttnn.deallocate(bins_tt)

            lnw = self.builder.init_repr_factory.ln_out.weight.detach().float()
            if dtype == ttnn.bfloat16:
                # Grad-off bf16 candidate pass: 1-part bf16 step projection + fused ttnn.rms_norm (~35 ms faster).
                rows_flat = ttnn.matmul(F_step_k, ws_parts[0], transpose_b=True, dtype=ttnn.bfloat16,
                                        compute_kernel_config=cfg, core_grid=cg)
                rows = ttnn.reshape(rows_flat, (k, n, n, c))
                _safe_dealloc(rows_flat, keep=rows)
                C16 = ttnn.typecast(C, ttnn.bfloat16)
                x = ttnn.add(rows, C16)
                ttnn.deallocate(rows)
                ttnn.deallocate(C16)
                lnw_1d = ttnn.from_torch(lnw.reshape(c).contiguous(), dtype=ttnn.bfloat16,
                                         layout=ttnn.TILE_LAYOUT, device=self.device)
                gam_tt = ttnn.from_torch(enc.gamma.detach().float().reshape(k, 1, 1, c).contiguous(),
                                         dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.device)
                bet_tt = ttnn.from_torch(enc.beta.detach().float().reshape(k, 1, 1, c).contiguous(),
                                         dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.device)
                a = ttnn.rms_norm(x, epsilon=self.e1, weight=lnw_1d, compute_kernel_config=cfg)
                ttnn.deallocate(x)
                ttnn.deallocate(lnw_1d)
                bb = ttnn.rms_norm(a, epsilon=self.e2, compute_kernel_config=cfg)
                ttnn.deallocate(a)
                z1 = ttnn.multiply(bb, gam_tt)
                ttnn.deallocate(bb)
                ttnn.deallocate(gam_tt)
                z = ttnn.add(z1, bet_tt)
                ttnn.deallocate(z1)
                ttnn.deallocate(bet_tt)
            else:
                rows_flat = self._mm_f_wt(F_step_k, ws_parts, cfg)  # [1, k * nn2, c] fp32
                rows = ttnn.reshape(rows_flat, (k, n, n, c))
                _safe_dealloc(rows_flat, keep=rows)
                x = ttnn.add(rows, C)
                ttnn.deallocate(rows)
                lnw_tt = ttnn.from_torch(lnw.reshape(1, 1, 1, c).contiguous(), dtype=ttnn.float32,
                                         layout=ttnn.TILE_LAYOUT, device=self.device)
                gam_tt = ttnn.from_torch(enc.gamma.detach().float().reshape(k, 1, 1, c).contiguous(),
                                         dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.device)
                bet_tt = ttnn.from_torch(enc.beta.detach().float().reshape(k, 1, 1, c).contiguous(),
                                         dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.device)
                z = _norm_adaln_on_card(x, lnw_tt, gam_tt, bet_tt, self.e1, self.e2, c, cfg)
                for t in (x, lnw_tt, gam_tt, bet_tt):
                    ttnn.deallocate(t)
                if dtype is not None and z.dtype != dtype:
                    z32, z = z, ttnn.typecast(z, dtype)
                    ttnn.deallocate(z32)

        cache = _PairStepCache(k, n, enc.dedup, C, F_const, F_step_k, ws_parts)
        return z, cache

    def winner_taped(self, cache: _PairStepCache, win_idx: int, gamma_w: torch.Tensor,
                     beta_w: torch.Tensor, bridge, dtype=None):
        """Taped winner ``z_init`` [1, n, n, c] and backward strictly on card (0 pair PCIe bytes).

        Consumes and releases ``cache`` (reusing ``C``, ``F_const``, and ``F_step_k[win_idx]``).
        """
        from .device_optim import _core_grid, _safe_dealloc, _split2_bf16

        cfg = ag.precise_config()
        cg = _core_grid(self.device)
        n, c = cache.n, self.c
        nn2 = n * n
        w = int(win_idx)
        fac = self.builder.init_repr_factory
        W, lnw = fac.linear_out.weight, fac.ln_out.weight

        with ag.no_grad():
            # Slice winner's F_step [1, nn2, step_w] and F_const [1, nn2, const_w] on card (tile-aligned: 65536 % 32 == 0).
            F_step_w = ttnn.slice(cache.F_step_k, [0, w * nn2, 0], [1, (w + 1) * nn2, self.step_w])
            _safe_dealloc(cache.F_step_k, keep=F_step_w)
            cache.F_step_k = None

            if cache.dedup:
                F_const_w = cache.F_const
                C_w = cache.C
                cache.F_const = None
                cache.C = None
            else:
                F_const_w = ttnn.slice(cache.F_const, [0, w * nn2, 0], [1, (w + 1) * nn2, self.const_w])
                _safe_dealloc(cache.F_const, keep=F_const_w)
                cache.F_const = None
                C_w = ttnn.slice(cache.C, [w, 0, 0, 0], [w + 1, n, n, c])
                _safe_dealloc(cache.C, keep=C_w)
                cache.C = None

            rows_flat = self._mm_f_wt(F_step_w, cache.ws_parts, cfg)
            for t in cache.ws_parts:
                ttnn.deallocate(t)
            cache.ws_parts = None

            rows_w = ttnn.reshape(rows_flat, (1, n, n, c))
            _safe_dealloc(rows_flat, keep=rows_w)
            x_w = ttnn.add(rows_w, C_w)
            ttnn.deallocate(rows_w)
            ttnn.deallocate(C_w)

            row_t = lambda v: ttnn.from_torch(v.detach().float().reshape(1, 1, 1, c).contiguous(),
                                              dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.device)
            w_tt, g_tt, b_tt = row_t(lnw), row_t(gamma_w), row_t(beta_w)
            z, n1, r1, bb, r2 = _norm_adaln_on_card(
                x_w, w_tt, g_tt, b_tt, self.e1, self.e2, c, cfg, cg, return_saved=True,
            )
            ttnn.deallocate(x_w)
            ttnn.deallocate(b_tt)
            if dtype is not None and z.dtype != dtype:
                z32, z = z, ttnn.typecast(z, dtype)
                ttnn.deallocate(z32)

        leaves = [bridge.up(t, ttnn.float32) for t in (W, lnw.view(1, c), gamma_w.reshape(1, c), beta_w.reshape(1, c))]
        if not any(t.requires_grad for t in leaves):
            for t in (n1, r1, bb, r2, F_step_w, F_const_w, w_tt, g_tt):
                ttnn.deallocate(t)
            return ag.Tensor(z)

        k_orig, k_orig_pad, k_pack = self.k_orig, self._k_orig_pad, self.k_pack
        p_inv = self._P_pack_to_orig

        def make():
            def bw(g):
                mean = lambda v: ag._row_mean(v, cfg, c)
                g_owned = False
                if g.dtype != ttnn.float32:
                    g = ttnn.typecast(g, ttnn.float32)
                    g_owned = True

                Wl, Ll, Gl, Bl = leaves
                if Bl.requires_grad:
                    Bl.add_grad(ag._sum_leading(g, Bl.value.shape))
                if Gl.requires_grad:
                    gb = ttnn.multiply(g, bb)
                    Gl.add_grad(ag._sum_leading(gb, Gl.value.shape))
                    ttnn.deallocate(gb)
                db = ttnn.multiply(g, g_tt)
                if g_owned:
                    ttnn.deallocate(g)
                dbb = ttnn.multiply(db, bb)
                mdbb = mean(dbb)
                ttnn.deallocate(dbb)
                b_proj = ttnn.multiply(bb, mdbb)
                ttnn.deallocate(mdbb)
                db_sub = ttnn.subtract(db, b_proj)
                ttnn.deallocate(b_proj)
                da = ttnn.multiply(db_sub, r2)
                for t in (db, db_sub, bb, r2):
                    ttnn.deallocate(t)

                if Ll.requires_grad:
                    dan1 = ttnn.multiply(da, n1)
                    Ll.add_grad(ag._sum_leading(dan1, Ll.value.shape))
                    ttnn.deallocate(dan1)
                if Wl.requires_grad:
                    dn1 = ttnn.multiply(da, w_tt)
                    dn1n1 = ttnn.multiply(dn1, n1)
                    mdn = mean(dn1n1)
                    ttnn.deallocate(dn1n1)
                    n1_proj = ttnn.multiply(n1, mdn)
                    ttnn.deallocate(mdn)
                    dn1_sub = ttnn.subtract(dn1, n1_proj)
                    ttnn.deallocate(n1_proj)
                    dx = ttnn.multiply(dn1_sub, r1)
                    ttnn.deallocate(dn1)
                    ttnn.deallocate(dn1_sub)

                    F_all = ttnn.concat([F_step_w, F_const_w], dim=-1)  # [1, nn2, k_pack] bf16 TILE
                    ttnn.deallocate(F_step_w)
                    ttnn.deallocate(F_const_w)
                    F_2d = ttnn.reshape(F_all, [nn2, k_pack])
                    dx_2d = ttnn.reshape(dx, [nn2, c])
                    dx_hi, dx_lo = _split2_bf16(dx_2d)
                    _safe_dealloc(dx_2d, keep=dx)
                    ttnn.deallocate(dx)

                    dw0 = ttnn.matmul(dx_hi, F_2d, transpose_a=True, dtype=ttnn.float32,
                                      compute_kernel_config=cfg, core_grid=cg)
                    dw1 = ttnn.matmul(dx_lo, F_2d, transpose_a=True, dtype=ttnn.float32,
                                      compute_kernel_config=cfg, core_grid=cg)
                    ttnn.deallocate(dx_hi)
                    ttnn.deallocate(dx_lo)
                    _safe_dealloc(F_2d, keep=F_all)
                    ttnn.deallocate(F_all)
                    dW_pack = ttnn.add(dw0, dw1)
                    ttnn.deallocate(dw0)
                    ttnn.deallocate(dw1)

                    # Exact inverse column permutation on card: [c, k_pack] @ [k_pack, k_orig_pad] -> [c, k_orig]
                    dp_hi, dp_lo = _split2_bf16(dW_pack)
                    ttnn.deallocate(dW_pack)
                    u0 = ttnn.matmul(dp_hi, p_inv, dtype=ttnn.float32,
                                     compute_kernel_config=cfg, core_grid=cg)
                    u1 = ttnn.matmul(dp_lo, p_inv, dtype=ttnn.float32,
                                     compute_kernel_config=cfg, core_grid=cg)
                    ttnn.deallocate(dp_hi)
                    ttnn.deallocate(dp_lo)
                    dW_pad = ttnn.add(u0, u1)
                    ttnn.deallocate(u0)
                    ttnn.deallocate(u1)
                    if k_orig_pad != k_orig:
                        dW = ttnn.slice(dW_pad, [0, 0], [c, k_orig])
                        _safe_dealloc(dW_pad, keep=dW)
                    else:
                        dW = dW_pad
                    Wl.add_grad(dW)
                else:
                    ttnn.deallocate(F_step_w)
                    ttnn.deallocate(F_const_w)

                for t in (da, n1, r1, w_tt, g_tt):
                    ttnn.deallocate(t)
            return bw

        return ag._tape(z, leaves, make, reads=())

    def _build_f_const_spmd(self, encs: list[EncodedPair], dedup_all: bool, *, pair_stacked: dict | None = None):
        """Reconstruct sharded ``[1, b_c * n*n, const_w]`` bf16 TILE const features across a MeshDevice."""
        from .mesh_dp import put_sharded

        k, n = encs[0].k, encs[0].n
        b_c = 1 if dedup_all else k
        nn2 = n * n

        def _expand_b(t: torch.Tensor, e_dedup: bool) -> torch.Tensor:
            if (not dedup_all) and e_dedup:
                return t.expand(k, *t.shape[1:]).contiguous()
            return t

        if any(e.fallback_const is not None for e in encs):
            pieces = [_expand_b(e.fallback_const.reshape(1 if e.dedup else k, nn2, self.const_w), e.dedup)
                      .reshape(1, b_c * nn2, self.const_w) for e in encs]
            return put_sharded(torch.cat(pieces, dim=0), self.device,
                               dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)

        def _embed_stacked(stacked: torch.Tensor, tbl):
            idx_tt = put_sharded(stacked, self.device, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)
            e = ttnn.embedding(idx_tt, tbl, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            ttnn.deallocate(idx_tt)
            return e

        def _embed_spmd(idx_list: list[torch.Tensor], tbl):
            stacked = torch.cat([t.reshape(1, b_c * nn2) for t in idx_list], dim=0).contiguous()
            return _embed_stacked(stacked, tbl)

        blocks = []
        li, si = 0, 0
        misc_acc = None
        if pair_stacked is not None:
            for kind, stacked in pair_stacked["onehot"]:
                if kind == "large":
                    blocks.append(_embed_stacked(stacked, self._tbl_large_oh[li]))
                    li += 1
                else:
                    e_t = _embed_stacked(stacked, self._tbl_small_oh[si])
                    si += 1
                    if misc_acc is None:
                        misc_acc = e_t
                    else:
                        nxt = ttnn.add(misc_acc, e_t)
                        ttnn.deallocate(misc_acc)
                        ttnn.deallocate(e_t)
                        misc_acc = nxt
            if self.misc_w > 0 and pair_stacked["scalar"] is not None:
                es = _embed_stacked(pair_stacked["scalar"], self._tbl_scalar)
                if misc_acc is None:
                    misc_acc = es
                else:
                    nxt = ttnn.add(misc_acc, es)
                    ttnn.deallocate(misc_acc)
                    ttnn.deallocate(es)
                    misc_acc = nxt
                blocks.append(misc_acc)
        else:
            for idx_pos, (kind, _) in enumerate(encs[0].idx_onehot):
                idx_list = [_expand_b(e.idx_onehot[idx_pos][1], e.dedup) for e in encs]
                if kind == "large":
                    blocks.append(_embed_spmd(idx_list, self._tbl_large_oh[li]))
                    li += 1
                else:
                    e_t = _embed_spmd(idx_list, self._tbl_small_oh[si])
                    si += 1
                    if misc_acc is None:
                        misc_acc = e_t
                    else:
                        nxt = ttnn.add(misc_acc, e_t)
                        ttnn.deallocate(misc_acc)
                        ttnn.deallocate(e_t)
                        misc_acc = nxt

            if self.misc_w > 0:
                sc_list = [_expand_b(e.idx_scalar, e.dedup) for e in encs]
                es = _embed_spmd(sc_list, self._tbl_scalar)
                if misc_acc is None:
                    misc_acc = es
                else:
                    nxt = ttnn.add(misc_acc, es)
                    ttnn.deallocate(misc_acc)
                    ttnn.deallocate(es)
                    misc_acc = nxt
                blocks.append(misc_acc)

        if len(blocks) == 1:
            f_c = blocks[0]
        else:
            f_c = ttnn.concat(blocks, dim=-1)
            for bl in blocks:
                ttnn.deallocate(bl)
        return f_c  # [1, b_c * n*n, const_w] bf16 TILE per chip

    def _build_f_const_and_step_spmd(
        self,
        encs: list[EncodedPair],
        dedup_all: bool,
        *,
        pair_stacked: dict | None,
        bins_stacked: torch.Tensor,
    ):
        """Upload all const + step uint32 index tensors in ONE ``put_sharded`` call and embed on card."""
        from .device_optim import _safe_dealloc
        from .mesh_dp import put_sharded

        if any(e.fallback_const is not None for e in encs):
            f_c = self._build_f_const_spmd(encs, dedup_all, pair_stacked=pair_stacked)
            bins_tt = put_sharded(bins_stacked, self.device, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)
            f_s = ttnn.embedding(
                bins_tt, self._tbl_step, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            ttnn.deallocate(bins_tt)
            return f_c, f_s

        k, n = encs[0].k, encs[0].n
        b_c = 1 if dedup_all else k
        nn2 = n * n

        def _expand_b(t: torch.Tensor, e_dedup: bool) -> torch.Tensor:
            if (not dedup_all) and e_dedup:
                return t.expand(k, *t.shape[1:]).contiguous()
            return t

        host_parts: list[torch.Tensor] = []
        tags: list[tuple[str, int]] = []
        li, si = 0, 0
        if pair_stacked is not None:
            for kind, stacked in pair_stacked["onehot"]:
                host_parts.append(stacked)
                if kind == "large":
                    tags.append(("large", li))
                    li += 1
                else:
                    tags.append(("small", si))
                    si += 1
            if self.misc_w > 0 and pair_stacked["scalar"] is not None:
                host_parts.append(pair_stacked["scalar"])
                tags.append(("scalar", 0))
        else:
            for idx_pos, (kind, _) in enumerate(encs[0].idx_onehot):
                idx_list = [_expand_b(e.idx_onehot[idx_pos][1], e.dedup) for e in encs]
                host_parts.append(torch.cat([t.reshape(1, b_c * nn2) for t in idx_list], dim=0))
                if kind == "large":
                    tags.append(("large", li))
                    li += 1
                else:
                    tags.append(("small", si))
                    si += 1
            if self.misc_w > 0:
                sc_list = [_expand_b(e.idx_scalar, e.dedup) for e in encs]
                host_parts.append(torch.cat([t.reshape(1, b_c * nn2) for t in sc_list], dim=0))
                tags.append(("scalar", 0))

        host_parts.append(bins_stacked)
        tags.append(("step", 0))

        # Pack all uint32 index tensors into [world, total_rows, n] so each ROW_MAJOR row
        # is only n*4 bytes (1 KB at n=256) and ttnn.slice never overflows L1 even at large micro-bs.
        world = int(bins_stacked.shape[0])
        packed_host = torch.cat(
            [p.reshape(world, -1, n) for p in host_parts], dim=1,
        ).contiguous()
        packed_tt = put_sharded(packed_host, self.device, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)

        blocks = []
        misc_acc = None
        f_step_k = None
        row_off = 0
        for part, (kind, tidx) in zip(host_parts, tags):
            w = int(part.shape[1])
            r = w // n
            sl3 = ttnn.slice(packed_tt, [0, row_off, 0], [1, row_off + r, n])
            row_off += r
            sl2 = ttnn.reshape(sl3, (r, n))
            if kind == "large":
                tbl = self._tbl_large_oh[tidx]
                e_t = ttnn.embedding(sl2, tbl, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                e_flat = ttnn.reshape(e_t, (1, w, int(e_t.shape[-1])))
                _safe_dealloc(e_t, keep=e_flat)
                blocks.append(e_flat)
            elif kind == "small":
                tbl = self._tbl_small_oh[tidx]
                e_t = ttnn.embedding(sl2, tbl, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                if misc_acc is None:
                    misc_acc = e_t
                else:
                    nxt = ttnn.add(misc_acc, e_t)
                    ttnn.deallocate(misc_acc)
                    ttnn.deallocate(e_t)
                    misc_acc = nxt
            elif kind == "scalar":
                es = ttnn.embedding(sl2, self._tbl_scalar, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                if misc_acc is None:
                    misc_acc = es
                else:
                    nxt = ttnn.add(misc_acc, es)
                    ttnn.deallocate(misc_acc)
                    ttnn.deallocate(es)
                    misc_acc = nxt
                misc_flat = ttnn.reshape(misc_acc, (1, w, int(misc_acc.shape[-1])))
                _safe_dealloc(misc_acc, keep=misc_flat)
                blocks.append(misc_flat)
                misc_acc = None
            else:
                fs = ttnn.embedding(
                    sl2, self._tbl_step, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
                f_step_k = ttnn.reshape(fs, (1, w, int(fs.shape[-1])))
                _safe_dealloc(fs, keep=f_step_k)
            _safe_dealloc(sl2, keep=sl3)
            ttnn.deallocate(sl3)
        ttnn.deallocate(packed_tt)

        if len(blocks) == 1:
            f_c = blocks[0]
        else:
            f_c = ttnn.concat(blocks, dim=-1)
            for bl in blocks:
                ttnn.deallocate(bl)
        return f_c, f_step_k

    def candidates_spmd(
        self,
        encs: list[EncodedPair],
        dtype=None,
        *,
        pair_stacked: dict | None = None,
        need_z: bool = True,
        allow_dedup: bool = True,
    ) -> tuple[object, _PairStepCache]:
        """SPMD ``candidates`` across a ``MeshDevice``: builds per-chip ``[K, n, n, c]`` on card."""
        from .device_optim import _core_grid, _mm_cg, _safe_dealloc
        from .mesh_dp import put_sharded

        with ag.no_grad():
            cfg = ag.precise_config()
            cg = _core_grid(self.device)
            cg_kw = _mm_cg(cg)
            k, n, c = encs[0].k, encs[0].n, self.c
            dedup_all = (
                (pair_stacked["dedup_all"] if pair_stacked is not None else all(e.dedup for e in encs))
                if allow_dedup else False
            )
            b_c = 1 if dedup_all else k
            nn2 = n * n

            fused_k1 = (not need_z) and (not allow_dedup)
            ws_parts, wc_parts = self._pack_weights_on_card(split=not fused_k1, cached=fused_k1)
            if fused_k1:
                from ..rfd4 import nontrunk_fused as _ntf
                if (
                    _ntf.PAIR_EMBED_FUSED
                    and self._can_pair_embed
                    and _ntf.is_real_device(self.device)
                    and ((k * nn2) % 32 == 0)
                    and not any(e.fallback_const is not None for e in encs)
                ):
                    packed_u32 = None if pair_stacked is None else pair_stacked.get("packed_u32_full")
                    if packed_u32 is None:
                        if pair_stacked is not None and "bins" in pair_stacked and "onehot" in pair_stacked:
                            packed_u32 = self._pack_u32_from_pair_stacked(pair_stacked, encs)
                        else:
                            packed_u32 = self._pack_u32_from_encs(encs)
                    packed_tt = put_sharded(
                        packed_u32, self.device, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
                    )
                    F_all = _ntf.pair_embed_pack(
                        packed_tt,
                        k_pack=self.k_pack,
                        oh_specs=self._embed_oh_specs,
                        has_scalar=self._embed_has_scalar,
                        misc_off=self.misc_off,
                        bin_slots=self._scalar_bin_slots,
                        tern_slot=self._scalar_tern_slot,
                        pack_bytes=self._embed_pack_bytes,
                    )
                    ttnn.deallocate(packed_tt)
                    cache = _PairStepCache(k, n, False, None, F_all, None, ws_parts, owns_ws=False)
                    return None, cache

            if pair_stacked is not None:
                bins_stacked = pair_stacked["bins"]
            else:
                bins_stacked = torch.cat([e.bins_step.reshape(1, k * nn2) for e in encs], dim=0).contiguous()
            use_ps = (
                pair_stacked
                if (pair_stacked is not None and (allow_dedup or not pair_stacked.get("dedup_all", True)))
                else None
            )
            F_const, F_step_k = self._build_f_const_and_step_spmd(
                encs, dedup_all,
                pair_stacked=use_ps,
                bins_stacked=bins_stacked,
            )
            if fused_k1:
                F_all = ttnn.concat([F_step_k, F_const], dim=-1)
                ttnn.deallocate(F_step_k)
                ttnn.deallocate(F_const)
                cache = _PairStepCache(k, n, False, None, F_all, None, ws_parts, owns_ws=False)
                return None, cache

            C_flat = self._mm_f_wt(F_const, wc_parts, cfg)
            for t in wc_parts:
                ttnn.deallocate(t)
            C = ttnn.reshape(C_flat, (b_c, n, n, c))
            _safe_dealloc(C_flat, keep=C)

            if not need_z:
                cache = _PairStepCache(k, n, dedup_all, C, F_const, F_step_k, ws_parts)
                return None, cache

            lnw = self.builder.init_repr_factory.ln_out.weight.detach().float()
            gam_all = torch.cat([e.gamma.detach().float().reshape(k, 1, 1, c) for e in encs], dim=0)
            bet_all = torch.cat([e.beta.detach().float().reshape(k, 1, 1, c) for e in encs], dim=0)

            if dtype == ttnn.bfloat16:
                # Grad-off bf16 candidate pass: 1-part bf16 step projection + fused ttnn.rms_norm.
                rows_flat = ttnn.matmul(
                    F_step_k, ws_parts[0], transpose_b=True, dtype=ttnn.bfloat16,
                    compute_kernel_config=cfg, **cg_kw,
                )
                rows = ttnn.reshape(rows_flat, (k, n, n, c))
                _safe_dealloc(rows_flat, keep=rows)
                C16 = ttnn.typecast(C, ttnn.bfloat16)
                x = ttnn.add(rows, C16)
                ttnn.deallocate(rows)
                ttnn.deallocate(C16)
                lnw_1d = ttnn.from_torch(
                    lnw.reshape(c).contiguous(), dtype=ttnn.bfloat16,
                    layout=ttnn.TILE_LAYOUT, device=self.device,
                )
                gam_tt = put_sharded(gam_all, self.device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
                bet_tt = put_sharded(bet_all, self.device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
                a = ttnn.rms_norm(x, epsilon=self.e1, weight=lnw_1d, compute_kernel_config=cfg)
                ttnn.deallocate(x)
                ttnn.deallocate(lnw_1d)
                bb = ttnn.rms_norm(a, epsilon=self.e2, compute_kernel_config=cfg)
                ttnn.deallocate(a)
                z1 = ttnn.multiply(bb, gam_tt)
                ttnn.deallocate(bb)
                ttnn.deallocate(gam_tt)
                z = ttnn.add(z1, bet_tt)
                ttnn.deallocate(z1)
                ttnn.deallocate(bet_tt)
            else:
                rows_flat = self._mm_f_wt(F_step_k, ws_parts, cfg)
                rows = ttnn.reshape(rows_flat, (k, n, n, c))
                _safe_dealloc(rows_flat, keep=rows)
                x = ttnn.add(rows, C)
                ttnn.deallocate(rows)
                lnw_tt = ttnn.from_torch(
                    lnw.reshape(1, 1, 1, c).contiguous(), dtype=ttnn.float32,
                    layout=ttnn.TILE_LAYOUT, device=self.device,
                )
                gam_tt = put_sharded(gam_all, self.device, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)
                bet_tt = put_sharded(bet_all, self.device, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)
                z = _norm_adaln_on_card(x, lnw_tt, gam_tt, bet_tt, self.e1, self.e2, c, cfg, cg)
                for t in (x, lnw_tt, gam_tt, bet_tt):
                    ttnn.deallocate(t)
                if dtype is not None and z.dtype != dtype:
                    z32, z = z, ttnn.typecast(z, dtype)
                    ttnn.deallocate(z32)

        cache = _PairStepCache(k, n, dedup_all, C, F_const, F_step_k, ws_parts)
        return z, cache

    def winner_taped_spmd(
        self,
        cache: _PairStepCache,
        encs: list[EncodedPair],
        win_indices: list[int] | None,
        gamma_w: torch.Tensor,
        beta_w: torch.Tensor,
        bridge,
        dtype=None,
        *,
        dev_pair_grads: dict | None = None,
    ):
        """SPMD taped winner ``z_init`` [b_local, n, n, c] per chip.

        When ``win_indices`` is ``None`` (``K=1`` with ``micro_bs = cache.k >= 1``), keeps all
        ``b_local = cache.k`` examples per chip without slicing or re-embedding.
        """
        from .device_optim import _core_grid, _mm_cg, _safe_dealloc, _split2_bf16
        from .mesh_dp import put_sharded, select_per_rank_candidate

        cfg = ag.precise_config()
        cg = _core_grid(self.device)
        cg_kw = _mm_cg(cg)
        all_candidates = win_indices is None
        world = len(encs) if all_candidates else len(win_indices)
        b_local = int(cache.k) if all_candidates else 1
        n_ex = world * b_local
        n, c = cache.n, self.c
        nn2 = n * n
        fac = self.builder.init_repr_factory
        W, lnw = fac.linear_out.weight, fac.ln_out.weight

        fused_all = all_candidates and (cache.C is None) and (cache.F_step_k is None)
        from ..rfd4 import nontrunk_fused as _ntf
        use_fused_norm = (
            _ntf.PAIR_NORM_FUSED
            and _ntf.is_real_device(self.device)
            and (nn2 % 32 == 0)
            and (c % 32 == 0)
            and (c // 32 <= 16)
            and (b_local <= 32)
        )
        with ag.no_grad():
            if fused_all:
                F_all_saved = cache.F_const
                cache.F_const = None
                F_step_w = None
                F_const_w = None
                x_flat = self._mm_f_wt(F_all_saved, cache.ws_parts, cfg)
                if cache.owns_ws:
                    for t in cache.ws_parts:
                        ttnn.deallocate(t)
                cache.ws_parts = None
                x_w = ttnn.reshape(x_flat, (b_local, n, n, c))
                _safe_dealloc(x_flat, keep=x_w)
            else:
                F_all_saved = None
                if all_candidates:
                    F_step_w = cache.F_step_k
                    cache.F_step_k = None
                elif len(set(win_indices)) == 1:
                    w = int(win_indices[0])
                    if cache.k == 1 and w == 0:
                        F_step_w = cache.F_step_k
                        cache.F_step_k = None
                    else:
                        F_step_w = ttnn.slice(cache.F_step_k, [0, w * nn2, 0], [1, (w + 1) * nn2, self.step_w])
                        _safe_dealloc(cache.F_step_k, keep=F_step_w)
                        cache.F_step_k = None
                else:
                    if cache.F_step_k is not None and cache.F_step_k.is_allocated():
                        ttnn.deallocate(cache.F_step_k)
                    cache.F_step_k = None
                    win_bins = torch.cat(
                        [encs[r].bins_step[int(win_indices[r]):int(win_indices[r]) + 1].reshape(1, nn2)
                         for r in range(world)],
                        dim=0,
                    ).contiguous()
                    win_bins_tt = put_sharded(win_bins, self.device, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)
                    F_step_w = ttnn.embedding(
                        win_bins_tt, self._tbl_step, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    )
                    ttnn.deallocate(win_bins_tt)

                if all_candidates or cache.dedup:
                    F_const_w = cache.F_const
                    C_w = cache.C
                    cache.F_const = None
                    cache.C = None
                else:
                    fc_3d = ttnn.reshape(cache.F_const, (cache.k, nn2, self.const_w))
                    F_const_w = select_per_rank_candidate(fc_3d, win_indices, self.device)
                    _safe_dealloc(fc_3d, keep=cache.F_const)
                    _safe_dealloc(cache.F_const, keep=F_const_w)
                    cache.F_const = None
                    C_w = select_per_rank_candidate(cache.C, win_indices, self.device)
                    _safe_dealloc(cache.C, keep=C_w)
                    cache.C = None

                rows_flat = self._mm_f_wt(F_step_w, cache.ws_parts, cfg)
                if cache.owns_ws:
                    for t in cache.ws_parts:
                        ttnn.deallocate(t)
                cache.ws_parts = None

                rows_w = ttnn.reshape(rows_flat, (b_local, n, n, c))
                _safe_dealloc(rows_flat, keep=rows_w)
                x_w = ttnn.add(rows_w, C_w)
                ttnn.deallocate(rows_w)
                ttnn.deallocate(C_w)

            w_tt = self._get_lnw_tt(lnw)
            g_tt = put_sharded(gamma_w.detach().float().reshape(n_ex, 1, 1, c),
                               self.device, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)
            b_tt = put_sharded(beta_w.detach().float().reshape(n_ex, 1, 1, c),
                               self.device, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)
            b_tt_kept = False
            if use_fused_norm:
                fwd_dt = dtype if dtype in (ttnn.float32, ttnn.bfloat16) else ttnn.float32
                z = _ntf.pair_norm_adaln_fwd(x_w, w_tt, g_tt, b_tt, self.e1, self.e2, out_dtype=fwd_dt)
                if dev_pair_grads is not None:
                    b_tt_kept = True
                else:
                    ttnn.deallocate(b_tt)
                    b_tt = None
                n1 = r1 = bb = r2 = None
            else:
                z, n1, r1, bb, r2 = _norm_adaln_on_card(
                    x_w, w_tt, g_tt, b_tt, self.e1, self.e2, c, cfg, cg, return_saved=True,
                )
                ttnn.deallocate(x_w)
                x_w = None
                ttnn.deallocate(b_tt)
                b_tt = None
            if dtype is not None and z.dtype != dtype:
                z32, z = z, ttnn.typecast(z, dtype)
                ttnn.deallocate(z32)

        def _up_reuse_sharded(h: torch.Tensor, existing_tt):
            if hasattr(bridge, "up_existing"):
                return bridge.up_existing(h, existing_tt)
            if type(bridge).__name__ == "MeshBridge":
                leaf = ag.Tensor(existing_tt, requires_grad=h.requires_grad)
                if h.requires_grad:
                    bridge.ups.append((h, leaf, False))
                return leaf
            return bridge.up(h, ttnn.float32)

        g_tt_view = None
        b_tt_view = None
        if dev_pair_grads is not None:
            w_wants = bool(W.requires_grad)
            l_wants = bool(lnw.requires_grad)
            if use_fused_norm and b_tt_kept:
                g_tt_view = ttnn.reshape(g_tt, [b_local, c])
                b_tt_view = ttnn.reshape(b_tt, [b_local, c])
                Gl = _up_reuse_sharded(gamma_w.reshape(n_ex, c), g_tt_view)
                Bl = _up_reuse_sharded(beta_w.reshape(n_ex, c), b_tt_view)
            else:
                Gl = bridge.up(gamma_w.reshape(n_ex, c), ttnn.float32)
                Bl = bridge.up(beta_w.reshape(n_ex, c), ttnn.float32)
            Wl, Ll = None, None
            leaves = [Gl, Bl]
            if (w_wants or l_wants) and not any(t.requires_grad for t in leaves):
                leaves.append(ag.Tensor(w_tt, requires_grad=True))
            if not (w_wants or l_wants or Gl.requires_grad or Bl.requires_grad):
                if g_tt_view is not None:
                    _safe_dealloc(g_tt_view, keep=g_tt)
                if b_tt_view is not None:
                    _safe_dealloc(b_tt_view, keep=b_tt)
                for t in (x_w, n1, r1, bb, r2, F_all_saved, F_step_w, F_const_w, g_tt, b_tt):
                    if t is not None:
                        ttnn.deallocate(t)
                return ag.Tensor(z)
        else:
            Wl = bridge.up_replicated(W, ttnn.float32)
            Ll = bridge.up_replicated(lnw.view(1, c), ttnn.float32)
            Gl = bridge.up(gamma_w.reshape(n_ex, c), ttnn.float32)
            Bl = bridge.up(beta_w.reshape(n_ex, c), ttnn.float32)
            w_wants = bool(Wl.requires_grad)
            l_wants = bool(Ll.requires_grad)
            leaves = [Wl, Ll, Gl, Bl]
            if not any(t.requires_grad for t in leaves):
                for t in (x_w, n1, r1, bb, r2, F_all_saved, F_step_w, F_const_w, g_tt, b_tt):
                    if t is not None:
                        ttnn.deallocate(t)
                return ag.Tensor(z)

        k_orig, k_orig_pad, k_pack = self.k_orig, self._k_orig_pad, self.k_pack
        p_inv = self._P_pack_to_orig

        def make():
            def bw(g):
                if use_fused_norm:
                    g_in = g
                    g_owned = False
                    if g_in.dtype not in (ttnn.float32, ttnn.bfloat16):
                        g_in = ttnn.typecast(g_in, ttnn.bfloat16)
                        g_owned = True
                    dBl, dGl, d_lnw, dx_hi, dx_lo = _ntf.pair_norm_adaln_bw(
                        x_w, g_in, w_tt, g_tt, self.e1, self.e2,
                        do_bl=bool(Bl.requires_grad),
                        do_gl=bool(Gl.requires_grad),
                        do_lnw=bool(l_wants),
                        do_dx=bool(w_wants),
                    )
                    ttnn.deallocate(x_w)
                    if g_tt_view is not None:
                        _safe_dealloc(g_tt_view, keep=g_tt)
                    ttnn.deallocate(g_tt)
                    if b_tt_view is not None:
                        _safe_dealloc(b_tt_view, keep=b_tt)
                    if b_tt is not None and b_tt.is_allocated():
                        ttnn.deallocate(b_tt)
                    if g_owned:
                        ttnn.deallocate(g_in)
                    if Bl.requires_grad and dBl is not None:
                        Bl.add_grad(dBl)
                    elif dBl is not None:
                        ttnn.deallocate(dBl)
                    if Gl.requires_grad and dGl is not None:
                        Gl.add_grad(dGl)
                    elif dGl is not None:
                        ttnn.deallocate(dGl)
                    if l_wants and d_lnw is not None:
                        if dev_pair_grads is not None:
                            d_lnw_1d = ttnn.reshape(d_lnw, (c,))
                            _safe_dealloc(d_lnw, keep=d_lnw_1d)
                            dev_pair_grads["glue.pair_repr_builder.init_repr_factory.ln_out.weight"] = d_lnw_1d
                        else:
                            Ll.add_grad(d_lnw)
                    elif d_lnw is not None:
                        ttnn.deallocate(d_lnw)
                    if w_wants:
                        if F_all_saved is not None:
                            F_all = F_all_saved
                        else:
                            F_all = ttnn.concat([F_step_w, F_const_w], dim=-1)
                            ttnn.deallocate(F_step_w)
                            ttnn.deallocate(F_const_w)
                        dW_pack = self._dw_pack_matmul(dx_hi, dx_lo, F_all, b_local * nn2, cfg, cg_kw)
                        dp_hi, dp_lo = _split2_bf16(dW_pack)
                        ttnn.deallocate(dW_pack)
                        u0 = ttnn.matmul(dp_hi, p_inv, dtype=ttnn.float32, compute_kernel_config=cfg, **cg_kw)
                        u1 = ttnn.matmul(dp_lo, p_inv, dtype=ttnn.float32, compute_kernel_config=cfg, **cg_kw)
                        ttnn.deallocate(dp_hi)
                        ttnn.deallocate(dp_lo)
                        dW_pad = ttnn.add(u0, u1)
                        ttnn.deallocate(u0)
                        ttnn.deallocate(u1)
                        if k_orig_pad != k_orig:
                            dW = ttnn.slice(dW_pad, [0, 0], [c, k_orig])
                            _safe_dealloc(dW_pad, keep=dW)
                        else:
                            dW = dW_pad
                        if dev_pair_grads is not None:
                            dev_pair_grads["glue.pair_repr_builder.init_repr_factory.linear_out.weight"] = dW
                        else:
                            Wl.add_grad(dW)
                    else:
                        for t in (dx_hi, dx_lo, F_all_saved, F_step_w, F_const_w):
                            if t is not None:
                                ttnn.deallocate(t)
                    return

                mean = lambda v: ag._row_mean(v, cfg, c)
                g_owned = False
                if g.dtype != ttnn.float32:
                    g = ttnn.typecast(g, ttnn.float32)
                    g_owned = True

                if Bl.requires_grad:
                    if b_local == 1:
                        Bl.add_grad(ag._sum_leading(g, Bl.value.shape))
                    else:
                        g_r = ttnn.reshape(g, [b_local, nn2, c])
                        Bl.add_grad(ttnn.sum(g_r, dim=1))
                        _safe_dealloc(g_r, keep=g)
                if Gl.requires_grad:
                    gb = ttnn.multiply(g, bb)
                    if b_local == 1:
                        Gl.add_grad(ag._sum_leading(gb, Gl.value.shape))
                    else:
                        gb_r = ttnn.reshape(gb, [b_local, nn2, c])
                        Gl.add_grad(ttnn.sum(gb_r, dim=1))
                        _safe_dealloc(gb_r, keep=gb)
                    ttnn.deallocate(gb)
                db = ttnn.multiply(g, g_tt)
                ttnn.deallocate(g_tt)
                if g_owned:
                    ttnn.deallocate(g)
                dbb = ttnn.multiply(db, bb)
                mdbb = mean(dbb)
                ttnn.deallocate(dbb)
                b_proj = ttnn.multiply(bb, mdbb)
                ttnn.deallocate(mdbb)
                ttnn.deallocate(bb)
                ttnn.subtract(db, b_proj, output_tensor=db)
                ttnn.deallocate(b_proj)
                ttnn.multiply(db, r2, output_tensor=db)
                ttnn.deallocate(r2)
                da = db

                if l_wants:
                    dan1 = ttnn.multiply(da, n1)
                    d_lnw = ag._sum_leading(dan1, (1, c))
                    ttnn.deallocate(dan1)
                    if dev_pair_grads is not None:
                        d_lnw_1d = ttnn.reshape(d_lnw, (c,))
                        _safe_dealloc(d_lnw, keep=d_lnw_1d)
                        dev_pair_grads["glue.pair_repr_builder.init_repr_factory.ln_out.weight"] = d_lnw_1d
                    else:
                        Ll.add_grad(d_lnw)
                if w_wants:
                    ttnn.multiply(da, w_tt, output_tensor=da)
                    dn1 = da
                    dn1n1 = ttnn.multiply(dn1, n1)
                    mdn = mean(dn1n1)
                    ttnn.deallocate(dn1n1)
                    n1_proj = ttnn.multiply(n1, mdn)
                    ttnn.deallocate(mdn)
                    ttnn.deallocate(n1)
                    ttnn.subtract(dn1, n1_proj, output_tensor=dn1)
                    ttnn.deallocate(n1_proj)
                    ttnn.multiply(dn1, r1, output_tensor=dn1)
                    ttnn.deallocate(r1)
                    dx = dn1

                    if F_all_saved is not None:
                        F_all = F_all_saved
                    else:
                        F_all = ttnn.concat([F_step_w, F_const_w], dim=-1)
                        ttnn.deallocate(F_step_w)
                        ttnn.deallocate(F_const_w)
                    dx_2d = ttnn.reshape(dx, [b_local * nn2, c])
                    dx_hi, dx_lo = _split2_bf16(dx_2d)
                    _safe_dealloc(dx_2d, keep=dx)
                    ttnn.deallocate(dx)

                    dW_pack = self._dw_pack_matmul(dx_hi, dx_lo, F_all, b_local * nn2, cfg, cg_kw)

                    dp_hi, dp_lo = _split2_bf16(dW_pack)
                    ttnn.deallocate(dW_pack)
                    u0 = ttnn.matmul(dp_hi, p_inv, dtype=ttnn.float32, compute_kernel_config=cfg, **cg_kw)
                    u1 = ttnn.matmul(dp_lo, p_inv, dtype=ttnn.float32, compute_kernel_config=cfg, **cg_kw)
                    ttnn.deallocate(dp_hi)
                    ttnn.deallocate(dp_lo)
                    dW_pad = ttnn.add(u0, u1)
                    ttnn.deallocate(u0)
                    ttnn.deallocate(u1)
                    if k_orig_pad != k_orig:
                        dW = ttnn.slice(dW_pad, [0, 0], [c, k_orig])
                        _safe_dealloc(dW_pad, keep=dW)
                    else:
                        dW = dW_pad
                    if dev_pair_grads is not None:
                        dev_pair_grads["glue.pair_repr_builder.init_repr_factory.linear_out.weight"] = dW
                    else:
                        Wl.add_grad(dW)
                else:
                    for t in (da, n1, r1, F_all_saved, F_step_w, F_const_w):
                        if t is not None:
                            ttnn.deallocate(t)
            return bw

        return ag._tape(z, leaves, make, reads=())

    def _k1_embed_ops(self, idx_all_tt, n: int, oh_kinds: list[str], has_scalar: bool):
        """Eager 1-transfer embedding reconstruction for K=1 pair builder -> (F_const_w, F_step_w)."""
        from .device_optim import _safe_dealloc

        nn2 = n * n
        blocks = []
        li, si = 0, 0
        misc_acc = None
        cursor = 0
        for kind in oh_kinds:
            sl = ttnn.slice(idx_all_tt, [0, cursor, 0], [1, cursor + 1, nn2])
            idx_2d = ttnn.reshape(sl, [1, nn2])
            _safe_dealloc(sl, keep=idx_2d)
            cursor += 1
            if kind == "large":
                e_t = ttnn.embedding(idx_2d, self._tbl_large_oh[li], layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                li += 1
                blocks.append(e_t)
            else:
                e_t = ttnn.embedding(idx_2d, self._tbl_small_oh[si], layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                si += 1
                if misc_acc is None:
                    misc_acc = e_t
                else:
                    nxt = ttnn.add(misc_acc, e_t)
                    ttnn.deallocate(misc_acc)
                    ttnn.deallocate(e_t)
                    misc_acc = nxt
            ttnn.deallocate(idx_2d)

        if has_scalar:
            sl = ttnn.slice(idx_all_tt, [0, cursor, 0], [1, cursor + 1, nn2])
            idx_2d = ttnn.reshape(sl, [1, nn2])
            _safe_dealloc(sl, keep=idx_2d)
            cursor += 1
            es = ttnn.embedding(idx_2d, self._tbl_scalar, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            ttnn.deallocate(idx_2d)
            if misc_acc is None:
                misc_acc = es
            else:
                nxt = ttnn.add(misc_acc, es)
                ttnn.deallocate(misc_acc)
                ttnn.deallocate(es)
                misc_acc = nxt
            blocks.append(misc_acc)

        if len(blocks) == 1:
            F_const_w = blocks[0]
        else:
            F_const_w = ttnn.concat(blocks, dim=-1)
            for bl in blocks:
                ttnn.deallocate(bl)

        sl_b = ttnn.slice(idx_all_tt, [0, cursor, 0], [1, cursor + 1, nn2])
        bins_2d = ttnn.reshape(sl_b, [1, nn2])
        _safe_dealloc(sl_b, keep=bins_2d)
        F_step_w = ttnn.embedding(bins_2d, self._tbl_step, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(bins_2d)
        return F_const_w, F_step_w

    def _k1_fwd_ops(self, F_const_w, F_step_w, w_pack_tt, lnw_tt, gb_tt, n: int, dtype):
        """Pure TILE device-op forward for K=1 pair builder (MeshTrace-capturable)."""
        from .device_optim import _core_grid, _safe_dealloc

        cfg = ag.precise_config()
        cg = _core_grid(self.device)
        c = self.c

        ws_parts = []
        wc_parts = []
        for pi in range(3):
            ws_sl = ttnn.slice(w_pack_tt, [pi, 0, 0], [pi + 1, c, self.step_w])
            ws_2d = ttnn.reshape(ws_sl, [c, self.step_w])
            _safe_dealloc(ws_sl, keep=ws_2d)
            ws_parts.append(ws_2d)
            wc_sl = ttnn.slice(w_pack_tt, [pi, 0, self.step_w], [pi + 1, c, self.k_pack])
            wc_2d = ttnn.reshape(wc_sl, [c, self.const_w])
            _safe_dealloc(wc_sl, keep=wc_2d)
            wc_parts.append(wc_2d)

        C_flat = self._mm_f_wt(F_const_w, wc_parts, cfg)
        for t in wc_parts:
            ttnn.deallocate(t)
        C_w = ttnn.reshape(C_flat, (1, n, n, c))
        _safe_dealloc(C_flat, keep=C_w)

        rows_flat = self._mm_f_wt(F_step_w, ws_parts, cfg)
        for t in ws_parts:
            ttnn.deallocate(t)
        rows_w = ttnn.reshape(rows_flat, (1, n, n, c))
        _safe_dealloc(rows_flat, keep=rows_w)

        x_w = ttnn.add(rows_w, C_w)
        ttnn.deallocate(rows_w)
        ttnn.deallocate(C_w)

        g_tt = ttnn.slice(gb_tt, [0, 0, 0, 0], [1, 1, 1, c])
        b_tt = ttnn.slice(gb_tt, [0, 1, 0, 0], [1, 2, 1, c])
        z, n1, r1, bb, r2 = _norm_adaln_on_card(
            x_w, lnw_tt, g_tt, b_tt, self.e1, self.e2, c, cfg, cg, return_saved=True,
        )
        ttnn.deallocate(x_w)
        ttnn.deallocate(g_tt)
        ttnn.deallocate(b_tt)
        if dtype is not None and z.dtype != dtype:
            z32, z = z, ttnn.typecast(z, dtype)
            ttnn.deallocate(z32)
        return z, n1, r1, bb, r2

    def _k1_bwd_ops(self, g_in, gb_tt, lnw_tt, n1, r1, bb, r2, F_const_w, F_step_w, n: int):
        """Pure device-op backward for K=1 pair builder (MeshTrace-capturable, inputs preserved)."""
        from .device_optim import _core_grid, _mm_cg, _safe_dealloc, _split2_bf16

        cfg = ag.precise_config()
        cg = _core_grid(self.device)
        cg_kw = _mm_cg(cg)
        c = self.c
        nn2 = n * n
        k_orig, k_orig_pad, k_pack = self.k_orig, self._k_orig_pad, self.k_pack
        p_inv = self._P_pack_to_orig
        mean = lambda v: ag._row_mean(v, cfg, c)

        g_owned = False
        g = g_in
        if g.dtype != ttnn.float32:
            g = ttnn.typecast(g, ttnn.float32)
            g_owned = True

        dBl = ag._sum_leading(g, (1, c))
        gb = ttnn.multiply(g, bb)
        dGl = ag._sum_leading(gb, (1, c))
        ttnn.deallocate(gb)

        g_tt = ttnn.slice(gb_tt, [0, 0, 0, 0], [1, 1, 1, c])
        db = ttnn.multiply(g, g_tt)
        ttnn.deallocate(g_tt)
        if g_owned:
            ttnn.deallocate(g)
        dbb = ttnn.multiply(db, bb)
        mdbb = mean(dbb)
        ttnn.deallocate(dbb)
        b_proj = ttnn.multiply(bb, mdbb)
        ttnn.deallocate(mdbb)
        db_sub = ttnn.subtract(db, b_proj)
        ttnn.deallocate(b_proj)
        da = ttnn.multiply(db_sub, r2)
        ttnn.deallocate(db)
        ttnn.deallocate(db_sub)

        dan1 = ttnn.multiply(da, n1)
        d_lnw = ag._sum_leading(dan1, (1, c))
        ttnn.deallocate(dan1)
        d_lnw_1d = ttnn.reshape(d_lnw, (c,))
        _safe_dealloc(d_lnw, keep=d_lnw_1d)

        dn1 = ttnn.multiply(da, lnw_tt)
        ttnn.deallocate(da)
        dn1n1 = ttnn.multiply(dn1, n1)
        mdn = mean(dn1n1)
        ttnn.deallocate(dn1n1)
        n1_proj = ttnn.multiply(n1, mdn)
        ttnn.deallocate(mdn)
        dn1_sub = ttnn.subtract(dn1, n1_proj)
        ttnn.deallocate(n1_proj)
        dx = ttnn.multiply(dn1_sub, r1)
        ttnn.deallocate(dn1)
        ttnn.deallocate(dn1_sub)

        F_all = ttnn.concat([F_step_w, F_const_w], dim=-1)
        F_2d = ttnn.reshape(F_all, [nn2, k_pack])
        dx_2d = ttnn.reshape(dx, [nn2, c])
        dx_hi, dx_lo = _split2_bf16(dx_2d)
        _safe_dealloc(dx_2d, keep=dx)
        ttnn.deallocate(dx)

        dw0 = ttnn.matmul(dx_hi, F_2d, transpose_a=True, dtype=ttnn.float32, compute_kernel_config=cfg, **cg_kw)
        dw1 = ttnn.matmul(dx_lo, F_2d, transpose_a=True, dtype=ttnn.float32, compute_kernel_config=cfg, **cg_kw)
        ttnn.deallocate(dx_hi)
        ttnn.deallocate(dx_lo)
        _safe_dealloc(F_2d, keep=F_all)
        ttnn.deallocate(F_all)
        dW_pack = ttnn.add(dw0, dw1)
        ttnn.deallocate(dw0)
        ttnn.deallocate(dw1)

        dp_hi, dp_lo = _split2_bf16(dW_pack)
        ttnn.deallocate(dW_pack)
        u0 = ttnn.matmul(dp_hi, p_inv, dtype=ttnn.float32, compute_kernel_config=cfg, **cg_kw)
        u1 = ttnn.matmul(dp_lo, p_inv, dtype=ttnn.float32, compute_kernel_config=cfg, **cg_kw)
        ttnn.deallocate(dp_hi)
        ttnn.deallocate(dp_lo)
        dW_pad = ttnn.add(u0, u1)
        ttnn.deallocate(u0)
        ttnn.deallocate(u1)
        return dBl, dGl, d_lnw_1d, dW_pad

    def pair_k1_taped_spmd(
        self,
        encs: list[EncodedPair],
        pair_stacked: dict,
        gamma_w: torch.Tensor,
        beta_w: torch.Tensor,
        bridge,
        dtype=None,
        *,
        dev_pair_grads: dict,
        tracer=None,
    ):
        """Fused K=1 SPMD pair forward+backward under MeshTrace (4 H2D transfers, 0 eager ops)."""
        from .mesh_dp import put_sharded

        world = len(encs)
        n, c = encs[0].n, self.c
        fac = self.builder.init_repr_factory
        W, lnw = fac.linear_out.weight, fac.ln_out.weight
        w_wants = bool(W.requires_grad)
        l_wants = bool(lnw.requires_grad)

        from ..rfd4 import nontrunk_fused as _ntf
        nn2 = n * n
        if (
            _ntf.PAIR_EMBED_FUSED
            and _ntf.PAIR_NORM_FUSED
            and self._can_pair_embed
            and _ntf.is_real_device(self.device)
            and (nn2 % 32 == 0)
            and (c % 32 == 0)
            and (c // 32 <= 16)
            and not any(e.fallback_const is not None for e in encs)
        ):
            _, pair_cache = self.candidates_spmd(
                encs, dtype=dtype, pair_stacked=pair_stacked, need_z=False, allow_dedup=False,
            )
            return self.winner_taped_spmd(
                pair_cache, encs, None, gamma_w, beta_w, bridge, dtype=dtype,
                dev_pair_grads=dev_pair_grads,
            )

        idx_all = pair_stacked.get("idx_all")
        if idx_all is None:
            idx_list = [t for _, t in pair_stacked["onehot"]]
            if pair_stacked.get("scalar") is not None:
                idx_list.append(pair_stacked["scalar"])
            idx_list.append(pair_stacked["bins"])
            idx_all = torch.stack(idx_list, dim=1).contiguous()
        oh_kinds = [kind for kind, _ in pair_stacked["onehot"]]
        has_scalar = pair_stacked.get("scalar") is not None

        w_host = W.detach().float()
        w_pack = torch.zeros(c, self.k_pack, dtype=torch.float32)
        w_pack[:, self._pack_cols] = w_host[:, self._orig_cols]
        w_pack_3 = torch.stack(list(split_bf16(w_pack)), dim=0).contiguous()

        gb_all = torch.stack([
            gamma_w.detach().float().reshape(world, 1, c),
            beta_w.detach().float().reshape(world, 1, c),
        ], dim=1).contiguous()

        with ag.no_grad():
            idx_tt = put_sharded(idx_all, self.device, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)
            F_const_w, F_step_w = self._k1_embed_ops(idx_tt, n, oh_kinds, has_scalar)
            ttnn.deallocate(idx_tt)
            w_rm = ttnn.from_torch(w_pack_3, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device)
            w_tt = ttnn.to_layout(w_rm, ttnn.TILE_LAYOUT)
            if w_tt is not w_rm:
                ttnn.deallocate(w_rm)
            lnw_tt = ttnn.from_torch(
                lnw.detach().float().reshape(1, 1, 1, c).contiguous(),
                dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.device,
            )
            gb_tt = put_sharded(gb_all, self.device, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)
            z, n1, r1, bb, r2 = self._k1_fwd_ops(
                F_const_w, F_step_w, w_tt, lnw_tt, gb_tt, n, dtype,
            )
            ttnn.deallocate(w_tt)

        Gl = bridge.up(gamma_w.reshape(world, c), ttnn.float32)
        Bl = bridge.up(beta_w.reshape(world, c), ttnn.float32)
        leaves = [Gl, Bl]

        def make():
            def bw(g):
                dBl, dGl, d_lnw_1d, dW_pad = self._k1_bwd_ops(
                    g, gb_tt, lnw_tt, n1, r1, bb, r2, F_const_w, F_step_w, n,
                )
                if self._k_orig_pad != self.k_orig:
                    dW = ttnn.slice(dW_pad, [0, 0], [c, self.k_orig])
                    ttnn.deallocate(dW_pad)
                else:
                    dW = dW_pad
                for t in (gb_tt, lnw_tt, n1, r1, bb, r2, F_const_w, F_step_w):
                    ttnn.deallocate(t)
                if Bl.requires_grad:
                    Bl.add_grad(dBl)
                else:
                    ttnn.deallocate(dBl)
                if Gl.requires_grad:
                    Gl.add_grad(dGl)
                else:
                    ttnn.deallocate(dGl)
                if l_wants:
                    dev_pair_grads["glue.pair_repr_builder.init_repr_factory.ln_out.weight"] = d_lnw_1d
                else:
                    ttnn.deallocate(d_lnw_1d)
                if w_wants:
                    dev_pair_grads["glue.pair_repr_builder.init_repr_factory.linear_out.weight"] = dW
                else:
                    ttnn.deallocate(dW)
            return bw

        return ag._tape(z, leaves, make, reads=())

    def deallocate(self) -> None:
        for t in [self._P_pack_to_orig, self._tbl_step, self._tbl_scalar,
                  self._lnw_cache_tt,
                  *self._tbl_large_oh, *self._tbl_small_oh]:
            if t is not None and t.is_allocated():
                ttnn.deallocate(t)
        self._lnw_cache_tt = None
        self._lnw_cache_key = None
        if self._w_cache_parts is not None:
            for grp in self._w_cache_parts:
                if grp is not None:
                    for t in grp:
                        if t is not None and t.is_allocated():
                            ttnn.deallocate(t)
            self._w_cache_parts = None
            self._w_cache_key = None
        if self._w_cat_t_cache:
            for t in self._w_cat_t_cache.values():
                if t is not None and t.is_allocated():
                    ttnn.deallocate(t)
            self._w_cat_t_cache.clear()
