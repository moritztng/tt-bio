"""Fast taped and untaped PairTransition (`LayerNorm -> fc1+ReLU -> fc2`) on `minimal_matmul`.

Avoids three bottlenecks in the composed `PairUpdate._transition` path at `micro_bs >= 1`:
1. Runs all four pair-sized projections (`fc1`, `fc2`, `dh = dy @ w2^T`, `dzn = dh_pre @ w1^T`)
   through `ttnn.experimental.minimal_matmul` with Blackhole/Wormhole-swept block configs
   (`~1.9x` faster than `ttnn.linear` / `ttnn.matmul` at `[4, 256, 256, 384 <-> 768]`).
2. Fuses `ReLU` directly into `fc1`'s `minimal_matmul` packer even under autograd (`u > 0` is
   bit-identical to `relu(u) > 0`), eliminating a full `[B, N, N, H]` DRAM round-trip and
   saving 402 MB of peak DRAM at `mbs=4`.
3. Reuses `autograd._layer_norm_bw` (`lnbw.layer_norm_bw_weights`) and `autograd._sum_leading`
   for exact fp32 weight/bias/norm gradients without touching `autograd.py`.
"""
from __future__ import annotations

import contextlib
import sys

import ttnn

from .. import ops
from ..envflags import env_flag
from ..tenstorrent import COMPUTE_GRID_MAIN, CORE_GRID_MAIN, _mm_core_coord, bfp8_fidelity


def _ag():
    return sys.modules.get("tt_bio.autograd")

#: Enable fast `minimal_matmul` PairTransition (default ON for eligible pair shapes).
PAIR_TRANSITION_FAST = env_flag("TT_BIO_PAIR_TRANSITION_FAST", True)

#: Minimum flattened row count (matches `pair_mm.MIN_ROWS`).
MIN_ROWS = 128 * 128

#: (kt, nt) -> (M_block, K_block, N_block, subblock_h, subblock_w) for pair transitions.
#: Blackhole 12x10 swept winners for [262144, 384 <-> 768] and [262144, 128 <-> 512].
_BLOCK_BF16 = {
    (4, 16): (4, 4, 4, 1, 4),
    (16, 4): (8, 8, 1, 4, 1),
    (12, 24): (8, 4, 4, 1, 4),
    (24, 12): (16, 4, 3, 4, 1),
}
_BLOCK_B8 = {
    (4, 16): (4, 4, 4, 1, 4),
    (16, 4): (8, 8, 1, 4, 1),
    (12, 24): (8, 4, 3, 4, 1),
    (24, 12): (16, 6, 3, 4, 1),
}
#: (kt, nt, x_is_b8, out_is_b8, is_hifi2) -> (Mb, Kb, Nb, sh, sw, cap_gx, cap_gy).
#: Swept on Blackhole 12x10 (1350 MHz) for [4, 256, 256, 384 <-> 768].
#: Keeps stock K_block (4 for bf16->bf16, 6 for b8->bf16) so forward K-reduction matches bit-for-bit.
_BLOCK_SWEEP = {
    (12, 24, False, True, True): (8, 4, 3, 4, 1, 11, 10),    # fc1 bf16->b8 hifi2 (Kb=4): 1.667 ms
    (12, 24, False, False, True): (16, 4, 4, 2, 2, 12, 10),  # dh  bf16->bf16 hifi2: 2.458 ms
    (12, 24, False, False, False): (8, 4, 3, 4, 1, 11, 10),  # dh  bf16->bf16 hifi4 (Kb=4): 2.398 ms
    (24, 12, True, False, True): (16, 6, 3, 4, 1, 11, 10),   # fc2 b8->bf16 hifi2 (Kb=6): 1.428 ms
    (24, 12, False, False, True): (16, 8, 4, 1, 4, 12, 10),  # dzn bf16->bf16 hifi2: 1.594 ms
    (24, 12, False, False, False): (16, 4, 3, 4, 1, 12, 10), # fc2/dzn bf16->bf16 hifi4 (Kb=4): 2.351 ms
}


def _mm_config(x, w, *, out_dtype=None, ckc=None, has_act: bool = False):
    """Return a `MinimalMatmulConfig` for `x @ w` if eligible, else `None`."""
    dts = (x.dtype, w.dtype)
    if (
        not set(dts) <= {ttnn.bfloat16, ttnn.bfloat8_b}
        or len(w.shape) != 2
        or x.layout != ttnn.TILE_LAYOUT
        or w.layout != ttnn.TILE_LAYOUT
        or x.memory_config().buffer_type != ttnn.BufferType.DRAM
    ):
        return None
    bf16 = dts == (ttnn.bfloat16, ttnn.bfloat16)
    shape = [int(d) for d in x.shape]
    K, N = int(w.shape[0]), int(w.shape[1])
    if shape[-1] != K or K % 32 or N % 32:
        return None
    rows = 1
    for d in shape[:-1]:
        rows *= d
    kt, nt = K // 32, N // 32
    x_b8 = x.dtype == ttnn.bfloat8_b
    out_b8 = (out_dtype == ttnn.bfloat8_b) if out_dtype is not None else False
    is_hifi2 = ckc is not None and getattr(ckc, "math_fidelity", None) == ttnn.MathFidelity.HiFi2
    swept = _BLOCK_SWEEP.get((kt, nt, x_b8, out_b8, is_hifi2))
    cap_gx = cap_gy = None
    if swept is not None:
        Mb, Kb, Nb, sh, sw, cap_gx, cap_gy = swept
        if has_act and (kt, nt, x_b8, out_b8, is_hifi2) == (12, 24, False, False, False):
            # fc1 bf16->bf16+relu hifi4 prefers (8, 4, 4, 1, 4) on full 12x10 (2.63 ms vs 3.11 ms)
            Mb, Kb, Nb, sh, sw, cap_gx, cap_gy = 8, 4, 4, 1, 4, 12, 10
    else:
        blk = _BLOCK_BF16.get((kt, nt)) if bf16 else _BLOCK_B8.get((kt, nt))
        if blk is None:
            return None
        Mb, Kb, Nb, sh, sw = blk
    if rows < MIN_ROWS:
        return None
    ragged = shape[-2] % 32 != 0
    if kt % Kb or nt % Nb:
        return None
    if not ragged:
        if rows % 32:
            return None
        mt = rows // 32
        while Mb > sh and mt % Mb:
            Mb //= 2
        if mt % Mb:
            return None
    dev = x.device() if hasattr(x, "device") else None
    if dev is not None:
        gs = dev.compute_with_storage_grid_size()
        gx, gy = int(gs.x), int(gs.y)
    else:
        gx, gy = COMPUTE_GRID_MAIN
    if cap_gx is not None:
        gx = min(gx, cap_gx)
    if cap_gy is not None:
        gy = min(gy, cap_gy)
    return ttnn.MinimalMatmulConfig(
        M_block_size=Mb,
        K_block_size=Kb,
        N_block_size=Nb,
        subblock_h=sh,
        subblock_w=sw,
        compute_with_storage_grid_size=_mm_core_coord(gx, gy),
    )


def _minimal_mm(x, w, *, bias=None, activation: str | None = None, ckc=None, dtype=None):
    """Run `x @ w (+ bias)` on `minimal_matmul` with fallback to `ttnn.linear`."""
    cfg = _mm_config(x, w, out_dtype=dtype, ckc=ckc, has_act=activation is not None)
    if cfg is not None:
        fused_act = (
            ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU)
            if activation == "relu"
            else None
        )
        try:
            return ttnn.experimental.minimal_matmul(
                input_tensor=x,
                weight_tensor=w,
                bias_tensor=bias,
                compute_kernel_config=ckc,
                fused_activation=fused_act,
                dtype=dtype,
                config=cfg,
            )
        except Exception:
            pass
    return ttnn.linear(
        x,
        w,
        bias=bias,
        activation=activation,
        compute_kernel_config=ckc,
        dtype=dtype,
        core_grid=CORE_GRID_MAIN,
    )


def eligible(z, w1, w2) -> bool:
    """True when `pair_transition` can accelerate `LayerNorm -> fc1+ReLU -> fc2`."""
    if not PAIR_TRANSITION_FAST:
        return False
    ag = _ag()
    _val = (lambda t: t.value if isinstance(t, ag.Tensor) else t) if ag is not None else (lambda t: t)
    zv = _val(z)
    w1v = _val(w1)
    w2v = _val(w2)
    if _mm_config(zv, w1v) is None:
        return False
    # Verify fc2 shape (H, C) is also in the swept table.
    H, C = int(w2v.shape[0]), int(w2v.shape[1])
    if H != int(w1v.shape[1]) or C != int(w1v.shape[0]):
        return False
    bf16 = w2v.dtype == ttnn.bfloat16
    table = _BLOCK_BF16 if bf16 else _BLOCK_B8
    return (H // 32, C // 32) in table


def pair_transition(
    z,
    ln_w,
    ln_b,
    w1,
    b1,
    w2,
    b2,
    *,
    eps: float,
    ckc,
    mm_ckc,
    dtype,
    hidden_dtype,
):
    """Run `fc2(relu(fc1(layer_norm(z))))` with fused ReLU and `minimal_matmul` fwd+bwd.

    Returns `None` when not eligible so the caller falls back to its composed path.
    """
    if not eligible(z, w1, w2):
        return None

    ag = _ag()
    _val = (lambda t: t.value if isinstance(t, ag.Tensor) else t) if ag is not None else (lambda t: t)
    zv = _val(z)
    ln_wv = _val(ln_w)
    ln_bv = _val(ln_b)
    w1v = _val(w1)
    b1v = _val(b1)
    w2v = _val(w2)
    b2v = _val(b2)

    w1_ckc = bfp8_fidelity(mm_ckc, zv, w1v)

    taped = ag is not None and ops.taping() and ag.is_grad_enabled()
    if taped:
        z_t = ag._wrap(z)
        ln_wt, ln_bt = ag._wrap(ln_w), ag._wrap(ln_b)
        w1_t, b1_t = ag._wrap(w1), ag._wrap(b1)
        w2_t, b2_t = ag._wrap(w2), ag._wrap(b2)
        parents = [t for t in (z_t, ln_wt, ln_bt, w1_t, b1_t, w2_t, b2_t) if t is not None]
        if not any(t.requires_grad for t in parents):
            taped = False

    with (ag._no_param_scan() if ag is not None else contextlib.nullcontext()):
        zn = ttnn.layer_norm(
            zv, weight=ln_wv, bias=ln_bv, epsilon=eps, compute_kernel_config=ckc,
        )
        h = _minimal_mm(
            zn, w1v, bias=b1v, activation="relu", ckc=w1_ckc, dtype=hidden_dtype,
        )
        if not taped:
            ttnn.deallocate(zn)
        w2_ckc = bfp8_fidelity(mm_ckc, h, w2v)
        out_v = _minimal_mm(
            h, w2v, bias=b2v, activation=None, ckc=w2_ckc, dtype=dtype,
        )
        if not taped:
            ttnn.deallocate(h)

    if not taped:
        return ag.Tensor(out_v) if (ag is not None and isinstance(z, ag.Tensor)) else out_v

    bwcfg1 = ag.bw_matmul_config(zn, w1v)
    bwcfg2 = ag.bw_matmul_config(h, w2v)
    pcfg = ag.precise_config()
    zshape = zv.shape
    w1shape, w2shape = w1v.shape, w2v.shape

    def make():
        def bw(g):
            g_in = g
            need_b2 = b2_t is not None and b2_t.requires_grad
            from .pair_trans_fused import col_sum_fused, eligible_col_sum, eligible_relu_bw, relu_bw_fused
            if need_b2 and eligible_col_sum(g_in, cast_dtype=dtype if g_in.dtype != dtype else None):
                if g_in.dtype != dtype:
                    db2, dy = col_sum_fused(g_in, cast_dtype=dtype)
                    dy_owned = True
                else:
                    db2 = col_sum_fused(g_in)
                    dy = g_in
                    dy_owned = False
                b2_t.add_grad(ag._reduce_to(db2, b2_t.value.shape))
            else:
                dy = g if g.dtype == dtype else ttnn.typecast(g, dtype)
                dy_owned = dy is not g
                if need_b2:
                    b2_t.add_grad(ag._sum_leading(g_in, b2_t.value.shape))

            if w2_t.requires_grad:
                hf = ag._flat2d(h)
                gf = ag._flat2d(dy)
                dw2 = ag._mmvjp_dw(hf, gf, bwcfg2) or ag._matmul(
                    hf,
                    gf,
                    transpose_a=True,
                    dtype=ttnn.float32,
                    compute_kernel_config=bwcfg2,
                )
                w2_t.add_grad(ag._reduce_to(dw2, w2shape))

            need_h_path = (
                z_t.requires_grad
                or w1_t.requires_grad
                or (b1_t is not None and b1_t.requires_grad)
                or (ln_wt is not None and ln_wt.requires_grad)
                or (ln_bt is not None and ln_bt.requires_grad)
            )
            if not need_h_path:
                ttnn.deallocate(h)
                ttnn.deallocate(zn)
                if dy_owned:
                    ttnn.deallocate(dy)
                return

            w2_cur = w2_t.value
            w2_tr = ttnn.transpose(w2_cur, -2, -1)
            dh = _minimal_mm(dy, w2_tr, ckc=bwcfg2, dtype=dtype)
            ttnn.deallocate(w2_tr)
            if dy_owned:
                ttnn.deallocate(dy)

            # ReLU backward (+ optional fused db1): single-pass C++ kernel when eligible
            # (100% bit-exact on both bf16 and bfp8 h, in-place on dh saves 402 MB peak DRAM).
            need_b1 = b1_t is not None and b1_t.requires_grad
            if eligible_relu_bw(dh, h, return_bias_grad=need_b1):
                if need_b1:
                    dh_pre, db1 = relu_bw_fused(dh, h, return_bias_grad=True, in_place=True)
                    ttnn.deallocate(h)
                    if dh_pre is not dh:
                        ttnn.deallocate(dh)
                    b1_t.add_grad(ag._reduce_to(db1, b1_t.value.shape))
                else:
                    dh_pre = relu_bw_fused(dh, h, return_bias_grad=False, in_place=True)
                    ttnn.deallocate(h)
                    if dh_pre is not dh:
                        ttnn.deallocate(dh)
            else:
                # Guard: ttnn.multiply(..., input_tensor_b_activations=[GTZ]) silently corrupts
                # bfloat8_b operand B (cos=0.507 vs fp64 on BH); use explicit ttnn.gtz for bfp8.
                if ag.RELU_BW_GATED and h.dtype != ttnn.bfloat8_b:
                    dh_pre = ttnn.multiply(
                        dh, h, input_tensor_b_activations=[ttnn.UnaryOpType.GTZ],
                    )
                    ttnn.deallocate(h)
                    ttnn.deallocate(dh)
                else:
                    mask = ttnn.gtz(h)
                    ttnn.deallocate(h)
                    dh_pre = ttnn.multiply(dh, mask)
                    ttnn.deallocate(mask)
                    ttnn.deallocate(dh)

                if need_b1:
                    b1_t.add_grad(ag._sum_leading(dh_pre, b1_t.value.shape))

            if w1_t.requires_grad:
                znf = ag._flat2d(zn)
                dhf = ag._flat2d(dh_pre)
                dw1 = ag._mmvjp_dw(znf, dhf, bwcfg1) or ag._matmul(
                    znf,
                    dhf,
                    transpose_a=True,
                    dtype=ttnn.float32,
                    compute_kernel_config=bwcfg1,
                )
                w1_t.add_grad(ag._reduce_to(dw1, w1shape))
            ttnn.deallocate(zn)

            need_ln_path = (
                z_t.requires_grad
                or (ln_wt is not None and ln_wt.requires_grad)
                or (ln_bt is not None and ln_bt.requires_grad)
            )
            if not need_ln_path:
                ttnn.deallocate(dh_pre)
                return

            w1_cur = w1_t.value
            w1_tr = ttnn.transpose(w1_cur, -2, -1)
            dzn = _minimal_mm(dh_pre, w1_tr, ckc=bwcfg1, dtype=dtype)
            ttnn.deallocate(w1_tr)
            ttnn.deallocate(dh_pre)

            if tuple(int(d) for d in dzn.shape) != tuple(int(d) for d in zshape):
                dzn_r = ttnn.reshape(dzn, list(zshape))
                if dzn_r is not dzn:
                    ttnn.deallocate(dzn)
                dzn = dzn_r

            ag._layer_norm_bw(z_t, ln_wt, ln_bt, eps, pcfg, center=True)(dzn)
            ttnn.deallocate(dzn)

        return bw

    return ag._tape(out_v, parents, make, reads=(0,))
