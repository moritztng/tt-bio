"""Pair-aware activation checkpointing and saved-tensor compression for RFD4 Trunk.

Replaces monolithic ``PairUpdate`` checkpointing under ``--grad-checkpoint pair`` with:
1. Sublayer-level checkpointing of ``tri_out`` / ``tri_in`` / ``_transition`` pinned on the
   ``bfloat16`` pair copy ``zb`` (halving checkpoint boundary DRAM and cutting peak recompute
   DRAM by ~3.3x, unlocking ``micro-bs=6`` and ``micro-bs=8`` on Blackhole Galaxies).
2. Reverse-order partial un-checkpointing (keeping the *last* K sublayers live so their saved
   activations are freed during backward *before* earlier checkpointed sublayers recompute).
3. Compact ``bfloat8_b`` saved-activation ``PairTransition`` (fused ReLU in fc1, dropping
   redundant pre-ReLU saves and compressing ``zn``/``h1``/``zb`` by 3x) plus optional
   subgraph ``bfloat8_b`` compression for live ``TriangleMultiplication`` blocks.
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass, replace
from typing import Any, Callable, Optional, Sequence

try:
    import ttnn
except ImportError:
    ttnn = None  # type: ignore[assignment]

# Set temporarily by SPMDMeshTracer during the single eager capture-prep pass right before the
# first win_pair TraceScratch hole opens so head_grads / s_out_ref land at low DRAM addresses
# instead of bisecting contiguous free DRAM.
_LOW_WATERMARK: bool = False


def set_low_watermark(enabled: bool) -> None:
    """Toggle low-DRAM-watermark mode for the one-shot capture-prep eager pass."""
    global _LOW_WATERMARK
    _LOW_WATERMARK = bool(enabled)


def is_low_watermark() -> bool:
    return _LOW_WATERMARK


@dataclass(frozen=True)
class PairCkptPlan:
    """Execution plan for ``Trunk.run_pass`` under ``pair`` checkpoint modes."""

    pair_full_groups: int = 0
    split_pu: bool = True
    biases_live: bool = False
    write_live: bool = False
    trans_live: int = 0          # number of LAST PairUpdate transitions kept live (0..n_pu)
    tri_live: int = 0            # number of LAST tri_out/tri_in calls kept live (0..2*n_pu)
    compress_trans: bool = True  # use compact bfp8-saved PairTransition when trans is live
    compress_tri: bool = False   # compress large bf16 saved tensors of live tri calls to bfp8
    split_full_groups: bool = False  # inside full-checkpointed groups (gc=on), split PairUpdate
    recompute_zn: bool = False   # drop zn in live PairTransition fwd and recompute exact bf16 in bwd
    tri_compress_min_mb: int = 64  # mbs=4 threshold (MiB) for live TriMul bfp8 compression
    tri_compress_skip_ln: bool = False  # keep LayerNorm inputs in exact bf16 inside compressed TriMul
    compact_tri: bool = False    # evict cheap-to-recompute live TriMul intermediates (exact bf16)
    tri_evict_mask: int = 7      # bitmask: 1=in_norm, 2=a/b_gated_move, 4=back_ln+p_out, 8=xw(in_proj)
    tri_raw_live: int = 0        # last K live TriMuls kept uncompacted (Tier 0, 0 overhead)
    tri_xw_live: int = 0         # next K live TriMuls before raw kept at Tier 1
    tri_tier1_evict_mask: Optional[int] = None  # Tier-1 evict mask (None -> tri_evict_mask & 7)
    trans_keep_zn: int = 0       # last K live PairTransitions keep exact bf16 zn even if recompute_zn
    compress_tri_xw: bool = False  # store live TriMul xw [B,N,N,1408] in bfp8 (exact bf16 fwd/LN)
    compress_tri_x: bool = False   # store live TriMul bmm output x [B,N,N,256] in bfp8
    mlp_act_tri_live: Optional[int] = None  # optional tri_live override when tr_hidden_dtype==bfp8
    mlp_act_tri_raw_live: Optional[int] = None  # optional tri_raw_live when tr_hidden_dtype==bfp8
    mlp_act_tri_xw_live: Optional[int] = None   # optional tri_xw_live when tr_hidden_dtype==bfp8
    mlp_act_compress_tri_xw: Optional[bool] = None  # optional compress_tri_xw when tr_hidden_dtype==bfp8
    mlp_act_compress_tri_x: Optional[bool] = None   # optional compress_tri_x when tr_hidden_dtype==bfp8
    bmm_bfp8_tri_evict_mask: Optional[int] = None
    bmm_bfp8_tri_tier1_evict_mask: Optional[int] = None
    bmm_bfp8_tri_raw_live: Optional[int] = None
    bmm_bfp8_tri_xw_live: Optional[int] = None
    bmm_bfp8_trans_keep_zn: Optional[int] = None


def parse_pair_ckpt_spec(
    spec: str,
    *,
    n_groups: int,
    n_pu: int,
    micro_bs: int,
) -> Optional[PairCkptPlan]:
    """Parse a ``Trunk.grad_checkpoint`` string or ``TT_BIO_PAIR_CKPT`` override.

    Returns ``None`` if ``spec`` is not a pair-ckpt spec (handled by legacy path).
    """
    s = str(spec).strip().lower()
    if s == "legacy":
        return None
    if s == "pair":
        env = os.environ.get("TT_BIO_PAIR_CKPT", "").strip().lower()
        if env:
            if env == "legacy":
                return None
            return _parse_explicit_plan(env, n_groups=n_groups, n_pu=n_pu)
        return default_pair_plan(micro_bs=micro_bs, n_pu=n_pu, n_groups=n_groups)
    if s.startswith("pair:"):
        tail = s.split(":", 1)[1]
        if tail.isdigit():
            k = max(0, min(int(tail), n_groups))
            env = os.environ.get("TT_BIO_PAIR_CKPT", "").strip().lower()
            if env == "legacy":
                return PairCkptPlan(pair_full_groups=k, split_pu=False)
            if env:
                base = _parse_explicit_plan(env, n_groups=n_groups, n_pu=n_pu)
                return PairCkptPlan(
                    pair_full_groups=k,
                    split_pu=base.split_pu,
                    biases_live=base.biases_live,
                    write_live=base.write_live,
                    trans_live=base.trans_live,
                    tri_live=base.tri_live,
                    compress_trans=base.compress_trans,
                    compress_tri=base.compress_tri,
                    split_full_groups=base.split_full_groups,
                    recompute_zn=base.recompute_zn,
                    tri_compress_min_mb=base.tri_compress_min_mb,
                    tri_compress_skip_ln=base.tri_compress_skip_ln,
                    compact_tri=base.compact_tri,
                    tri_evict_mask=base.tri_evict_mask,
                    tri_raw_live=base.tri_raw_live,
                    tri_xw_live=base.tri_xw_live,
                    tri_tier1_evict_mask=base.tri_tier1_evict_mask,
                    trans_keep_zn=base.trans_keep_zn,
                    compress_tri_xw=base.compress_tri_xw,
                    compress_tri_x=base.compress_tri_x,
                    mlp_act_tri_live=base.mlp_act_tri_live,
                    mlp_act_tri_raw_live=base.mlp_act_tri_raw_live,
                    mlp_act_tri_xw_live=base.mlp_act_tri_xw_live,
                    mlp_act_compress_tri_xw=base.mlp_act_compress_tri_xw,
                    mlp_act_compress_tri_x=base.mlp_act_compress_tri_x,
                    bmm_bfp8_tri_evict_mask=base.bmm_bfp8_tri_evict_mask,
                    bmm_bfp8_tri_tier1_evict_mask=base.bmm_bfp8_tri_tier1_evict_mask,
                    bmm_bfp8_tri_raw_live=base.bmm_bfp8_tri_raw_live,
                    bmm_bfp8_tri_xw_live=base.bmm_bfp8_tri_xw_live,
                    bmm_bfp8_trans_keep_zn=base.bmm_bfp8_trans_keep_zn,
                )
            return PairCkptPlan(pair_full_groups=k, split_pu=True)
        return _parse_explicit_plan(tail, n_groups=n_groups, n_pu=n_pu)
    if s.startswith("pair_"):
        return _parse_explicit_plan(s[5:], n_groups=n_groups, n_pu=n_pu)
    return None


def _parse_explicit_plan(expr: str, *, n_groups: int, n_pu: int) -> PairCkptPlan:
    """Parse key=val comma-separated spec like ``biases=1,write=1,trans=7,tri=4,ctrans=1,ctri=0,split=1``."""
    kw: dict[str, Any] = dict(
        pair_full_groups=0,
        split_pu=True,
        biases_live=False,
        write_live=False,
        trans_live=0,
        tri_live=0,
        compress_trans=True,
        compress_tri=False,
        split_full_groups=False,
        recompute_zn=False,
        tri_compress_min_mb=64,
        tri_compress_skip_ln=False,
        compact_tri=False,
        tri_evict_mask=7,
        tri_raw_live=0,
        tri_xw_live=0,
        tri_tier1_evict_mask=None,
        trans_keep_zn=0,
        compress_tri_xw=False,
        compress_tri_x=False,
    )
    if expr in ("split", "sublayer"):
        return PairCkptPlan(**kw)
    for tok in expr.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if "=" not in tok:
            if tok == "biases":
                kw["biases_live"] = True
            elif tok == "write":
                kw["write_live"] = True
            elif tok == "split":
                kw["split_pu"] = True
            elif tok == "nosplit":
                kw["split_pu"] = False
            elif tok == "ctrans":
                kw["compress_trans"] = True
            elif tok == "noctrans":
                kw["compress_trans"] = False
            elif tok == "ctri":
                kw["compress_tri"] = True
            elif tok == "noctri":
                kw["compress_tri"] = False
            elif tok == "splitfull":
                kw["split_full_groups"] = True
            elif tok == "rzn":
                kw["recompute_zn"] = True
            elif tok == "norzn":
                kw["recompute_zn"] = False
            elif tok == "ctriskipln":
                kw["tri_compress_skip_ln"] = True
            elif tok == "cmptri":
                kw["compact_tri"] = True
            elif tok == "nocmptri":
                kw["compact_tri"] = False
            elif tok == "ctrixw":
                kw["compress_tri_xw"] = True
            elif tok == "noctrixw":
                kw["compress_tri_xw"] = False
            elif tok == "ctrix":
                kw["compress_tri_x"] = True
            elif tok == "noctrix":
                kw["compress_tri_x"] = False
            else:
                raise ValueError(f"Unknown pair ckpt token: {tok!r}")
            continue
        k, v = tok.split("=", 1)
        k, v = k.strip(), v.strip()
        iv = int(v)
        if k in ("full", "pair_full_groups"):
            kw["pair_full_groups"] = max(0, min(iv, n_groups))
        elif k in ("split", "split_pu"):
            kw["split_pu"] = bool(iv)
        elif k in ("biases", "biases_live"):
            kw["biases_live"] = bool(iv)
        elif k in ("write", "write_live"):
            kw["write_live"] = bool(iv)
        elif k in ("trans", "trans_live"):
            kw["trans_live"] = max(0, min(iv, n_pu))
        elif k in ("tri", "tri_live"):
            kw["tri_live"] = max(0, min(iv, 2 * n_pu))
        elif k in ("ctrans", "compress_trans"):
            kw["compress_trans"] = bool(iv)
        elif k in ("ctri", "compress_tri"):
            kw["compress_tri"] = bool(iv)
        elif k in ("splitfull", "split_full_groups"):
            kw["split_full_groups"] = bool(iv)
        elif k in ("rzn", "recompute_zn"):
            kw["recompute_zn"] = bool(iv)
        elif k in ("ctrimb", "tri_compress_min_mb"):
            kw["tri_compress_min_mb"] = max(1, iv)
        elif k in ("ctriskipln", "tri_compress_skip_ln"):
            kw["tri_compress_skip_ln"] = bool(iv)
        elif k in ("cmptri", "compact_tri"):
            kw["compact_tri"] = bool(iv)
        elif k in ("trievict", "tri_evict_mask"):
            kw["tri_evict_mask"] = max(0, min(iv, 31))
        elif k in ("tri1evict", "tri_tier1_evict_mask"):
            kw["tri_tier1_evict_mask"] = max(0, min(iv, 31))
        elif k in ("tzn", "trans_keep_zn"):
            kw["trans_keep_zn"] = max(0, min(iv, n_pu))
        elif k in ("triraw", "tri_raw_live"):
            kw["tri_raw_live"] = max(0, min(iv, 2 * n_pu))
        elif k in ("trixw", "tri_xw_live"):
            kw["tri_xw_live"] = max(0, min(iv, 2 * n_pu))
        elif k in ("ctrixw", "compress_tri_xw"):
            kw["compress_tri_xw"] = bool(iv)
        elif k in ("ctrix", "compress_tri_x"):
            kw["compress_tri_x"] = bool(iv)
        else:
            raise ValueError(f"Unknown pair ckpt key: {k!r}")
    return PairCkptPlan(**kw)


def default_pair_plan(*, micro_bs: int, n_pu: int, n_groups: int = 8) -> PairCkptPlan:
    """Default DRAM-budgeted pair checkpoint plan per micro-batch size (BH 27.8 GB DRAM)."""
    if micro_bs <= 2:
        return PairCkptPlan(
            split_pu=True,
            biases_live=True,
            write_live=True,
            trans_live=n_pu,
            tri_live=2 * n_pu,
            compress_trans=False,
            compress_tri=False,
        )
    if micro_bs <= 4:
        # Verified on 8x4 BH Galaxy (1350 MHz, 32-chip SPMD traced, ref=0, winp=22, 0 B drift):
        # With MeshDevice DRAM compaction + win_pre slot-sharing unlocking a 2384 MiB/bank win_pair hole:
        #   - pure hifi4 (bf16 PairTransition + bf16 TriMul): 4 raw (Tier 0) + 10 BMM-only (Tier 2,
        #     evict=15), >=201 MB verified inside-hole margin + ~3.0 GB free outside.
        #   - hifi2 + pair_bmm (bfp8 a/b in TriMul BMM): 5 raw (Tier 0) + 9 BMM-only (Tier 2) +
        #     last 2 PairTransitions keep exact bf16 zn, >=201 MB verified inside-hole margin.
        #   - hifi2 + mlp_act (bfp8 tr_hidden_dtype): 5 raw (Tier 0) + 9 BMM-only (Tier 2).
        return PairCkptPlan(
            split_pu=True,
            biases_live=True,
            write_live=True,
            trans_live=n_pu,
            tri_live=2 * n_pu,
            compress_trans=False,
            compress_tri=False,
            recompute_zn=True,
            compact_tri=True,
            tri_evict_mask=15,
            tri_raw_live=min(4, 2 * n_pu),
            tri_xw_live=0,
            mlp_act_tri_raw_live=min(5, 2 * n_pu),
            mlp_act_tri_xw_live=0,
            bmm_bfp8_tri_raw_live=min(5, 2 * n_pu),
            bmm_bfp8_trans_keep_zn=min(2, n_pu),
        )
    # mbs >= 6: full group checkpointing with nested sublayer-split PairUpdate during recompute
    # cuts peak recompute DRAM 3.3x (9.31->2.82 GB at mbs=6, 12.4->3.76 GB at mbs=8).
    return PairCkptPlan(
        pair_full_groups=n_groups,
        split_pu=False,
        biases_live=False,
        write_live=False,
        trans_live=0,
        tri_live=0,
        compress_trans=True,
        compress_tri=False,
        split_full_groups=True,
    )


def _tensor_nbytes(v) -> int:
    """Approximate device byte size of a ``ttnn.Tensor``."""
    try:
        numel = 1
        for d in v.padded_shape:
            numel *= int(d)
    except Exception:
        numel = 1
        for d in v.shape:
            numel *= int(d)
    dt = getattr(v, "dtype", None)
    if dt == ttnn.float32:
        return numel * 4
    if dt == ttnn.bfloat16:
        return numel * 2
    if dt == ttnn.bfloat8_b:
        return (numel * 1088) // 1024
    return numel * 2


def compress_tape_subgraph(
    outputs: Sequence[Any],
    inputs: Sequence[Any],
    *,
    min_bytes: int = 64 << 20,
    target_dtype=None,
    skip_ln_inputs: bool = False,
) -> int:
    """Compress large ``bfloat16`` DRAM intermediates on ``ag``'s tape to ``bfloat8_b``.

    For each qualifying intermediate tensor ``t`` strictly between ``inputs`` and ``outputs``:
    - Immediately casts ``t.value`` from ``bfloat16`` to ``bfloat8_b`` (halving DRAM footprint)
      and deallocates the original ``bfloat16`` buffer.
    - Wraps consumer ``Node.fn`` closures in the subgraph so ``t.value`` is transparently
      decompressed back to ``bfloat16`` right before its first consumer runs in backward and
      deallocated right after its last consumer finishes.

    Returns the number of tensors compressed.
    """
    ag = sys.modules["tt_bio.autograd"]

    if target_dtype is None:
        target_dtype = ttnn.bfloat8_b
    in_ids = {id(t) for t in inputs if isinstance(t, ag.Tensor)}
    out_ids = {id(t) for t in outputs if isinstance(t, ag.Tensor)}
    stop_ids = in_ids | out_ids

    # Walk subgraph backwards from outputs, stopping at inputs and leaf/parameter tensors.
    visited_nodes: dict[int, Any] = {}
    consumers_of: dict[int, list[Any]] = {}
    tensors_by_id: dict[int, ag.Tensor] = {}
    stack = [o for o in outputs if isinstance(o, ag.Tensor) and o.node is not None]
    seen_t: set[int] = set()
    while stack:
        t = stack.pop()
        tid = id(t)
        if tid in seen_t:
            continue
        seen_t.add(tid)
        tensors_by_id[tid] = t
        node = t.node
        if node is None or tid in in_ids:
            continue
        nid = id(node)
        if nid not in visited_nodes:
            visited_nodes[nid] = node
            for p in node.parents:
                pid = id(p)
                consumers_of.setdefault(pid, []).append(node)
                if pid not in in_ids and p.node is not None and pid not in seen_t:
                    stack.append(p)

    # Identify qualifying large bf16 DRAM intermediates strictly inside the subgraph.
    compressed_recs: dict[int, dict[str, Any]] = {}
    for tid, t in tensors_by_id.items():
        if tid in stop_ids:
            continue
        if t.node is None or not t.evictable or t.shares is not None:
            continue
        v = t.value
        try:
            if not v.is_allocated():
                continue
            if v.dtype != ttnn.bfloat16 or v.layout != ttnn.TILE_LAYOUT:
                continue
            if v.memory_config().buffer_type != ttnn.BufferType.DRAM:
                continue
        except Exception:
            continue
        if _tensor_nbytes(v) < min_bytes:
            continue
        c_nodes = consumers_of.get(tid)
        if not c_nodes:
            continue
        # Deduplicate consumer nodes by identity.
        uniq_nodes = list({id(n): n for n in c_nodes}.values())
        if skip_ln_inputs and any(
            "layer_norm" in getattr(n.fn, "__qualname__", "")
            or "ln_bw" in getattr(n.fn, "__qualname__", "")
            or "back_ln" in getattr(n.fn, "__qualname__", "")
            for n in uniq_nodes
        ):
            continue
        from .. import ops
        with ops.suspend_tape():
            comp = ttnn.typecast(v, target_dtype)
            ttnn.deallocate(v)
        t.value = comp
        if t.box is not None:
            t.box[0] = comp
        compressed_recs[tid] = {
            "tensor": t,
            "remaining": len(uniq_nodes),
            "decompressed": False,
            "nodes": uniq_nodes,
        }

    if not compressed_recs:
        return 0

    # Map each consumer node -> list of compressed records it reads.
    node_to_recs: dict[int, list[dict[str, Any]]] = {}
    for rec in compressed_recs.values():
        for n in rec["nodes"]:
            node_to_recs.setdefault(id(n), []).append(rec)

    for nid, recs in node_to_recs.items():
        node = visited_nodes[nid]
        orig_fn = node.fn

        def _make_wrapped(fn_orig, rec_list):
            def _wrapped(g):
                for rec in rec_list:
                    if not rec["decompressed"]:
                        t = rec["tensor"]
                        comp_v = t.value
                        full_v = ttnn.typecast(comp_v, ttnn.bfloat16)
                        ttnn.deallocate(comp_v)
                        t.value = full_v
                        if t.box is not None:
                            t.box[0] = full_v
                        rec["decompressed"] = True
                try:
                    return fn_orig(g)
                finally:
                    for rec in rec_list:
                        rec["remaining"] -= 1
                        if rec["remaining"] <= 0:
                            t = rec["tensor"]
                            v_now = t.value
                            try:
                                if v_now is not None and v_now.is_allocated():
                                    ttnn.deallocate(v_now)
                            except Exception:
                                pass
            return _wrapped

        node.fn = _make_wrapped(orig_fn, recs)

    return len(compressed_recs)


def _fast_ln_fwd(x, weight, bias, eps: float, ckc):
    """Exact bf16 LayerNorm forward using Blackhole 12x10 C++ ``ln_fwd_fused`` when eligible."""
    from . import ln_fwd_fused as _lnf

    if _lnf.eligible_ln_fwd(x, weight, bias, out_dtype=x.dtype, rms=False):
        return _lnf.ln_fwd_fused(x, weight=weight, bias=bias, eps=eps, out_dtype=x.dtype, rms=False)
    return ttnn.layer_norm(x, weight=weight, bias=bias, epsilon=eps, compute_kernel_config=ckc)


def compact_trimul_tape(
    u: Any,
    zb: Any,
    tri_mod: Any,
    pair_mask: Any,
    *,
    evict_mask: int = 7,
    compress_xw: bool = False,
    compress_x: bool = False,
    shared_mask_state: dict[str, Any] | None = None,
) -> dict[str, int]:
    """Shrink DRAM retained by a live taped ``TriangleMultiplication`` via exact recompute & optional BFP8.

    Identifies the standard fused taped ``TriangleMultiplication`` subgraph between ``zb`` and ``u``:
      ``zb -> layer_norm (x_norm_in) -> in_proj_gout (xw) -> 2x gated_move (a, b) -> bmm (x)``
      ``-> back_ln (x_normed) -> linear (p_out) -> out_gate (u)``

    - ``evict_mask & 1``: evict ``x_norm_in`` (201 MB at mbs=4) and recompute exact bf16
      ``layer_norm(zb)`` right before ``in_proj_gout`` backward.
    - ``evict_mask & 2``: evict ``a_chunk`` + ``b_chunk`` (268 MB at mbs=4) and recompute exact
      bf16 ``trimul_gated_move(xw, ...)`` right before BMM backward.
    - ``evict_mask & 4``: evict ``x_normed`` + ``p_out`` (336 MB at mbs=4) and recompute exact
      bf16 ``back_ln(x)`` + ``out_proj(x_normed)`` once across ``out_gate`` and ``out_p`` backward.
    - ``compress_xw``: cast ``xw`` (738 -> 392 MB) to ``bfloat8_b`` for backward storage only
      (forward and both LayerNorms stay exact ``bfloat16``).
    - ``compress_x``: cast BMM output ``x`` (134 -> 71 MB) to ``bfloat8_b`` for backward storage.

    Falls back gracefully per component if the subgraph does not match the fused topology.
    """
    ag = sys.modules["tt_bio.autograd"]
    from .. import ops
    from .. import tenstorrent as T
    from .. import trimul_fused as TF

    stats = {"evicted": 0, "compressed": 0, "saved_bytes": 0}
    if not isinstance(u, ag.Tensor) or u.node is None or not isinstance(zb, ag.Tensor):
        return stats
    if evict_mask == 0 and not compress_xw and not compress_x:
        return stats

    # Walk subgraph backwards from u, stopping at zb and leaves.
    zb_id = id(zb)
    visited_nodes: dict[int, Any] = {}
    consumers_of: dict[int, list[Any]] = {}
    stack = [u]
    seen_t: set[int] = set()
    while stack:
        t = stack.pop()
        tid = id(t)
        if tid in seen_t:
            continue
        seen_t.add(tid)
        node = t.node
        if node is None or tid == zb_id:
            continue
        nid = id(node)
        if nid not in visited_nodes:
            visited_nodes[nid] = node
            for p in node.parents:
                pid = id(p)
                consumers_of.setdefault(pid, []).append(node)
                if pid != zb_id and p.node is not None and pid not in seen_t:
                    stack.append(p)

    def _qual(node) -> str:
        return getattr(node.fn, "__qualname__", "") if node is not None else ""

    def _uniq_cons(t) -> list[Any]:
        return list({id(n): n for n in consumers_of.get(id(t), [])}.values())

    def _is_dram_bf16(t) -> bool:
        if not isinstance(t, ag.Tensor) or t.node is None or not t.evictable or t.shares is not None:
            return False
        v = t.value
        try:
            return (
                v is not None
                and v.is_allocated()
                and v.dtype == ttnn.bfloat16
                and v.layout == ttnn.TILE_LAYOUT
                and v.memory_config().buffer_type == ttnn.BufferType.DRAM
            )
        except Exception:
            return False

    def _set_val(t, v) -> None:
        t.value = v
        if t.box is not None:
            t.box[0] = v

    # Match fused TriMul topology structurally from u backwards.
    u_node = u.node
    p_out = xw = x_normed = x_chunk = a_chunk = b_chunk = bmm_node = x_norm_in = inproj_node = None
    cycle_compact = None
    if "trimul_out_gate" in _qual(u_node) and len(u_node.parents) == 2:
        p_out, xw = u_node.parents[0], u_node.parents[1]
    if (
        p_out is not None
        and p_out.node is not None
        and ("_taped_linear" in _qual(p_out.node) or "_v_matmul" in _qual(p_out.node))
        and p_out.node.parents
    ):
        x_normed = p_out.node.parents[0]
    if x_normed is not None and x_normed.node is not None and "trimul_back_ln" in _qual(x_normed.node) and x_normed.node.parents:
        x_chunk = x_normed.node.parents[0]
    if x_chunk is not None and x_chunk.node is not None and len(x_chunk.node.parents) >= 2:
        cand_a, cand_b = x_chunk.node.parents[0], x_chunk.node.parents[1]
        if (
            cand_a.node is not None
            and cand_b.node is not None
            and "trimul_gated_move" in _qual(cand_a.node)
            and "trimul_gated_move" in _qual(cand_b.node)
            and cand_a.node.parents
            and cand_b.node.parents
            and cand_a.node.parents[0] is xw
            and cand_b.node.parents[0] is xw
        ):
            a_chunk, b_chunk, bmm_node = cand_a, cand_b, x_chunk.node
    elif (
        x_chunk is not None
        and x_chunk.node is not None
        and x_chunk.node.fn is not None
        and getattr(x_chunk.node.fn, "_trimul_cycle_compact", None) is not None
        and len(x_chunk.node.parents) == 1
        and x_chunk.node.parents[0] is xw
    ):
        bmm_node = x_chunk.node
        cycle_compact = bmm_node.fn._trimul_cycle_compact
    if xw is not None and xw.node is not None and "trimul_in_proj_gout" in _qual(xw.node) and xw.node.parents:
        cand_xn = xw.node.parents[0]
        if (
            cand_xn.node is not None
            and cand_xn.node.parents
            and cand_xn.node.parents[0] is zb
            and ("layer_norm" in _qual(cand_xn.node) or "ln_bw" in _qual(cand_xn.node))
        ):
            x_norm_in, inproj_node = cand_xn, xw.node

    # Decide which exact components are safe to evict / compress.
    do_in_norm = bool(
        (evict_mask & 1)
        and x_norm_in is not None
        and inproj_node is not None
        and _is_dram_bf16(x_norm_in)
        and _uniq_cons(x_norm_in) == [inproj_node]
    )

    pair_mask_v = getattr(pair_mask, "value", pair_mask) if pair_mask is not None else None
    slice_c = int(tri_mod._hidden)
    dram_mc = ttnn.DRAM_MEMORY_CONFIG
    mask_a_v = None
    if pair_mask_v is not None and TF.FUSED_MASK:
        try:
            if len(pair_mask_v.shape) == 3:
                mask_a_v = pair_mask_v
        except Exception:
            mask_a_v = None

    with ops.suspend_tape():
        do_ab = bool(
            (evict_mask & 2)
            and a_chunk is not None
            and b_chunk is not None
            and bmm_node is not None
            and xw is not None
            and _is_dram_bf16(a_chunk)
            and _is_dram_bf16(b_chunk)
            and _is_dram_bf16(xw)
            and _uniq_cons(a_chunk) == [bmm_node]
            and _uniq_cons(b_chunk) == [bmm_node]
            and TF.eligible_gated_move(xw.value, slice_c, dram_mc, mask=mask_a_v)
            and TF.eligible_gated_move(xw.value, slice_c, dram_mc, mask=None)
        )
        do_cycle_ab = bool(
            (evict_mask & 2)
            and not do_ab
            and cycle_compact is not None
            and bmm_node is not None
            and xw is not None
            and _is_dram_bf16(xw)
        )

    def _raw_w(w):
        return w.value if isinstance(w, ag.Tensor) else w

    out_norm_w = _raw_w(tri_mod.out_norm_weight)
    out_norm_b = _raw_w(tri_mod.out_norm_bias)
    with ops.suspend_tape():
        do_tail = bool(
            (evict_mask & 4)
            and p_out is not None
            and x_normed is not None
            and x_chunk is not None
            and _is_dram_bf16(p_out)
            and _is_dram_bf16(x_normed)
            and _is_dram_bf16(x_chunk)
            and _uniq_cons(p_out) == [u_node]
            and _uniq_cons(x_normed) == [p_out.node]
            and TF.eligible_back_ln(x_chunk.value, out_norm_w, out_norm_b, dram_mc)
        )
        do_p_out_only = bool(
            not do_tail
            and (evict_mask & 16)
            and p_out is not None
            and x_normed is not None
            and _is_dram_bf16(p_out)
            and _is_dram_bf16(x_normed)
            and _uniq_cons(p_out) == [u_node]
        )

    inproj_qual = _qual(inproj_node) if inproj_node is not None else ""
    xw_is_pg = bool(
        inproj_node is not None
        and "trimul_in_proj_gout_pg" in inproj_qual
        and len(inproj_node.parents) == 4
    )
    xw_is_cat = bool(
        inproj_node is not None
        and not xw_is_pg
        and "trimul_in_proj_gout" in inproj_qual
        and len(inproj_node.parents) == 3
    )
    do_xw = bool(
        (evict_mask & 8)
        and x_norm_in is not None
        and (do_in_norm or _is_dram_bf16(x_norm_in))
        and xw is not None
        and _is_dram_bf16(xw)
        and (xw_is_pg or xw_is_cat)
    )
    do_comp_xw = bool(compress_xw and not do_xw and xw is not None and _is_dram_bf16(xw))
    do_comp_x = bool(compress_x and x_chunk is not None and _is_dram_bf16(x_chunk))

    if not (do_in_norm or do_ab or do_cycle_ab or do_tail or do_p_out_only or do_xw or do_comp_xw or do_comp_x):
        return stats

    # Per-node hook lists executed in strict order:
    #   before_decomp -> before_recomp -> orig_fn(g) -> after_recomp -> after_decomp
    node_hooks: dict[int, dict[str, Any]] = {}

    def _hooks(node):
        nid = id(node)
        h = node_hooks.get(nid)
        if h is None:
            h = node_hooks[nid] = {
                "node": node,
                "before_decomp": [],
                "before_recomp": [],
                "after_recomp": [],
                "after_decomp": [],
            }
        return h

    def _safe_dealloc(v) -> None:
        try:
            if v is not None and v.is_allocated():
                ttnn.deallocate(v)
        except Exception:
            pass

    def _register_bfp8(t, reader_nodes: list[Any]) -> None:
        uniq_readers = list({id(n): n for n in reader_nodes if n is not None}.values())
        if not uniq_readers:
            return
        orig_bytes = _tensor_nbytes(t.value)
        with ops.suspend_tape(), ag._no_param_scan():
            comp = ttnn.typecast(t.value, ttnn.bfloat8_b)
            ttnn.deallocate(t.value)
        _set_val(t, comp)
        stats["compressed"] += 1
        stats["saved_bytes"] += max(0, orig_bytes - _tensor_nbytes(comp))
        state = {"decompressed": False, "remaining": len(uniq_readers)}

        def _before(_t=t, _st=state):
            if not _st["decompressed"]:
                with ops.suspend_tape(), ag._no_param_scan():
                    comp_v = _t.value
                    full_v = ttnn.typecast(comp_v, ttnn.bfloat16)
                    ttnn.deallocate(comp_v)
                _set_val(_t, full_v)
                _st["decompressed"] = True

        def _after(_t=t, _st=state):
            _st["remaining"] -= 1
            if _st["remaining"] <= 0:
                _safe_dealloc(_t.value)

        for rn in uniq_readers:
            h = _hooks(rn)
            h["before_decomp"].append(_before)
            h["after_decomp"].append(_after)

    # 1. Evict x_norm_in (and optionally xw) -> recompute exact bf16 ONCE during backward
    _ensure_in_norm_fn = None
    if do_in_norm:
        nb = _tensor_nbytes(x_norm_in.value)
        with ops.suspend_tape(), ag._no_param_scan():
            ttnn.deallocate(x_norm_in.value)
        stats["evicted"] += 1
        stats["saved_bytes"] += nb
        ln_ckc = T.ln_compute_kernel_config(tri_mod.compute_kernel_config)
        in_w, in_b = _raw_w(tri_mod.in_norm_weight), _raw_w(tri_mod.in_norm_bias)
        in_norm_state = {"ready": False}

        def _ensure_in_norm(_xn=x_norm_in, _zb=zb, _w=in_w, _b=in_b, _ckc=ln_ckc, _st=in_norm_state):
            if not _st["ready"]:
                with ops.suspend_tape(), ag._no_param_scan():
                    v = _fast_ln_fwd(_zb.value, _w, _b, 1e-5, _ckc)
                _set_val(_xn, v)
                _st["ready"] = True

        def _free_in_norm(_xn=x_norm_in, _st=in_norm_state):
            _safe_dealloc(_xn.value)
            _st["ready"] = False

        _ensure_in_norm_fn = _ensure_in_norm
        h = _hooks(inproj_node)
        h["before_recomp"].append(_ensure_in_norm)
        h["after_recomp"].append(_free_in_norm)

    if do_xw:
        nb = _tensor_nbytes(xw.value)
        with ops.suspend_tape(), ag._no_param_scan():
            ttnn.deallocate(xw.value)
        stats["evicted"] += 1
        stats["saved_bytes"] += nb
        xw_readers = list(_uniq_cons(xw))
        if do_ab or do_cycle_ab:
            xw_readers.append(bmm_node)
        uniq_xw_readers = list({id(n): n for n in xw_readers if n is not None}.values())
        mm_ckc_in = tri_mod.compute_kernel_config
        xw_state = {"ready": False, "remaining": len(uniq_xw_readers)}
        if xw_is_pg:
            p_in_t, g_in_t, g_out_t = inproj_node.parents[1], inproj_node.parents[2], inproj_node.parents[3]
            bank_split = bool(T._TRIMUL_GP_BANK_SPLIT)

            def _ensure_xw(
                _xw=xw, _xn=x_norm_in, _p=p_in_t, _g=g_in_t, _o=g_out_t,
                _bs=bank_split, _ckc=mm_ckc_in, _mc=dram_mc, _st=xw_state, _ein=_ensure_in_norm_fn,
            ):
                if not _st["ready"]:
                    if _ein is not None:
                        _ein()
                    with ops.suspend_tape(), ag._no_param_scan():
                        v = TF.trimul_in_proj_gout_pg(_xn.value, _p.value, _g.value, _o.value, _bs, _ckc, _mc)
                    _set_val(_xw, v)
                    _st["ready"] = True
        else:
            w_gp_t, w_go_t = inproj_node.parents[1], inproj_node.parents[2]

            def _ensure_xw(
                _xw=xw, _xn=x_norm_in, _wg=w_gp_t, _wo=w_go_t,
                _ckc=mm_ckc_in, _mc=dram_mc, _st=xw_state, _ein=_ensure_in_norm_fn,
            ):
                if not _st["ready"]:
                    if _ein is not None:
                        _ein()
                    with ops.suspend_tape(), ag._no_param_scan():
                        v = TF.trimul_in_proj_gout(_xn.value, _wg.value, _wo.value, _ckc, _mc)
                    _set_val(_xw, v)
                    _st["ready"] = True

        def _after_xw(_xw=xw, _st=xw_state):
            _st["remaining"] -= 1
            if _st["remaining"] <= 0:
                _safe_dealloc(_xw.value)
                _st["ready"] = False

        for rn in uniq_xw_readers:
            h = _hooks(rn)
            h["before_decomp"].append(_ensure_xw)
            h["after_decomp"].append(_after_xw)

    # 2. Evict a_chunk + b_chunk -> recompute exact bf16 trimul_gated_move(xw) before bmm.bw
    # Prefer a single pass-shared pair_mask clone (allocated once at pass start) so 10-14
    # compacted TriMuls never scatter tiny 0.5 MB mask_a clones across DRAM; fall back to a
    # deferred per-TriMul clone for standalone callers.
    mask_a_box: list[Any] = [None]
    mask_a_shared: list[bool] = [False]
    if do_ab:
        nb = _tensor_nbytes(a_chunk.value) + _tensor_nbytes(b_chunk.value)
        with ops.suspend_tape(), ag._no_param_scan():
            ttnn.deallocate(a_chunk.value)
            ttnn.deallocate(b_chunk.value)
        stats["evicted"] += 2
        stats["saved_bytes"] += nb
        pa_off, ga_off = T.gp_off("p_a", slice_c), T.gp_off("g_a", slice_c)
        pb_off, gb_off = T.gp_off("p_b", slice_c), T.gp_off("g_b", slice_c)

        def _recomp_ab(
            _a=a_chunk, _b=b_chunk, _xw=xw,
            _pa=pa_off, _ga=ga_off, _pb=pb_off, _gb=gb_off, _sc=slice_c, _mc=dram_mc, _mb=mask_a_box,
        ):
            with ops.suspend_tape(), ag._no_param_scan():
                av = TF.trimul_gated_move(_xw.value, _pa, _ga, _sc, memory_config=_mc, mask=_mb[0])
                bv = TF.trimul_gated_move(_xw.value, _pb, _gb, _sc, memory_config=_mc, mask=None)
            _set_val(_a, av)
            _set_val(_b, bv)

        def _free_ab(_a=a_chunk, _b=b_chunk, _mb=mask_a_box, _sh=mask_a_shared, _sms=shared_mask_state):
            _safe_dealloc(_a.value)
            _safe_dealloc(_b.value)
            if _sh[0]:
                if _sms is not None:
                    _sms["refs"] -= 1
                    if _sms["refs"] <= 0 and _sms["val"] is not None:
                        _safe_dealloc(_sms["val"])
                        _sms["val"] = None
                _mb[0] = None
            elif _mb[0] is not None:
                _safe_dealloc(_mb[0])
                _mb[0] = None

        h = _hooks(bmm_node)
        h["before_recomp"].append(_recomp_ab)
        h["after_recomp"].append(_free_ab)
    elif do_cycle_ab:
        ev_n, ev_b = cycle_compact(shared_mask_state)
        stats["evicted"] += ev_n
        stats["saved_bytes"] += ev_b

    # 3. Evict x_normed + p_out -> recompute x_normed ONCE in out_gate.bw, reuse in out_p.bw
    if do_tail:
        nb = _tensor_nbytes(p_out.value) + _tensor_nbytes(x_normed.value)
        with ops.suspend_tape(), ag._no_param_scan():
            ttnn.deallocate(p_out.value)
            ttnn.deallocate(x_normed.value)
        stats["evicted"] += 2
        stats["saved_bytes"] += nb
        on_w, on_b = out_norm_w, out_norm_b
        op_w, op_b = _raw_w(tri_mod.out_p_weight), _raw_w(tri_mod.p_out_bias)
        mm_ckc = tri_mod.compute_kernel_config
        tail_state = {"xn_ready": False}

        def _ensure_x_normed(_xn=x_normed, _x=x_chunk, _w=on_w, _b=on_b, _mc=dram_mc, _st=tail_state):
            if not _st["xn_ready"]:
                with ops.suspend_tape(), ag._no_param_scan():
                    xnv = TF.trimul_back_ln(_x.value, _w, _b, 1e-5, memory_config=_mc)
                _set_val(_xn, xnv)
                _st["xn_ready"] = True

        def _recomp_out_gate(_p=p_out, _xn=x_normed, _w=op_w, _b=op_b, _ckc=mm_ckc):
            _ensure_x_normed()
            with ops.suspend_tape(), ag._no_param_scan():
                if T._TRIMUL_MM_OUT:
                    pv = ttnn.experimental.minimal_matmul(
                        _xn.value, _w, bias_tensor=_b,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG, dtype=_xn.value.dtype,
                        compute_kernel_config=_ckc,
                    )
                else:
                    pv = T._pair_proj_linear(
                        _xn.value, _w, _ckc, _xn.value.dtype, l1_out=False, bias=_b,
                    )
            _set_val(_p, pv)

        def _free_p_out(_p=p_out):
            _safe_dealloc(_p.value)

        def _free_x_normed(_xn=x_normed, _st=tail_state):
            _safe_dealloc(_xn.value)
            _st["xn_ready"] = False

        hu = _hooks(u_node)
        hu["before_recomp"].append(_recomp_out_gate)
        hu["after_recomp"].append(_free_p_out)

        hp = _hooks(p_out.node)
        hp["before_recomp"].append(_ensure_x_normed)
        hp["after_recomp"].append(_free_x_normed)
    elif do_p_out_only:
        nb = _tensor_nbytes(p_out.value)
        with ops.suspend_tape(), ag._no_param_scan():
            ttnn.deallocate(p_out.value)
        stats["evicted"] += 1
        stats["saved_bytes"] += nb
        op_w, op_b = _raw_w(tri_mod.out_p_weight), _raw_w(tri_mod.p_out_bias)
        mm_ckc = tri_mod.compute_kernel_config

        def _recomp_p_out_only(_p=p_out, _xn=x_normed, _w=op_w, _b=op_b, _ckc=mm_ckc):
            with ops.suspend_tape(), ag._no_param_scan():
                if T._TRIMUL_MM_OUT:
                    pv = ttnn.experimental.minimal_matmul(
                        _xn.value, _w, bias_tensor=_b,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG, dtype=_xn.value.dtype,
                        compute_kernel_config=_ckc,
                    )
                else:
                    pv = T._pair_proj_linear(
                        _xn.value, _w, _ckc, _xn.value.dtype, l1_out=False, bias=_b,
                    )
            _set_val(_p, pv)

        def _free_p_out_only(_p=p_out):
            _safe_dealloc(_p.value)

        hu = _hooks(u_node)
        hu["before_recomp"].append(_recomp_p_out_only)
        hu["after_recomp"].append(_free_p_out_only)

    # 4. Compress x_chunk BEFORE compressing xw when bfp8 compression is requested so the freed
    # region merges cleanly. Pure-bf16 paths skip the expensive x_chunk relocate clone (~85 ms/step).
    if do_comp_x:
        x_readers = list(_uniq_cons(x_chunk))
        if do_tail:
            x_readers.append(u_node)
            x_readers.append(p_out.node)
        _register_bfp8(x_chunk, x_readers)
    elif do_comp_xw and (do_ab or do_cycle_ab) and do_tail and do_in_norm and x_chunk is not None and _is_dram_bf16(x_chunk):
        with ops.suspend_tape(), ag._no_param_scan():
            x_reloc = ttnn.clone(x_chunk.value)
            ttnn.deallocate(x_chunk.value)
        _set_val(x_chunk, x_reloc)

    if do_comp_xw:
        xw_readers = list(_uniq_cons(xw))
        if do_ab or do_cycle_ab:
            xw_readers.append(bmm_node)
        _register_bfp8(xw, xw_readers)

    if do_ab and mask_a_v is not None:
        if shared_mask_state is not None and shared_mask_state.get("val") is not None:
            mask_a_box[0] = shared_mask_state["val"]
            shared_mask_state["refs"] += 1
            mask_a_shared[0] = True
        else:
            with ops.suspend_tape(), ag._no_param_scan():
                mask_a_box[0] = ttnn.clone(mask_a_v)

    # Install composed wrappers on each touched node.
    for h in node_hooks.values():
        node = h["node"]
        orig_fn = node.fn
        bd = tuple(h["before_decomp"])
        br = tuple(h["before_recomp"])
        ar = tuple(h["after_recomp"])
        ad = tuple(h["after_decomp"])

        def _make_wrap(_fn=orig_fn, _bd=bd, _br=br, _ar=ar, _ad=ad):
            def _wrapped(g):
                for f in _bd:
                    f()
                for f in _br:
                    f()
                try:
                    return _fn(g)
                finally:
                    for f in _ar:
                        f()
                    for f in _ad:
                        f()
            return _wrapped

        node.fn = _make_wrap()

    return stats


def compressed_pair_transition(
    pu,
    zb,
    pair_mask_c,
    *,
    eps: float = 1e-5,
    compress_h1: bool = True,
    compress_zn: bool = True,
    recompute_zn: bool = False,
):
    """Taped ``PairUpdate._transition`` with exact bf16 forward, fused ReLU, and compact saves.

    Compared to stock ``_transition`` (~2.01 GB saved at mbs=4: ``zb``, ``zn``, ``pre_relu``,
    ``post_relu`` in bf16):
    - Exact ``bfloat16`` forward with fused ReLU into ``fc1`` (zero forward drift, eliminates
      the ``pre_relu`` tensor and standalone ReLU kernel).
    - Keeps ``zb`` and all ``dX`` / LayerNorm backward paths in exact ``bfloat16`` ``HiFi4``.
    - When ``recompute_zn=True``, drops ``zn`` after ``fc1`` in forward (saving 201 MB/layer at
      mbs=4) and recomputes exact ``bfloat16`` ``zn`` from pinned ``zb`` in backward right before
      ``dW1`` (zero quantization error, zero forward typecast).
    - When ``compress_h1=True``, saves ``h1`` in ``bfloat8_b`` alongside a bit-exact binary ReLU
      mask in ``bfloat4_b`` so small positive ReLU activations never drop out of the backward mask.
    - When ``compress_h1=False``, uses the fused C++ ``relu_bw_fused(..., in_place=True)`` kernel
      (1.98x faster and saves 402 MB peak backward DRAM).
    - Marks ``reads=(0,)`` on the tape node so ``out_v`` (201 MB) is unpinned and freed
      immediately by the surrounding residual add.
    """
    ag = sys.modules["tt_bio.autograd"]
    from .. import ops
    from .. import pair_mm as _pmm
    from ..tenstorrent import CORE_GRID_MAIN, bfp8_fidelity
    from .pair_trans_fused import _minimal_mm, eligible_pair_transition, eligible_relu_bw, relu_bw_fused

    if not ops.taping() or not ag.is_grad_enabled():
        return pu._transition(zb, pair_mask_c)

    zb_t = ag._wrap(zb)
    w_ln = ag._wrap(pu.tr_ln_w)
    b_ln = ag._wrap(pu.tr_ln_b)
    w1 = ag._wrap(pu.tr_w1)
    b1 = ag._wrap(pu.tr_b1)
    w2 = ag._wrap(pu.tr_w2)
    b2 = ag._wrap(pu.tr_b2)
    mask_v = getattr(pair_mask_c, "value", pair_mask_c) if pair_mask_c is not None else None

    ckc = pu.compute_kernel_config
    mm_ckc = pu.mm_ckc
    dtype = pu.dtype
    h_dtype = dtype if compress_h1 else getattr(pu, "tr_hidden_dtype", dtype)
    use_min_mm = eligible_pair_transition(zb_t.value, w1.value, w2.value)
    w1_ckc = bfp8_fidelity(mm_ckc, zb_t.value, w1.value) if use_min_mm else mm_ckc

    with ops.suspend_tape():
        zn_v = _fast_ln_fwd(zb_t.value, w_ln.value, b_ln.value, eps, ckc)
        zn_shape = zn_v.shape
        # Exact forward with fused ReLU (no pre_relu tensor); honors pu.tr_hidden_dtype (e.g. bfp8 under mlp_act).
        if use_min_mm:
            h1_bf16 = _minimal_mm(
                zn_v, w1.value, bias=b1.value, activation="relu", ckc=w1_ckc, dtype=h_dtype,
            )
        else:
            h1_bf16 = _pmm.or_linear(
                ttnn.linear, zn_v, w1.value, bias=b1.value,
                dtype=h_dtype, activation="relu",
                compute_kernel_config=mm_ckc,
            )
        if recompute_zn:
            ttnn.deallocate(zn_v)
            zn_save = None
        elif compress_zn:
            zn_save = ttnn.typecast(zn_v, ttnn.bfloat8_b)
            ttnn.deallocate(zn_v)
        else:
            zn_save = zn_v

        w2_ckc = bfp8_fidelity(mm_ckc, h1_bf16, w2.value)
        if use_min_mm:
            out_v = _minimal_mm(
                h1_bf16, w2.value, bias=b2.value, activation=None, ckc=w2_ckc, dtype=dtype,
            )
        else:
            out_v = _pmm.or_linear(
                ttnn.linear, h1_bf16, w2.value, bias=b2.value,
                dtype=dtype,
                compute_kernel_config=w2_ckc,
                core_grid=CORE_GRID_MAIN,
            )
        if mask_v is not None:
            masked_v = ttnn.multiply(out_v, mask_v)
            ttnn.deallocate(out_v)
            out_v = masked_v

        if compress_h1:
            _rm_bf16 = ttnn.gtz(h1_bf16)
            h1_rmask = ttnn.typecast(_rm_bf16, ttnn.bfloat4_b)
            ttnn.deallocate(_rm_bf16)
            h1_v = ttnn.typecast(h1_bf16, ttnn.bfloat8_b)
            ttnn.deallocate(h1_bf16)
        else:
            h1_rmask = None
            h1_v = h1_bf16

    parents = [zb_t, w_ln, b_ln, w1, b1, w2, b2]
    h1_shape = h1_v.shape
    w1_shape = w1.value.shape
    w2_shape = w2.value.shape
    # Precompute dX matmul configs BEFORE defining make() so the backward closure does NOT
    # pin out_v (201 MB per transition at mbs=4) after the residual add consumes it.
    bwcfg2_dx = ag.bw_matmul_config(out_v, w2.value)
    bwcfg1_dx = ag.bw_matmul_config(out_v, w1.value)

    def make():
        bwcfg2_dw = ag.bw_matmul_config(h1_v, w2.value)
        bwcfg1_dw = ag.bw_matmul_config(zb_t.value if zn_save is None else zn_save, w1.value)
        ln_bw = ag._layer_norm_bw(zb_t, w_ln, b_ln, eps, ag.precise_config(), center=True)

        def bw(g):
            g_cur = g
            own_g = False
            if mask_v is not None:
                g_cur = ttnn.multiply(g, mask_v)
                own_g = True
            elif g.dtype != dtype:
                g_cur = ttnn.typecast(g, dtype)
                own_g = True

            # fc2 backward: out = h1 @ w2 + b2
            if b2.requires_grad:
                b2.add_grad(ag._sum_leading(g if mask_v is None else g_cur, b2.value.shape))
            if w2.requires_grad:
                hf, gf = ag._flat2d(h1_v), ag._flat2d(g_cur)
                w2.add_grad(ag._reduce_to(
                    ag._mmvjp_dw(hf, gf, bwcfg2_dw) or ag._matmul(
                        hf, gf, transpose_a=True,
                        compute_kernel_config=bwcfg2_dw, dtype=ttnn.float32,
                    ),
                    w2_shape,
                ))
            if use_min_mm:
                w2_tr = ttnn.transpose(w2.value, -2, -1)
                dh1 = _minimal_mm(g_cur, w2_tr, ckc=bwcfg2_dx, dtype=dtype)
                ttnn.deallocate(w2_tr)
            else:
                dh1 = ag._reduce_to(
                    ag._via2d(
                        g_cur,
                        lambda v: ag._pair_mm_or(
                            v, w2.value, True,
                            lambda: ag._mmvjp_dx(v, w2.value, bwcfg2_dx) or ag._matmul(
                                v, w2.value, transpose_b=True, compute_kernel_config=bwcfg2_dx,
                            ),
                            bwcfg2_dx,
                        ),
                    ),
                    h1_shape,
                )
            if own_g:
                ttnn.deallocate(g_cur)

            # ReLU backward (+ fused db1 when using C++ relu_bw_fused on exact bf16 h1)
            need_b1 = b1.requires_grad
            b1_done = False
            if h1_rmask is not None:
                ttnn.deallocate(h1_v)
                dh1_m = ttnn.multiply(dh1, h1_rmask)
                ttnn.deallocate(dh1)
                ttnn.deallocate(h1_rmask)
            elif eligible_relu_bw(dh1, h1_v, return_bias_grad=need_b1):
                if need_b1:
                    dh1_m, db1 = relu_bw_fused(dh1, h1_v, return_bias_grad=True, in_place=True)
                    ttnn.deallocate(h1_v)
                    if dh1_m is not dh1:
                        ttnn.deallocate(dh1)
                    b1.add_grad(ag._reduce_to(db1, b1.value.shape))
                    b1_done = True
                else:
                    dh1_m = relu_bw_fused(dh1, h1_v, return_bias_grad=False, in_place=True)
                    ttnn.deallocate(h1_v)
                    if dh1_m is not dh1:
                        ttnn.deallocate(dh1)
            else:
                rm = ttnn.gtz(h1_v)
                ttnn.deallocate(h1_v)
                dh1_m = ttnn.multiply(dh1, rm)
                ttnn.deallocate(dh1)
                ttnn.deallocate(rm)

            # fc1 backward: h1_pre = zn @ w1 + b1
            if need_b1 and not b1_done:
                b1.add_grad(ag._sum_leading(dh1_m, b1.value.shape))
            if w1.requires_grad:
                if zn_save is None:
                    zn_cur = _fast_ln_fwd(zb_t.value, w_ln.value, b_ln.value, eps, ckc)
                else:
                    zn_cur = zn_save
                zf, df = ag._flat2d(zn_cur), ag._flat2d(dh1_m)
                w1.add_grad(ag._reduce_to(
                    ag._mmvjp_dw(zf, df, bwcfg1_dw) or ag._matmul(
                        zf, df, transpose_a=True,
                        compute_kernel_config=bwcfg1_dw, dtype=ttnn.float32,
                    ),
                    w1_shape,
                ))
                ttnn.deallocate(zn_cur)
            elif zn_save is not None:
                ttnn.deallocate(zn_save)

            if use_min_mm:
                w1_tr = ttnn.transpose(w1.value, -2, -1)
                dzn = _minimal_mm(dh1_m, w1_tr, ckc=bwcfg1_dx, dtype=dtype)
                ttnn.deallocate(w1_tr)
                if tuple(int(d) for d in dzn.shape) != tuple(int(d) for d in zn_shape):
                    dzn_r = ttnn.reshape(dzn, list(zn_shape))
                    if dzn_r is not dzn:
                        ttnn.deallocate(dzn)
                    dzn = dzn_r
            else:
                dzn = ag._reduce_to(
                    ag._via2d(
                        dh1_m,
                        lambda v: ag._pair_mm_or(
                            v, w1.value, True,
                            lambda: ag._mmvjp_dx(v, w1.value, bwcfg1_dx) or ag._matmul(
                                v, w1.value, transpose_b=True, compute_kernel_config=bwcfg1_dx,
                            ),
                            bwcfg1_dx,
                        ),
                    ),
                    zn_shape,
                )
            ttnn.deallocate(dh1_m)

            # Exact bf16 LayerNorm backward on pinned zb_t
            ln_bw(dzn)
            ttnn.deallocate(dzn)

        return bw

    return ag._tape(out_v, parents, make, reads=(0,))


def _with_reblock_kernels(fn: Callable[[], Any]):
    """Run ``fn`` with ``reblock_permute*`` taped kernels enabled when ``REBLOCK_TAPED`` is set."""
    from .. import ops
    from .trunk import REBLOCK_TAPED

    prev_k = None
    if REBLOCK_TAPED and ops.taping():
        _tt = sys.modules["tt_bio.taped_ttnn"]
        merged = dict(ops._KERNEL_ENTRIES)
        need = False
        for kn in ("reblock_permute", "reblock_permute_back", "reblock_permute_gated"):
            if kn not in merged and kn in _tt.KERNELS:
                merged[kn] = _tt.KERNELS[kn]
                need = True
        if need:
            prev_k = ops.set_kernel_entries(merged)
    try:
        return fn()
    finally:
        if prev_k is not None:
            ops.set_kernel_entries(prev_k)


def _unpin_ckpt_out(out):
    """Unpin checkpoint output(s): ``ag.checkpoint`` recomputes from inputs, never ``out.value``.

    ``autograd.checkpoint`` tapes with ``reads=None`` which leaves ``out.pinned = True``,
    preventing ``_residual`` from freeing the 201 MB checkpoint output buffer (~3.4 GB leaked
    across a trunk pass at mbs=4). Any downstream op that genuinely reads ``out.value`` in
    backward will re-pin it when taped.
    """
    ag = sys.modules["tt_bio.autograd"]

    if isinstance(out, ag.Tensor):
        out.pinned = False
    elif isinstance(out, (tuple, list)):
        for item in out:
            if isinstance(item, ag.Tensor):
                item.pinned = False
    return out


def _ckpt_seg(fn, *args, nested: bool = False):
    """Run ``fn(*args)`` as a checkpointed segment (nested when inside an outer recompute)."""
    if nested:
        ag = sys.modules["tt_bio.autograd"]
        return _unpin_ckpt_out(ag.checkpoint(fn, *args, params=ag._ALL_PARAMS, _nested=True))
    from .. import ops
    return _unpin_ckpt_out(ops.checkpoint_segment(fn, *args))


def run_pair_update_plan(
    pu,
    s,
    z,
    zb,
    *,
    mask,
    pair_mask,
    pair_mask_c,
    pu_idx: int,
    n_pu: int,
    plan: PairCkptPlan,
    xs=None,
    nested: bool = False,
    shared_mask_state: dict[str, Any] | None = None,
):
    """Execute one ``PairUpdate`` with sublayer-level checkpointing and selective un-checkpointing.

    Reverse-order scheduling: the *last* ``plan.trans_live`` transitions and *last*
    ``plan.tri_live`` triangle multiplications stay live on the tape, so backward frees their
    saved activations *before* earlier checkpointed sublayers recompute.
    """
    ag = sys.modules["tt_bio.autograd"]
    from .. import ops
    from ..tenstorrent import lever
    from . import trunk as _tr
    from .trunk import EPS, _as, _per_design, _residual
    ttnn = _tr.ttnn

    if not plan.split_pu:
        # Legacy monolithic checkpoint (unless completely un-checkpointed).
        if plan.write_live and plan.trans_live >= n_pu and plan.tri_live >= 2 * n_pu:
            z_next, zb_next = pu.run(s, z, mask, pair_mask, pair_mask_c, pb=None, xs=xs)
            if zb is not None and zb is not z:
                ttnn.deallocate(zb)
            ttnn.deallocate(z)
            return z_next, zb_next

        if zb is not None and zb is not z:
            ttnn.deallocate(zb)

        def _run_pu(s_in, z_in, *, _pu=pu):
            z_next, zb_next = _pu.run(s_in, z_in, mask, pair_mask, pair_mask_c, pb=None, xs=None)
            if zb_next is not z_next:
                ttnn.deallocate(zb_next)
            return z_next

        z_next = ops.checkpoint_segment(_run_pu, s, z)
        ttnn.deallocate(z)
        return z_next, None

    # Sublayer-split PairUpdate: residual adds run on fp32 z (zero saved tensors!), while
    # checkpointed sublayers pin only bf16 zb (half size) and recompute one sublayer at a time.
    z_orig = z
    rd = z.dtype if pu.residual_dtype == ttnn.bfloat8_b else pu.residual_dtype
    own_xs = xs is None
    if own_xs:
        xs = _as(s, pu.dtype)

    if zb is not None and zb is not z:
        ttnn.deallocate(zb)
        zb = None

    # 1. Hadamard outer write (reads only xs [B, N, 768] ~ 1.5 MB!)
    both_opm = None
    if plan.write_live:
        from . import pair_opm_fused as _popm
        if _popm.can_fuse(z, rd, pu.dtype, pu.pair_write, mask, taping=ops.taping()):
            both_opm = _popm.pair_opm_residual(z, *pu._factors(xs, mask), mode=pu.pair_write)
    if both_opm is not None:
        z_next, zb = both_opm
    else:
        if plan.write_live:
            write_u, write_masked = pu._write(xs, mask)
        else:
            write_masked = pu.pair_write == "hadamard"

            def _run_write(x_in, *, _pu=pu):
                u_, _ = _pu._write(x_in, mask)
                return u_

            write_u = _ckpt_seg(_run_write, xs, nested=nested)

        z_next, zb = _residual(z, write_u, rd, None if write_masked else pair_mask_c, low=pu.dtype)
    if not nested or z is not z_orig:
        ttnn.deallocate(z)
    z = z_next
    if own_xs and xs is not s:
        ttnn.deallocate(xs)

    whole = int(z.shape[0]) == 1 or lever("pair_batch")
    run_tri = (lambda t, h: t(h, pair_mask)) if whole else (lambda t, h: _per_design(t, h, pair_mask))

    total_tris = 2 * n_pu
    tri_out_idx = 2 * pu_idx
    tri_in_idx = 2 * pu_idx + 1
    tri_out_live = tri_out_idx >= (total_tris - plan.tri_live)
    tri_in_live = tri_in_idx >= (total_tris - plan.tri_live)
    trans_live = pu_idx >= (n_pu - plan.trans_live)

    # 2 & 3. Triangle multiplications (outgoing, then incoming)
    tri_min_bytes = max(1, int(z.shape[0])) * (plan.tri_compress_min_mb << 20) // 4

    def _exec_tris():
        nonlocal z, zb
        for tri_idx, tri_mod, is_live in (
            (tri_out_idx, pu.tri_out, tri_out_live),
            (tri_in_idx, pu.tri_in, tri_in_live),
        ):
            if is_live:
                u = run_tri(tri_mod, zb)
                ag.release_dead([u], [zb])
                is_raw = plan.tri_raw_live > 0 and tri_idx >= (total_tris - plan.tri_raw_live)
                is_tier1 = (
                    not is_raw
                    and plan.tri_xw_live > 0
                    and tri_idx >= (total_tris - plan.tri_raw_live - plan.tri_xw_live)
                )
                if plan.compact_tri and not is_raw:
                    tier1_mask = (
                        (plan.tri_evict_mask & 7)
                        if plan.tri_tier1_evict_mask is None
                        else plan.tri_tier1_evict_mask
                    )
                    compact_trimul_tape(
                        u,
                        zb,
                        tri_mod,
                        pair_mask,
                        evict_mask=tier1_mask if is_tier1 else plan.tri_evict_mask,
                        compress_xw=False if is_tier1 else plan.compress_tri_xw,
                        compress_x=False if is_tier1 else plan.compress_tri_x,
                        shared_mask_state=shared_mask_state,
                    )
                elif plan.compress_tri and not is_raw:
                    compress_tape_subgraph(
                        [u],
                        [zb],
                        min_bytes=tri_min_bytes,
                        skip_ln_inputs=plan.tri_compress_skip_ln,
                    )
            else:
                def _run_t(h, *, _tm=tri_mod):
                    return run_tri(_tm, h)

                u = _ckpt_seg(_run_t, zb, nested=nested)
            if zb is not z:
                ttnn.deallocate(zb)
            z_new, zb_new = _residual(z, u, rd, pair_mask_c, low=pu.dtype)
            ttnn.deallocate(z)
            z, zb = z_new, zb_new

    _with_reblock_kernels(_exec_tris)

    # 4. PairTransition (keep last PU's h1 in bf16 when compressed for >=0.999 grad cosine)
    if trans_live:
        if plan.compress_trans or plan.recompute_zn:
            rzn_i = plan.recompute_zn and pu_idx < (n_pu - plan.trans_keep_zn)
            u_tr = compressed_pair_transition(
                pu, zb, pair_mask_c, eps=EPS,
                compress_h1=(plan.compress_trans and pu_idx < n_pu - 1),
                compress_zn=(plan.compress_trans and not rzn_i),
                recompute_zn=rzn_i,
            )
        else:
            from . import pair_transition as _pt
            if _pt.eligible(zb, pu.tr_w1, pu.tr_w2):
                u_tr = pu._transition(zb, pair_mask_c)
            else:
                u_tr = compressed_pair_transition(
                    pu, zb, pair_mask_c, eps=EPS,
                    compress_h1=False,
                    compress_zn=False,
                    recompute_zn=False,
                )
    else:
        def _run_tr(h, *, _pu=pu):
            return _pu._transition(h, pair_mask_c)

        u_tr = _ckpt_seg(_run_tr, zb, nested=nested)

    if zb is not z:
        ttnn.deallocate(zb)
    z_new, zb_new = _residual(z, u_tr, rd, None, low=pu.dtype)
    ttnn.deallocate(z)
    return z_new, zb_new


def run_pass_pair_plan(
    trunk,
    s,
    z,
    cond,
    cn,
    masks,
    zb,
    plan: PairCkptPlan,
):
    """Execute ``Trunk.run_pass`` under a ``PairCkptPlan``."""
    from .. import ops
    from . import trunk as _tr
    from .trunk import BIAS_Z8, CARRY_LOW, _as
    ttnn = _tr.ttnn

    if _LOW_WATERMARK:
        plan = PairCkptPlan(
            pair_full_groups=len(trunk.bias_groups),
            split_pu=False,
            biases_live=False,
            write_live=False,
            trans_live=0,
            tri_live=0,
            compress_trans=plan.compress_trans,
            compress_tri=False,
            split_full_groups=int(z.shape[0]) >= 6,
        )
    else:
        if (
            plan.bmm_bfp8_tri_evict_mask is not None
            or plan.bmm_bfp8_tri_tier1_evict_mask is not None
            or plan.bmm_bfp8_tri_raw_live is not None
            or plan.bmm_bfp8_tri_xw_live is not None
            or plan.bmm_bfp8_trans_keep_zn is not None
        ):
            from . import pair_precision as _pp

            pol = _pp.active_policy()
            has_bfp8_bmm = pol is not None and pol.trimul_bmm in (
                "bfp8_hifi2", "bfp8_dc_hifi2", "bfp8_hybrid", "bfp8_lofi",
            )
            if has_bfp8_bmm:
                plan = replace(
                    plan,
                    tri_evict_mask=(
                        plan.bmm_bfp8_tri_evict_mask
                        if plan.bmm_bfp8_tri_evict_mask is not None
                        else plan.tri_evict_mask
                    ),
                    tri_tier1_evict_mask=(
                        plan.bmm_bfp8_tri_tier1_evict_mask
                        if plan.bmm_bfp8_tri_tier1_evict_mask is not None
                        else plan.tri_tier1_evict_mask
                    ),
                    tri_raw_live=(
                        plan.bmm_bfp8_tri_raw_live
                        if plan.bmm_bfp8_tri_raw_live is not None
                        else plan.tri_raw_live
                    ),
                    tri_xw_live=(
                        plan.bmm_bfp8_tri_xw_live
                        if plan.bmm_bfp8_tri_xw_live is not None
                        else plan.tri_xw_live
                    ),
                    trans_keep_zn=(
                        plan.bmm_bfp8_trans_keep_zn
                        if plan.bmm_bfp8_trans_keep_zn is not None
                        else plan.trans_keep_zn
                    ),
                )
        if (
            plan.mlp_act_tri_live is not None
            or plan.mlp_act_tri_raw_live is not None
            or plan.mlp_act_tri_xw_live is not None
            or plan.mlp_act_compress_tri_xw is not None
            or plan.mlp_act_compress_tri_x is not None
        ):
            pu_vals = trunk.pair_updates.values() if isinstance(trunk.pair_updates, dict) else trunk.pair_updates
            has_bfp8_mlp = any(
                getattr(pu, "tr_hidden_dtype", None) == ttnn.bfloat8_b
                for pu in pu_vals
                if pu is not None
            )
            if has_bfp8_mlp:
                plan = replace(
                    plan,
                    tri_live=plan.mlp_act_tri_live if plan.mlp_act_tri_live is not None else plan.tri_live,
                    tri_raw_live=(
                        plan.mlp_act_tri_raw_live
                        if plan.mlp_act_tri_raw_live is not None
                        else plan.tri_raw_live
                    ),
                    tri_xw_live=(
                        plan.mlp_act_tri_xw_live
                        if plan.mlp_act_tri_xw_live is not None
                        else plan.tri_xw_live
                    ),
                    compress_tri_xw=(
                        plan.mlp_act_compress_tri_xw
                        if plan.mlp_act_compress_tri_xw is not None
                        else plan.compress_tri_xw
                    ),
                    compress_tri_x=(
                        plan.mlp_act_compress_tri_x
                        if plan.mlp_act_compress_tri_x is not None
                        else plan.compress_tri_x
                    ),
                )

    _nested_pu_plan = PairCkptPlan(
        split_pu=True,
        biases_live=False,
        write_live=False,
        trans_live=0,
        tri_live=0,
        compress_trans=False,
        compress_tri=False,
    )

    mask, bias_mask, pair_mask, pair_mask_c, res_mask, _res_pair_mask_c = masks
    n_pu = len(trunk.pair_updates)
    pu_order = sorted(trunk.pair_updates.keys())
    pu_index_of = {bi: idx for idx, bi in enumerate(pu_order)}

    ms_shared = None if (bias_mask is None or not plan.biases_live) else ttnn.multiply(bias_mask, trunk.head_dim ** 0.5)
    shared_mask_state: dict[str, Any] | None = None
    if plan.compact_tri and pair_mask is not None and ops.taping():
        _ag = sys.modules["tt_bio.autograd"]
        from .. import trimul_fused as _TF
        if _ag.is_grad_enabled() and _TF.FUSED_MASK:
            pm_v = getattr(pair_mask, "value", pair_mask)
            try:
                is_3d = len(pm_v.shape) == 3
            except Exception:
                is_3d = False
            if is_3d:
                with ops.suspend_tape(), _ag._no_param_scan():
                    shared_mask_state = {"val": ttnn.clone(pm_v), "refs": 0}
    try:
        for k, g in enumerate(trunk.bias_groups):
            pu = trunk.pair_updates.get(g[-1])
            if k < plan.pair_full_groups:
                if zb is not None and zb is not z:
                    ttnn.deallocate(zb)
                    zb = None

                def _run_group(s_in, z_in, cond_in, cn_in, *, _k=k, _g=g, _pu=pu):
                    ms_ = None if bias_mask is None else ttnn.multiply(bias_mask, trunk.head_dim ** 0.5)
                    zb_ = z_in if (BIAS_Z8 and z_in.dtype == ttnn.bfloat8_b and trunk._bias_fused(_k, z_in, ms_)) else _as(z_in, trunk.dtype)
                    biases_ = trunk._group_biases(_k, zb_, ms_)
                    s_cur, low_ = s_in, None
                    for j_idx, bi in enumerate(_g):
                        bias_ = biases_.pop(0)
                        carry_ = CARRY_LOW and (j_idx + 1 < len(_g) or _pu is not None)
                        s_next = trunk.blocks[bi](
                            s_cur, zb_, cond_in, mask, bias_mask, res_mask,
                            cn=cn_in, bias=bias_, low=low_, carry=carry_,
                        )
                        s_next, low_ = s_next if carry_ else (s_next, None)
                        ttnn.deallocate(bias_)
                        if s_cur is not s_in:
                            ttnn.deallocate(s_cur)
                        s_cur = s_next
                    if _pu is not None:
                        _ag = sys.modules["tt_bio.autograd"]
                        if plan.split_full_groups and ops.taping() and _ag.is_grad_enabled():
                            z_next, zb_next = run_pair_update_plan(
                                _pu, s_cur, z_in, None,
                                mask=mask, pair_mask=pair_mask, pair_mask_c=pair_mask_c,
                                pu_idx=pu_index_of[_g[-1]], n_pu=n_pu,
                                plan=_nested_pu_plan, xs=low_, nested=True,
                            )
                        else:
                            z_next, zb_next = _pu.run(s_cur, z_in, mask, pair_mask, pair_mask_c, pb=None, xs=low_)
                        if zb_next is not z_next:
                            ttnn.deallocate(zb_next)
                        if zb_ is not z_in:
                            ttnn.deallocate(zb_)
                        if low_ is not None:
                            ttnn.deallocate(low_)
                        if ms_ is not None:
                            ttnn.deallocate(ms_)
                        return s_cur, z_next
                    if zb_ is not z_in:
                        ttnn.deallocate(zb_)
                    if low_ is not None:
                        ttnn.deallocate(low_)
                    if ms_ is not None:
                        ttnn.deallocate(ms_)
                    return s_cur

                out_g = _ckpt_seg(_run_group, s, z, cond, cn)
                ttnn.deallocate(s)
                if pu is not None:
                    ttnn.deallocate(z)
                    s, z = out_g
                else:
                    s = out_g
            else:
                # Ensure bf16 pair copy zb exists for _group_biases (avoids pinning fp32 z!).
                if zb is None:
                    direct_ = BIAS_Z8 and z.dtype == ttnn.bfloat8_b and trunk._bias_fused(k, z, ms_shared)
                    zb = z if direct_ else _as(z, trunk.dtype)

                if plan.biases_live:
                    biases_ = trunk._group_biases(k, zb, ms_shared)
                else:
                    def _run_biases(zb_in, *, _k=k):
                        ms_ = None if bias_mask is None else ttnn.multiply(bias_mask, trunk.head_dim ** 0.5)
                        bs_ = trunk._group_biases(_k, zb_in, ms_)
                        if ms_ is not None:
                            ttnn.deallocate(ms_)
                        return tuple(bs_) if len(bs_) > 1 else bs_[0]

                    b_out = _ckpt_seg(_run_biases, zb)
                    biases_ = list(b_out) if len(g) > 1 else [b_out]

                low_ = None
                for j_idx, bi in enumerate(g):
                    bias_ = biases_.pop(0)
                    carry_ = CARRY_LOW and (j_idx + 1 < len(g) or (pu is not None and plan.split_pu))
                    s_next = trunk.blocks[bi](
                        s, None, cond, mask, bias_mask, res_mask,
                        cn=cn, bias=bias_, low=low_, carry=carry_,
                    )
                    s_next, low_ = s_next if carry_ else (s_next, None)
                    if bias_ is not None:
                        ttnn.deallocate(bias_)
                    ttnn.deallocate(s)
                    s = s_next

                if pu is not None:
                    z, zb = run_pair_update_plan(
                        pu, s, z, zb,
                        mask=mask, pair_mask=pair_mask, pair_mask_c=pair_mask_c,
                        pu_idx=pu_index_of[g[-1]], n_pu=n_pu,
                        plan=plan, xs=low_,
                        shared_mask_state=shared_mask_state,
                    )
                    if low_ is not None:
                        ttnn.deallocate(low_)
                else:
                    if low_ is not None:
                        ttnn.deallocate(low_)
                    if zb is not None and zb is not z:
                        ttnn.deallocate(zb)
                        zb = None
            trunk._ran = (trunk._ran[0], trunk._ran[1] + len(g))
    finally:
        if shared_mask_state is not None and shared_mask_state["val"] is not None and shared_mask_state["refs"] <= 0:
            try:
                ttnn.deallocate(shared_mask_state["val"])
            except Exception:
                pass
            shared_mask_state["val"] = None
        if ms_shared is not None:
            ttnn.deallocate(ms_shared)
        if zb is not None and zb is not z:
            ttnn.deallocate(zb)
    ttnn.deallocate(cn)
    trunk._ran = (trunk._ran[0] + 1, trunk._ran[1])
    return s, z
