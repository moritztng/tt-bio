"""SPMD MeshDevice data-parallel orchestration for device-resident RFD4 training (D89 / D99).

Provides:
  * Exact B200 ``final-mat-nocg`` ``n_recycle`` depth-sequence loading (:func:`load_depths_jsonl`)
    and G4 whole-Galaxy per-dollar metrics (:func:`compute_spmd_g4_metrics`).
  * Per-rank batch selection & heterogeneous per-rank exploration winner gathering
    (:func:`select_rank_batches`, :func:`gather_winner_batches`).
  * :class:`SPMDZero1Step`: runs the Axis-0 K-sharded Muon ZeRO-1 Sandwich
    (``RS_2D -> AG_ax1 -> 1/rm Muon NS -> AG_ax0``) alongside ``DeviceCCLReducer`` for the
    remaining non-sharded parameters, keeping full replicated ``opt.master`` bit-identical across
    every chip in the Galaxy mesh.

Zero ``ttnn`` import at module load (preserves ``tests/test_training_opt_in.py``).
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Collection, Dict, List, Mapping, Optional, Sequence, Tuple

from .ccl import (
    DEFAULT_FULL_MESH,
    DeviceCCLReducer,
    SPMDMuonPlan,
    SPMDMuonSharder,
    plan_spmd_muon_shards,
    split_width_groups_for_xhost,
)
from .mesh_dp import (
    assert_mesh_consensus,
    copy_host_sharded_rm,
    finish_sharded_rm,
    mesh_shape,
    mesh_world,
    prepare_sharded_rm,
    put_replicated,
    put_sharded,
    put_sharded_2d,
    read_axis0_shards,
    read_axis0_vectors,
    read_rep0,
    read_sharded_rm,
    stack_batches,
)

B200_REF_EX_S_PER_GPU = 5.2440
DGX_B200_GPUS = 8
DGX_B200_USD = 562_154.0
BH_GALAXY_CHIPS = 32
BH_GALAXY_USD = 160_000.0

__all__ = [
    "B200_REF_EX_S_PER_GPU",
    "DGX_B200_GPUS",
    "DGX_B200_USD",
    "BH_GALAXY_CHIPS",
    "BH_GALAXY_USD",
    "parse_mesh_arg",
    "load_depths_jsonl",
    "select_rank_batches",
    "take_example",
    "gather_winner_batches",
    "compute_spmd_g4_metrics",
    "master_consensus_digest",
    "SPMDZero1Step",
]


def parse_mesh_arg(spec: str) -> Tuple[int, int]:
    """Parse ``'8x4'``, ``'4x4'``, ``'2x4'``, ``'1x4'``, or ``'1x1'`` into ``(rm, cm)``."""
    parts = spec.lower().strip().split("x")
    if len(parts) != 2:
        raise ValueError(f"mesh spec must be 'RxC' (e.g. '8x4'), got {spec!r}")
    rm, cm = int(parts[0]), int(parts[1])
    if rm <= 0 or cm <= 0:
        raise ValueError(f"mesh dimensions must be positive, got {(rm, cm)}")
    return (rm, cm)


def load_depths_jsonl(path: str | Path) -> List[int]:
    """Load per-step ``n_recycle`` depth sequence from a B200/TT ``steps.jsonl`` file."""
    p = Path(path)
    depths: List[int] = []
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if "n_recycle" in row:
                depths.append(int(row["n_recycle"]))
            elif "depth" in row:
                depths.append(int(row["depth"]))
            else:
                raise ValueError(f"row in {p} missing 'n_recycle'/'depth': {list(row)}")
    if not depths:
        raise ValueError(f"no depth entries found in {p}")
    return depths


WINNER_SMALL_KEYS = frozenset({
    "padding_mask",
    "is_in_context_conditioning",
    "supports_local_latent",
    "is_resolved_mask",
    "loss_weight",
    "x_1",
    "x_t",
    "t",
    "residue_type",
    "condition_sequence_1_residue",
    "tetrahedral_vertices",
    "insertion_source_idx",
    "condition_cath-label_1_residue",
    "condition_secondary-structure_1_residue",
    "token_type",
    "charge",
    "element",
    "cond",
})


def take_example(
    batch: Mapping[str, Any],
    idx: int,
    *,
    keys: Optional[Collection[str]] = None,
) -> dict:
    """Slice candidate ``idx`` (preserving leading dim 1) from a single-rank ``[K, ...]`` batch."""
    import torch

    out: dict[str, Any] = {}
    for k, v in batch.items():
        if keys is not None and k not in keys:
            continue
        if isinstance(v, Mapping):
            out[k] = take_example(v, idx)
        elif torch.is_tensor(v):
            out[k] = v[idx:idx + 1]
        else:
            out[k] = v
    return out


def select_rank_batches(
    batch_pool: Sequence[Mapping[str, Any]],
    step_idx: int,
    world: int,
    *,
    stack: bool = True,
) -> Tuple[List[int], List[Mapping[str, Any]], Optional[dict]]:
    """Select ``world`` batches for ``step_idx`` using the canonical ``(step*world + r) % len`` order."""
    if not batch_pool:
        raise ValueError("batch_pool must be non-empty")
    if world <= 0:
        raise ValueError(f"world must be > 0, got {world}")
    m = len(batch_pool)
    indices = [(step_idx * world + r) % m for r in range(world)]
    per_rank = [batch_pool[i] for i in indices]
    if not stack:
        return indices, per_rank, None
    stacked = per_rank[0] if world == 1 else stack_batches(per_rank)
    return indices, per_rank, stacked


def gather_winner_batches(
    per_rank_batches: Sequence[Mapping[str, Any]],
    win_indices: Sequence[int],
    *,
    keys: Optional[Collection[str]] = None,
) -> Tuple[List[dict], dict]:
    """Slice each rank's chosen exploration winner and stack into ``[world, ...]``."""
    if len(per_rank_batches) != len(win_indices):
        raise ValueError(
            f"per_rank_batches ({len(per_rank_batches)}) != win_indices ({len(win_indices)})"
        )
    per_rank_w = [take_example(bt, int(w), keys=keys) for bt, w in zip(per_rank_batches, win_indices)]
    stacked = per_rank_w[0] if len(per_rank_w) == 1 else stack_batches(per_rank_w)
    return per_rank_w, stacked


def compute_spmd_g4_metrics(
    step_times_s: Sequence[float],
    depths: Sequence[int],
    world: int,
    *,
    warmup: int = 5,
    serial_accum: int = 1,
    micro_bs: int = 1,
    single_chip_step_s: Optional[float] = None,
    b200_ex_s_per_gpu: float = B200_REF_EX_S_PER_GPU,
    dgx_b200_gpus: int = DGX_B200_GPUS,
    dgx_b200_usd: float = DGX_B200_USD,
    bh_galaxy_chips: int = BH_GALAXY_CHIPS,
    bh_galaxy_usd: float = BH_GALAXY_USD,
) -> dict:
    """Compute exact G4 throughput, per-$ ratio vs DGX B200, and DP scaling efficiency."""
    if len(step_times_s) <= warmup:
        raise ValueError(f"need > {warmup} steps, got {len(step_times_s)}")
    timed_s = [float(x) for x in step_times_s[warmup:]]
    timed_d = [int(d) for d in depths[warmup:len(step_times_s)]]
    n = len(timed_s)
    total_s = sum(timed_s)
    mean_s = total_s / n
    sorted_s = sorted(timed_s)
    med_s = sorted_s[n // 2] if (n % 2 == 1) else 0.5 * (sorted_s[n // 2 - 1] + sorted_s[n // 2])
    mean_depth = sum(timed_d) / len(timed_d) if timed_d else float("nan")

    # Throughput in examples/s across all ``world`` chips (micro_bs * serial_accum examples/chip/step).
    ex_per_chip_step = float(int(serial_accum) * int(micro_bs))
    ex_s_total = float(world) * ex_per_chip_step / mean_s
    ex_s_per_chip = ex_per_chip_step / mean_s
    # Per-chip $ basis: bh_galaxy_usd / bh_galaxy_chips; whole Galaxy at world=32 is identical.
    bh_usd_for_world = bh_galaxy_usd * (float(world) / float(bh_galaxy_chips))
    b200_ex_s_dgx = float(dgx_b200_gpus) * float(b200_ex_s_per_gpu)
    ratio_per_dollar = (ex_s_total / bh_usd_for_world) / (b200_ex_s_dgx / float(dgx_b200_usd))

    out = {
        "world": int(world),
        "n_timed": n,
        "warmup": int(warmup),
        "mean_depth": mean_depth,
        "mean_step_s": mean_s,
        "median_step_s": med_s,
        "min_step_s": min(timed_s),
        "max_step_s": max(timed_s),
        "ex_s_total": ex_s_total,
        "ex_s_per_chip": ex_s_per_chip,
        "ratio_per_dollar_vs_b200": ratio_per_dollar,
        "clears_g4_1p50x": ratio_per_dollar >= 1.50,
    }
    if single_chip_step_s is not None and single_chip_step_s > 0.0:
        out["single_chip_step_s"] = float(single_chip_step_s)
        out["dp_efficiency"] = float(single_chip_step_s) / mean_s
    return out


def master_consensus_digest(
    masters: Mapping[str, object],
    device,
    *,
    check_names: Optional[Collection[str]] = None,
) -> Tuple[str, int]:
    """Verify bit-identical consensus across all mesh ranks for ``check_names`` (or all) masters.

    Returns ``(combined_sha256_16, n_checked)``. Raises ``AssertionError`` if any chip diverges.
    """
    names = sorted(masters) if check_names is None else sorted(nm for nm in check_names if nm in masters)
    h = hashlib.sha256()
    for nm in names:
        d = assert_mesh_consensus(masters[nm], device, name=nm)
        h.update(nm.encode("utf-8"))
        h.update(d.encode("ascii"))
    return h.hexdigest()[:16], len(names)


class SPMDZero1Step:
    """Orchestrates Axis-0 K-sharded Muon ZeRO-1 + ``DeviceCCLReducer`` with ``DeviceOptimizer``.

    When ``use_zero1_muon=True`` and ``mesh_shape[0] > 1`` (e.g. ``8x4``, ``4x4``, ``2x4``):
      * The 10 large tile-aligned RFD4 Muon buckets (265 matrices, 99.66% of Muon FLOPs) keep
        their master shard, momentum buffer, and EMA shadow sharded ``1/rm`` along mesh axis 0
        via :class:`SPMDMuonSharder` (``RS_2D -> AG_ax1 -> 1/rm Muon NS -> AG_ax0``).
      * All remaining parameters (AdamW + tiny Muon buckets) reduce through :class:`DeviceCCLReducer`
        and step identically via ``base_opt`` (constructed with ``shard_mask = non_sharded_names``).
      * ``self.master`` always holds the complete, bit-identical replicated master dict on every
        chip after every step, so ``DeviceFolds.refold()`` and ``assert_mesh_consensus`` work
        unchanged.

    When ``use_zero1_muon=False`` or ``mesh_shape[0] == 1`` (e.g. ``1x4``):
      * Runs ``base_opt.step(dev_grads, reduce_fn=self.reducer, ...)`` directly with zero sharding.
    """

    def __init__(
        self,
        base_opt,
        initial_weights: Mapping[str, object],
        device,
        *,
        full_shape: Tuple[int, int] = DEFAULT_FULL_MESH,
        replicated_names: Collection[str] = (),
        use_zero1_muon: bool = True,
        num_links: int = 2,
        ag_ring: bool = True,
        force_linear: bool = False,
        scale: float = 1.0,
        ccl_dtype: Optional[str] = None,
    ) -> None:
        import os as _os

        self.base_opt = base_opt
        self.device = device
        self.mshape = mesh_shape(device)
        self.world = mesh_world(device)
        self.full_shape = tuple(int(v) for v in full_shape)
        self.replicated_names = frozenset(replicated_names)
        self.use_zero1_muon = bool(use_zero1_muon and self.mshape[0] > 1 and base_opt.muon is not None)
        _cd = (
            ccl_dtype
            if ccl_dtype is not None
            else _os.environ.get("TT_BIO_CCL_DTYPE", "exact_fp32")
        )
        _cd = str(_cd).strip().lower()
        if _cd not in ("exact_fp32", "native_fp32", "bf16"):
            raise ValueError(f"ccl_dtype must be 'exact_fp32', 'native_fp32', or 'bf16', got {_cd!r}")
        self.ccl_dtype: str = _cd
        self._ag_kw: Dict[str, int] = {
            "chunks_per_sync": 40,
            "num_workers_per_link": 4,
            "num_buffers_per_channel": 4,
        }

        self.muon_plan: Optional[SPMDMuonPlan] = None
        self.muon_sharder: Optional[SPMDMuonSharder] = None
        self.sh_master: Dict[Tuple[int, int], object] = {}
        self.sh_mom: Dict[Tuple[int, int], object] = {}
        self.sh_ema: Dict[Tuple[int, int], object] = {}
        self._state_epoch: int = 0
        self._mask_cache: Dict[tuple, Tuple[object, object]] = {}
        self._gnorm_sh_buf: Optional[object] = None
        self._gnorm_rem_bufs: Dict[tuple, object] = {}
        self._gnorm_pack_bufs: Dict[tuple, object] = {}
        self._sh_grad_bufs: Dict[Tuple[int, int], object] = {}
        self._rem_grad_bufs: Dict[int, object] = {}
        self._unified_muon_meta: Optional[dict] = None

        if self.use_zero1_muon:
            self.muon_plan = plan_spmd_muon_shards(
                base_opt.shapes, base_opt.muon_names - self.replicated_names, self.mshape
            )
            if not self.muon_plan.sharded_names:
                self.use_zero1_muon = False

        if self.use_zero1_muon:
            assert self.muon_plan is not None
            self.muon_sharder = SPMDMuonSharder(
                self.muon_plan,
                full_shape=self.full_shape,
                num_links=num_links,
                ag_ring=ag_ring,
                force_linear=force_linear,
                scale=scale,
            )
            self.sh_master = self.muon_sharder.shard_initial_masters(initial_weights, device)
            # Detach sharded Muon buckets from base_opt so DRAM is not duplicated (~1.3 GB/chip
            # saved) and base_opt.host_master() / master_digest() / ema.update() never read stale
            # unsharded buckets.
            import ttnn

            sh_names = self.muon_plan.sharded_names
            kept_muon = []
            for bk in base_opt._muon_buckets:
                if all(nm in sh_names for nm in bk.names):
                    for attr in ("master_b", "state1_b", "state2_b", "ema_b", "_zero1"):
                        t = getattr(bk, attr, None)
                        if t is not None and t.is_allocated():
                            ttnn.deallocate(t)
                        setattr(bk, attr, None)
                else:
                    kept_muon.append(bk)
            base_opt._muon_buckets = kept_muon
            base_opt._all_buckets = base_opt._muon_buckets + base_opt._adam_buckets
            if base_opt.ema is not None and getattr(base_opt.ema, "_buckets", None) is not None:
                base_opt.ema._buckets = base_opt._all_buckets
            self._ensure_persistent_state()
            # Remaining non-sharded params reduce via DeviceCCLReducer (skipping sharded Muon + host glue).
            self.reducer = DeviceCCLReducer(
                self.mshape,
                full_shape=self.full_shape,
                num_links=num_links,
                ag_ring=ag_ring,
                force_linear=force_linear,
                scale=scale,
                replicated_names=self.replicated_names | self.muon_plan.sharded_names,
            )
        else:
            self.reducer = DeviceCCLReducer(
                self.mshape,
                full_shape=self.full_shape,
                num_links=num_links,
                ag_ring=ag_ring,
                force_linear=force_linear,
                scale=scale,
                replicated_names=self.replicated_names,
            )

    @property
    def master(self) -> Dict[str, object]:
        return self.base_opt.master

    @property
    def muon_names(self) -> frozenset[str]:
        return self.base_opt.muon_names

    def sharded_names(self) -> frozenset[str]:
        if self.use_zero1_muon and self.muon_plan is not None:
            return self.muon_plan.sharded_names
        return frozenset()

    def _ensure_persistent_state(self) -> None:
        """Pre-allocate persistent optimizer/EMA buffers in low DRAM before any MeshTrace capture.

        Keeping ``sh_mom``, ``sh_ema``, and non-sharded ``state1_b``/``state2_b``/``ema_b``
        allocated before ``TraceScratch`` opens its hole (and updating them strictly in-place)
        guarantees no persistent optimizer state lands in post-capture DRAM addresses.
        """
        import ttnn
        from .device_optim import _clone_exact_f32

        opt = self.base_opt
        has_ema = opt.ema is not None
        can_alloc = hasattr(ttnn, "allocate_tensor_on_device") and hasattr(ttnn, "DRAM_MEMORY_CONFIG")
        if self.use_zero1_muon and self.muon_plan is not None:
            for wg in self.muon_plan.width_groups:
                for slot in wg.buckets:
                    shp = slot.shape
                    m_sh = self.sh_master[shp]
                    if shp not in self.sh_mom or not self.sh_mom[shp].is_allocated():
                        self.sh_mom[shp] = ttnn.multiply(m_sh, 0.0)
                    if has_ema and (shp not in self.sh_ema or not self.sh_ema[shp].is_allocated()):
                        self.sh_ema[shp] = _clone_exact_f32(m_sh)
                    if can_alloc and (
                        shp not in self._sh_grad_bufs or not self._sh_grad_bufs[shp].is_allocated()
                    ):
                        self._sh_grad_bufs[shp] = ttnn.allocate_tensor_on_device(
                            ttnn.Shape([slot.k_shard, slot.m, slot.cols]),
                            ttnn.float32,
                            ttnn.TILE_LAYOUT,
                            self.device,
                            ttnn.DRAM_MEMORY_CONFIG,
                        )
        for bk in opt._muon_buckets:
            if bk.state1_b is None or not bk.state1_b.is_allocated():
                bk.state1_b = ttnn.multiply(bk.master_b, 0.0)
            if has_ema and (bk.ema_b is None or not bk.ema_b.is_allocated()):
                bk.ema_b = _clone_exact_f32(bk.master_b)
            if can_alloc and (
                id(bk) not in self._rem_grad_bufs or not self._rem_grad_bufs[id(bk)].is_allocated()
            ):
                s0, m_d, n_d = bk.canon
                self._rem_grad_bufs[id(bk)] = ttnn.allocate_tensor_on_device(
                    ttnn.Shape([bk.k * s0, m_d, n_d]),
                    ttnn.float32,
                    ttnn.TILE_LAYOUT,
                    self.device,
                    ttnn.DRAM_MEMORY_CONFIG,
                )
        for bk in opt._adam_buckets:
            if bk.state1_b is None or not bk.state1_b.is_allocated():
                bk.state1_b = ttnn.multiply(bk.master_b, 0.0)
            if bk.state2_b is None or not bk.state2_b.is_allocated():
                bk.state2_b = ttnn.multiply(bk.master_b, 0.0)
            if has_ema and (bk.ema_b is None or not bk.ema_b.is_allocated()):
                bk.ema_b = _clone_exact_f32(bk.master_b)
            if can_alloc and (
                id(bk) not in self._rem_grad_bufs or not self._rem_grad_bufs[id(bk)].is_allocated()
            ):
                s0, m_d, n_d = bk.canon
                self._rem_grad_bufs[id(bk)] = ttnn.allocate_tensor_on_device(
                    ttnn.Shape([bk.k * s0, m_d, n_d]),
                    ttnn.float32,
                    ttnn.TILE_LAYOUT,
                    self.device,
                    ttnn.DRAM_MEMORY_CONFIG,
                )

    def _build_sh_masks(self, slot, flags: Tuple[bool, ...]):
        """Build temporary ``(m_act, m_inact)`` sharded ``[k_shard, 1, 1]`` masks for staging."""
        import torch
        import ttnn
        from .ccl import _safe_dealloc

        rm, cm = self.muon_sharder.mesh_shape
        mapper = ttnn.ShardTensor2dMesh(self.device, (rm, cm), dims=(0, None))
        act_t = torch.tensor(
            [1.0 if f else 0.0 for f in flags], dtype=torch.float32
        ).reshape(rm, slot.k_shard, 1, 1)
        inact_t = 1.0 - act_t
        ma4 = ttnn.from_torch(
            act_t.contiguous(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
            device=self.device, mesh_mapper=mapper,
        )
        mi4 = ttnn.from_torch(
            inact_t.contiguous(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
            device=self.device, mesh_mapper=mapper,
        )
        ma = ttnn.reshape(ma4, [slot.k_shard, 1, 1])
        mi = ttnn.reshape(mi4, [slot.k_shard, 1, 1])
        _safe_dealloc(ma4, keep=ma)
        _safe_dealloc(mi4, keep=mi)
        return (ma, mi)

    def _get_cached_masks(self, kind: str, bk_idx: int, flags: Tuple[bool, ...], s0: int):
        k = (kind, bk_idx, flags, s0)
        pair = self._mask_cache.get(k)
        if pair is None:
            pair = self.base_opt._mask_tensor(list(flags), s0)
            self._mask_cache[k] = pair
        return pair

    def _get_cached_sh_masks(self, slot, flags: Tuple[bool, ...]):
        if all(flags):
            return None
        k = ("sh_muon", slot.shape, flags)
        pair = self._mask_cache.get(k)
        if pair is None:
            pair = self._build_sh_masks(slot, flags)
            self._mask_cache[k] = pair
        return pair

    @staticmethod
    def _buf_addr(t) -> int:
        if t is None:
            return 0
        fn = getattr(t, "buffer_address", None)
        return int(fn()) if fn is not None else id(t)

    def _rs_axis_fast(
        self, cur, axis: int, n_axis: int, is_full_ring: bool, num_links: int, *, scale: float = 1.0
    ):
        """Fast single-axis reduce-scatter on dim 2 (0.0-ULP C++ tree_reduce or native RS)."""
        import ttnn
        from .ccl import TILE, _tree_reduce_dim_tt
        from ..rfd4.opt_fused import tree_reduce_dim1_eligible, tree_reduce_dim1_f32

        _, _, rows, _cols = (int(d) for d in cur.shape)
        if rows % (TILE * n_axis) != 0:
            raise ValueError(
                f"dim 2 ({rows}) must be divisible by {TILE * n_axis} for tile-aligned RS on axis {axis}"
            )
        topo = ttnn.Topology.Ring if is_full_ring else ttnn.Topology.Linear
        if self.ccl_dtype == "native_fp32":
            # Default workers only — never pass num_workers_per_link=4 to ttnn.reduce_scatter.
            out = ttnn.reduce_scatter(cur, dim=2, cluster_axis=axis, topology=topo, num_links=num_links)
            if scale != 1.0:
                scaled = ttnn.multiply(out, scale)
                ttnn.deallocate(out)
                return scaled
            return out
        if self.ccl_dtype == "bf16":
            cur_bf = ttnn.typecast(cur, ttnn.bfloat16)
            rs_bf = ttnn.reduce_scatter(cur_bf, dim=2, cluster_axis=axis, topology=topo, num_links=num_links)
            ttnn.deallocate(cur_bf)
            rs_f32 = ttnn.typecast(rs_bf, ttnn.float32)
            ttnn.deallocate(rs_bf)
            if scale != 1.0:
                scaled = ttnn.multiply(rs_f32, scale)
                ttnn.deallocate(rs_f32)
                return scaled
            return rs_f32
        y = ttnn.experimental.all_to_all_async_generic(
            cur, in_dim=1, out_dim=2, cluster_axis=axis, topology=topo, num_links=num_links
        )
        if tree_reduce_dim1_eligible(y):
            acc = tree_reduce_dim1_f32(y, scale=scale)
        else:
            acc = _tree_reduce_dim_tt(y, dim=1, n_slices=n_axis)
            if scale != 1.0:
                scaled = ttnn.multiply(acc, scale)
                ttnn.deallocate(acc)
                acc = scaled
        ttnn.deallocate(y)
        return acc

    def _rs_2d_fast(self, tensor, *, scale: float = 1.0):
        """Fast 2D reduce-scatter along axis 0 then axis 1 (with optional fused final scale)."""
        import ttnn

        rm, cm = self.mshape
        full_r, full_c = self.full_shape
        nl = self.muon_sharder.num_links if self.muon_sharder is not None else self.reducer.num_links
        fl = self.muon_sharder.force_linear if self.muon_sharder is not None else self.reducer.force_linear
        cur = tensor
        if rm > 1:
            s0 = scale if cm <= 1 else 1.0
            cur = self._rs_axis_fast(cur, 0, rm, (rm == full_r) and not fl, nl, scale=s0)
        if cm > 1:
            nxt = self._rs_axis_fast(cur, 1, cm, (cm == full_c) and not fl, nl, scale=scale)
            if cur is not tensor:
                ttnn.deallocate(cur)
            cur = nxt
        elif rm <= 1 and scale != 1.0:
            cur = ttnn.multiply(cur, scale)
        return cur

    def _ag_axis_fast(self, tensor, axis: int, *, deallocate_input: bool = True):
        """Fast single-axis all_gather(dim=2) with tuned Ring/Linear fabric parameters (bit-exact)."""
        from .ccl import exact_all_gather_axis

        sh = self.muon_sharder
        nl = sh.num_links if sh is not None else self.reducer.num_links
        ar = sh.ag_ring if sh is not None else self.reducer.ag_ring
        fl = sh.force_linear if sh is not None else self.reducer.force_linear
        return exact_all_gather_axis(
            tensor,
            axis,
            self.mshape,
            full_shape=self.full_shape,
            num_links=nl,
            ag_ring=ar,
            force_linear=fl,
            deallocate_input=deallocate_input,
            **self._ag_kw,
        )

    def _reduce_scatter_2d_fast(self, tensor, *, scale: float = 1.0):
        """Fast 2D reduce-scatter (AX1 -> AX0 RS + optional fused scale) on ``[1, 1, R, C]`` fp32 TILE."""
        import ttnn

        rm, cm = self.mshape
        full_r, full_c = self.full_shape
        nl = self.muon_sharder.num_links if self.muon_sharder is not None else self.reducer.num_links
        fl = self.muon_sharder.force_linear if self.muon_sharder is not None else self.reducer.force_linear
        cur = tensor
        # Run shorter axis-1 (4-chip) ring first so the longer axis-0 (8-chip) ring runs on 1/cm of the buffer.
        if cm > 1:
            s1 = scale if rm <= 1 else 1.0
            cur = self._rs_axis_fast(cur, 1, cm, (cm == full_c) and not fl, nl, scale=s1)
        if rm > 1:
            nxt = self._rs_axis_fast(cur, 0, rm, (rm == full_r) and not fl, nl, scale=scale)
            if cur is not tensor:
                ttnn.deallocate(cur)
            cur = nxt
        elif cm <= 1 and scale != 1.0:
            cur = ttnn.multiply(cur, scale)
        return cur

    def _all_gather_2d_fast(self, tensor, *, deallocate_input: bool = True, axis1_first: bool = False):
        """Fast 2D all-gather on ``[1, 1, R_sh, C]`` fp32 TILE -> ``[1, 1, R, C]`` replicated."""
        rm, cm = self.mshape
        cur = tensor
        axes = (1, 0) if axis1_first else (0, 1)
        for ax in axes:
            dim_sz = cm if ax == 1 else rm
            if dim_sz > 1:
                cur = self._ag_axis_fast(cur, ax, deallocate_input=(deallocate_input or cur is not tensor))
        return cur

    def _all_reduce_2d_fast(self, tensor, *, scale: float = 1.0):
        """Fast 2D all-reduce (AX1 -> AX0 RS + optional fused scale + AX0 -> AX1 AG) on ``[1, 1, R, C]`` fp32 TILE."""
        cur = self._reduce_scatter_2d_fast(tensor, scale=scale)
        return self._all_gather_2d_fast(cur, deallocate_input=(cur is not tensor), axis1_first=False)

    def _get_unified_muon_meta(self) -> Optional[dict]:
        """Build cached layout metadata for unified single-buffer ``AX1 -> AX0`` sharded Muon CCL.

        Packs all sharded Muon slots across all width groups into one ``[1, 1, rm*cm*Q_rows, 256]``
        fp32 TILE buffer (``C_tiles = 8``). Each row-rank ``r`` owns a contiguous logical tile block
        ``[0 .. S_blk)`` divided into ``cm`` equal quarters of ``Q_tiles = S_blk // cm`` tiles.
        Packing in ``[cm, rm, Q_tiles]`` order makes ``RS(ax1) -> RS(ax0, fused scale) -> AG(ax1)``
        produce exact contiguous ``[0 .. S_blk)`` on every chip with zero unshuffle, and ``AG(ax0)``
        over ``[1, 1, S_rows, 256]`` produces exact contiguous ``[rm, S_blk]`` for 3-dispatch unpack.
        """
        if self._unified_muon_meta is not None:
            return self._unified_muon_meta
        import ttnn
        from .ccl import TILE

        rm, cm = self.mshape
        if (
            self.muon_plan is None
            or self.muon_sharder is None
            or self.ccl_dtype != "exact_fp32"
            or rm <= 1
            or cm <= 1
            or not hasattr(ttnn, "allocate_tensor_on_device")
        ):
            return None

        c_tiles = 8
        cols = c_tiles * TILE
        slots = [slot for wg in self.muon_plan.width_groups for slot in wg.buckets]
        if not slots:
            return None
        slot_layout = []
        s_raw = 0
        for slot in slots:
            nt_param = (slot.m // TILE) * (slot.cols // TILE)
            nt_shard = slot.k_shard * nt_param
            slot_layout.append((slot, s_raw, nt_param, nt_shard))
            s_raw += nt_shard
        q_align = cm * c_tiles
        s_blk = ((s_raw + q_align - 1) // q_align) * q_align
        q_tiles = s_blk // cm
        q_rows = (q_tiles // c_tiles) * TILE
        s_rows = cm * q_rows
        full_rows = rm * s_rows
        self._unified_muon_meta = {
            "c_tiles": c_tiles,
            "cols": cols,
            "slot_layout": slot_layout,
            "s_raw": s_raw,
            "s_blk": s_blk,
            "q_tiles": q_tiles,
            "q_rows": q_rows,
            "s_rows": s_rows,
            "full_rows": full_rows,
        }
        return self._unified_muon_meta

    def _reduce_scatter_and_finish_unified(
        self,
        grads: Mapping[str, object],
        disabled: Collection[str],
    ) -> Optional[Dict[Tuple[int, int], object]]:
        """Unified 1-buffer ``AX1 -> AX0`` exact fp32 RS + AG1 -> persistent ``_sh_grad_bufs``."""
        import ttnn
        from ..rfd4.opt_fused import (
            gather_pack_tiles_f32,
            scatter_unpack_tiles_f32,
            tile_pack_unpack_eligible,
        )

        meta = self._get_unified_muon_meta()
        if meta is None:
            return None
        slot_layout = meta["slot_layout"]
        if not all(
            (slot.shape in self._sh_grad_bufs and self._sh_grad_bufs[slot.shape].is_allocated())
            for slot, _, _, _ in slot_layout
        ):
            return None

        rm, cm = self.mshape
        full_r, full_c = self.full_shape
        nl = self.muon_sharder.num_links
        fl = self.muon_sharder.force_linear
        scale = self.muon_sharder.scale
        dis = set(disabled)
        dev = self.device
        q_tiles = meta["q_tiles"]
        s_blk = meta["s_blk"]
        s_raw = meta["s_raw"]

        # Pack into [cm, rm, q_tiles] so RS(ax1) -> RS(ax0, scale) -> AG(ax1) yields contiguous [0..s_blk).
        gather_entries = []
        chk_tensors = []

        def _append_split(tensor, r: int, log_start: int, nt: int) -> None:
            cur = log_start
            rem = nt
            t_off = 0
            while rem > 0:
                q = cur // q_tiles
                q_off = cur - q * q_tiles
                chunk = min(rem, q_tiles - q_off)
                packed_off = (q * rm + r) * q_tiles + q_off
                gather_entries.append((tensor, packed_off, chunk, t_off))
                cur += chunk
                t_off += chunk
                rem -= chunk

        for r in range(rm):
            for slot, slot_t_off, nt_param, _nt_shard in slot_layout:
                for j in range(slot.k_shard):
                    idx = r * slot.k_shard + j
                    g = None
                    if idx < slot.k:
                        nm = slot.names[idx]
                        if nm not in dis:
                            g = grads.get(nm)
                    if g is not None:
                        chk_tensors.append(g)
                    _append_split(g, r, slot_t_off + j * nt_param, nt_param)
            if s_blk > s_raw:
                _append_split(None, r, s_raw, s_blk - s_raw)

        if getattr(self, "_unified_rs_oom", False):
            return None
        packed = None
        s1 = None
        s0 = None
        row_block = None
        try:
            packed = ttnn.allocate_tensor_on_device(
                ttnn.Shape([1, 1, meta["full_rows"], meta["cols"]]),
                ttnn.float32,
                ttnn.TILE_LAYOUT,
                dev,
                ttnn.DRAM_MEMORY_CONFIG,
            )
            sh_dsts = [self._sh_grad_bufs[slot.shape] for slot, _, _, _ in slot_layout]
            if not tile_pack_unpack_eligible(packed, chk_tensors + sh_dsts):
                ttnn.deallocate(packed)
                return None

            gather_pack_tiles_f32(gather_entries, packed)
            # 4-chip ring (ax1) first -> 8-chip ring (ax0) on 1/4th with fused scale -> 4-chip AG (ax1).
            s1 = self._rs_axis_fast(packed, 1, cm, (cm == full_c) and not fl, nl, scale=1.0)
            ttnn.deallocate(packed)
            packed = None
            s0 = self._rs_axis_fast(s1, 0, rm, (rm == full_r) and not fl, nl, scale=scale)
            ttnn.deallocate(s1)
            s1 = None
            row_block = self._ag_axis_fast(s0, 1, deallocate_input=True)
            s0 = None
        except RuntimeError as _exc:
            if "Out of Memory" not in str(_exc):
                raise
            for _t in (row_block, s0, s1, packed):
                if _t is not None and getattr(_t, "is_allocated", lambda: False)():
                    ttnn.deallocate(_t)
            self._unified_rs_oom = True
            return None

        scatter_entries = [
            (self._sh_grad_bufs[slot.shape], slot_t_off, nt_shard)
            for slot, slot_t_off, _nt_param, nt_shard in slot_layout
        ]
        scatter_unpack_tiles_f32(row_block, scatter_entries)
        ttnn.deallocate(row_block)
        return {slot.shape: self._sh_grad_bufs[slot.shape] for slot, _, _, _ in slot_layout}

    def _can_use_unified_xhost_chunks(self) -> bool:
        """True when balanced unified-chunked RS_2D + 3-way xhost into ``_sh_grad_bufs`` is eligible."""
        import os as _os
        import ttnn

        _raw = _os.environ.get("TT_BIO_UNIFIED_XHOST_CHUNKS", "1").strip().lower()
        if _raw in ("0", "false", "no", "off"):
            return False
        if getattr(self, "_unified_xhost_oom", False):
            return False
        if not hasattr(ttnn, "allocate_tensor_on_device"):
            return False
        meta = self._get_unified_muon_meta()
        if meta is None:
            return False
        return all(
            (slot.shape in self._sh_grad_bufs and self._sh_grad_bufs[slot.shape].is_allocated())
            for slot, _, _, _ in meta["slot_layout"]
        )

    def _reduce_scatter_unified_chunk_xhost(
        self,
        ch: dict,
        grads: Mapping[str, object],
        disabled: Collection[str],
    ) -> Optional[object]:
        """Pack one balanced unified chunk (``<= 160 MiB`` fp32) and run ``RS(ax1) -> RS(ax0)`` (unscaled)."""
        import ttnn
        from ..rfd4.opt_fused import gather_pack_tiles_f32, tile_pack_unpack_eligible

        rm, cm = self.mshape
        full_r, full_c = self.full_shape
        nl = self.muon_sharder.num_links
        fl = self.muon_sharder.force_linear
        dis = set(disabled)
        dev = self.device

        c_raw = int(ch["c_raw"])
        c_blk = int(ch["c_blk"])
        c_rows = int(ch["c_rows"])
        cols = int(ch["cols"])
        q_tiles = c_blk // cm
        full_rows = rm * c_rows

        gather_entries = []
        chk_tensors = []

        def _append_split(tensor, r: int, log_start: int, nt: int) -> None:
            cur = log_start
            rem = nt
            t_off = 0
            while rem > 0:
                q = cur // q_tiles
                q_off = cur - q * q_tiles
                piece = min(rem, q_tiles - q_off)
                packed_off = (q * rm + r) * q_tiles + q_off
                gather_entries.append((tensor, packed_off, piece, t_off))
                cur += piece
                t_off += piece
                rem -= piece

        sh_dsts = []
        for slot, _j0, _j1, _nt_p, _dto in ch["items"]:
            sh_dsts.append(self._sh_grad_bufs[slot.shape])

        for r in range(rm):
            for slot, j0, j1, nt_param, dst_t_off in ch["items"]:
                for j in range(j0, j1):
                    idx = r * slot.k_shard + j
                    g = None
                    if idx < slot.k:
                        nm = slot.names[idx]
                        if nm not in dis:
                            g = grads.get(nm)
                    if g is not None:
                        chk_tensors.append(g)
                    _append_split(g, r, dst_t_off + (j - j0) * nt_param, nt_param)
            if c_blk > c_raw:
                _append_split(None, r, c_raw, c_blk - c_raw)

        packed = None
        s1 = None
        s0 = None
        try:
            packed = ttnn.allocate_tensor_on_device(
                ttnn.Shape([1, 1, full_rows, cols]),
                ttnn.float32,
                ttnn.TILE_LAYOUT,
                dev,
                ttnn.DRAM_MEMORY_CONFIG,
            )
            if not tile_pack_unpack_eligible(packed, chk_tensors + sh_dsts):
                ttnn.deallocate(packed)
                return None
            gather_pack_tiles_f32(gather_entries, packed)
            s1 = self._rs_axis_fast(packed, 1, cm, (cm == full_c) and not fl, nl, scale=1.0)
            ttnn.deallocate(packed)
            packed = None
            s0 = self._rs_axis_fast(s1, 0, rm, (rm == full_r) and not fl, nl, scale=1.0)
            ttnn.deallocate(s1)
            s1 = None
            return s0
        except RuntimeError as _exc:
            if "Out of Memory" not in str(_exc):
                raise
            for _t in (s0, s1, packed):
                if _t is not None and getattr(_t, "is_allocated", lambda: False)():
                    ttnn.deallocate(_t)
            self._unified_xhost_oom = True
            return None

    def _finish_unified_chunk_xhost(
        self,
        ch: dict,
        rs_dev: object,
        *,
        scale: float,
    ) -> None:
        """Run ``AG(ax1)`` + ``scale`` + direct ``scatter_unpack_tiles_f32`` into persistent ``_sh_grad_bufs``."""
        import ttnn
        from ..rfd4.opt_fused import scatter_unpack_tiles_f32

        row_block = self._ag_axis_fast(rs_dev, 1, deallocate_input=True)
        if scale != 1.0:
            scaled = ttnn.multiply(row_block, scale)
            ttnn.deallocate(row_block)
            row_block = scaled
        scatter_entries = [
            (self._sh_grad_bufs[slot.shape], dst_t_off, (j1 - j0) * nt_param, j0 * nt_param)
            for slot, j0, j1, nt_param, dst_t_off in ch["items"]
        ]
        scatter_unpack_tiles_f32(row_block, scatter_entries)
        ttnn.deallocate(row_block)

    def _build_ag_chunks(self, meta: dict, max_chunk_bytes: int) -> list:
        """Partition unified Muon tile layout into bounded-DRAM chunks (splits within large buckets too)."""
        import math as _math
        from .ccl import TILE

        cache = getattr(self, "_ag_chunks_cache", None)
        if cache is None:
            cache = self._ag_chunks_cache = {}
        key = int(max_chunk_bytes)
        if key in cache:
            return cache[key]

        rm, cm = self.mshape
        c_tiles = int(meta["c_tiles"])
        cols = int(meta["cols"])
        tile_quantum = cm * c_tiles
        max_local_tiles = max(
            tile_quantum,
            (max(1, key) // (rm * 4096) // tile_quantum) * tile_quantum,
        )
        chunks = []
        cur_items = []
        cur_tiles = 0

        def _flush():
            nonlocal cur_items, cur_tiles
            if not cur_items:
                return
            c_raw = cur_tiles
            c_blk = _math.ceil(c_raw / tile_quantum) * tile_quantum
            c_rows = (c_blk // c_tiles) * TILE
            chunks.append({
                "items": tuple(tuple(it) for it in cur_items),
                "c_raw": c_raw,
                "c_blk": c_blk,
                "c_rows": c_rows,
                "cols": cols,
            })
            cur_items = []
            cur_tiles = 0

        for slot, _slot_t_off, nt_param, _nt_shard in meta["slot_layout"]:
            for j in range(slot.k_shard):
                if cur_tiles > 0 and (cur_tiles + nt_param) > max_local_tiles:
                    _flush()
                if cur_items and cur_items[-1][0] is slot and cur_items[-1][2] == j:
                    cur_items[-1][2] = j + 1
                else:
                    cur_items.append([slot, j, j + 1, nt_param, cur_tiles])
                cur_tiles += nt_param
        _flush()
        cache[key] = chunks
        return chunks

    def _all_gather_and_unpack_chunked(
        self,
        masters: Mapping[str, object],
        *,
        profile_sync: bool = False,
        opt_phase: Optional[Dict[str, float]] = None,
        max_chunk_bytes: int = 160 * 1024 * 1024,
    ) -> Optional[float]:
        """Streaming chunked ``AG_axis0`` + direct ``scatter_unpack_tiles_f32`` into sharded masters.

        Bounds peak contiguous DRAM to ``<= max_chunk_bytes`` (default 160 MiB = 20 MiB/bank vs
        786 MiB = 93.75 MiB/bank unified and 519 MiB = 61.875 MiB/bank per-width-group), splitting
        even single large buckets along ``k_shard`` via 4-tuple ``src_tile_off`` gather-pack, and
        deallocating each gathered buffer immediately after scatter-unpack (0.0 ULP bit-exact).
        """
        import time as _time
        import ttnn
        from ..rfd4.opt_fused import (
            gather_pack_tiles_f32,
            scatter_unpack_tiles_f32,
            tile_pack_unpack_eligible,
        )

        meta = self._get_unified_muon_meta()
        if meta is None:
            return None
        rm, _cm = self.mshape
        dev = self.device
        for slot, _slot_t_off, _nt_param, _nt_shard in meta["slot_layout"]:
            if slot.shape not in self.sh_master:
                return None
            for nm in slot.names:
                dst = masters.get(nm)
                if dst is None or tuple(int(d) for d in dst.shape) != (slot.m, slot.cols):
                    return None

        cur_max_b = int(getattr(self, "_ag_chunk_bytes", max_chunk_bytes))
        while cur_max_b >= 40 * 1024 * 1024:
            chunks = self._build_ag_chunks(meta, cur_max_b)
            ag_total_s = 0.0
            unpack_total_s = 0.0
            oom_hit = False
            for ch in chunks:
                c_raw = ch["c_raw"]
                c_blk = ch["c_blk"]
                c_rows = ch["c_rows"]
                cols = ch["cols"]
                pack_entries = []
                unpack_entries = []
                chk_tensors = []
                for slot, j0, j1, nt_param, dst_t_off in ch["items"]:
                    sh = self.sh_master[slot.shape]
                    chk_tensors.append(sh)
                    pack_entries.append((sh, dst_t_off, (j1 - j0) * nt_param, j0 * nt_param))
                    for r in range(rm):
                        for j in range(j0, j1):
                            i = r * slot.k_shard + j
                            if i < len(slot.names):
                                dst = masters[slot.names[i]]
                                chk_tensors.append(dst)
                                unpack_entries.append(
                                    (dst, r * c_blk + dst_t_off + (j - j0) * nt_param, nt_param)
                                )
                if c_blk > c_raw:
                    pack_entries.append((None, c_raw, c_blk - c_raw, 0))

                local_blk = None
                full = None
                try:
                    local_blk = ttnn.allocate_tensor_on_device(
                        ttnn.Shape([1, 1, c_rows, cols]),
                        ttnn.float32,
                        ttnn.TILE_LAYOUT,
                        dev,
                        ttnn.DRAM_MEMORY_CONFIG,
                    )
                    if not tile_pack_unpack_eligible(local_blk, chk_tensors):
                        ttnn.deallocate(local_blk)
                        return None
                    if profile_sync:
                        _t0 = _time.time()
                    gather_pack_tiles_f32(pack_entries, local_blk)
                    full = self._ag_axis_fast(local_blk, 0, deallocate_input=True)
                    local_blk = None
                except RuntimeError as _exc:
                    if "Out of Memory" not in str(_exc):
                        raise
                    for _t in (full, local_blk):
                        if _t is not None and getattr(_t, "is_allocated", lambda: False)():
                            ttnn.deallocate(_t)
                    oom_hit = True
                    break
                if profile_sync:
                    ttnn.synchronize_device(dev)
                    ag_total_s += _time.time() - _t0
                    _tu0 = _time.time()
                scatter_unpack_tiles_f32(full, unpack_entries)
                ttnn.deallocate(full)
                if profile_sync:
                    ttnn.synchronize_device(dev)
                    unpack_total_s += _time.time() - _tu0

            if not oom_hit:
                self._ag_chunk_bytes = cur_max_b
                if profile_sync and opt_phase is not None:
                    opt_phase["ag_s"] = round(ag_total_s, 5)
                    opt_phase["ag_unpack_s"] = round(unpack_total_s, 5)
                return ag_total_s
            cur_max_b //= 2
            self._ag_chunk_bytes = cur_max_b
        return None

    def _all_gather_and_unpack_unified(
        self,
        masters: Mapping[str, object],
        *,
        profile_sync: bool = False,
        opt_phase: Optional[Dict[str, float]] = None,
    ) -> Optional[float]:
        """Unified 1-buffer ``AG_axis0`` + direct 96-seg scatter-unpack into all sharded masters.

        Returns ``ag_dt`` (elapsed seconds for AG if ``profile_sync`` else ``0.0``) on success,
        or ``None`` if ineligible so caller falls back to the per-width-group path.
        """
        import time as _time
        import ttnn
        from ..rfd4.opt_fused import (
            gather_pack_tiles_f32,
            scatter_unpack_tiles_f32,
            tile_pack_unpack_eligible,
        )

        meta = self._get_unified_muon_meta()
        if meta is None:
            return None
        slot_layout = meta["slot_layout"]
        dev = self.device
        s_blk = meta["s_blk"]
        s_raw = meta["s_raw"]

        src_tensors = []
        dst_tensors = []
        pack_entries = []
        unpack_entries = []
        for slot, slot_t_off, nt_param, nt_shard in slot_layout:
            sh = self.sh_master[slot.shape]
            src_tensors.append(sh)
            pack_entries.append((sh, slot_t_off, nt_shard))
            for i, nm in enumerate(slot.names):
                dst = masters.get(nm)
                if dst is None or tuple(int(d) for d in dst.shape) != (slot.m, slot.cols):
                    return None
                dst_tensors.append(dst)
                r = i // slot.k_shard
                j = i % slot.k_shard
                unpack_entries.append((dst, r * s_blk + slot_t_off + j * nt_param, nt_param))
        if s_blk > s_raw:
            pack_entries.append((None, s_raw, s_blk - s_raw))

        if getattr(self, "_unified_ag_oom", False):
            return None
        local_blk = None
        full = None
        try:
            local_blk = ttnn.allocate_tensor_on_device(
                ttnn.Shape([1, 1, meta["s_rows"], meta["cols"]]),
                ttnn.float32,
                ttnn.TILE_LAYOUT,
                dev,
                ttnn.DRAM_MEMORY_CONFIG,
            )
            if not tile_pack_unpack_eligible(local_blk, src_tensors + dst_tensors):
                ttnn.deallocate(local_blk)
                return None

            if profile_sync:
                _t0 = _time.time()
            gather_pack_tiles_f32(pack_entries, local_blk)
            full = self._ag_axis_fast(local_blk, 0, deallocate_input=True)
            local_blk = None
        except RuntimeError as _exc:
            if "Out of Memory" not in str(_exc):
                raise
            for _t in (full, local_blk):
                if _t is not None and getattr(_t, "is_allocated", lambda: False)():
                    ttnn.deallocate(_t)
            self._unified_ag_oom = True
            return None
        ag_dt = 0.0
        if profile_sync:
            ttnn.synchronize_device(dev)
            ag_dt = _time.time() - _t0
            if opt_phase is not None:
                opt_phase["ag_s"] = round(ag_dt, 5)
            _tu0 = _time.time()
        scatter_unpack_tiles_f32(full, unpack_entries)
        ttnn.deallocate(full)
        if profile_sync and opt_phase is not None:
            ttnn.synchronize_device(dev)
            opt_phase["ag_unpack_s"] = round(_time.time() - _tu0, 5)
        return ag_dt

    def _reduce_scatter_one_width_group_fast(
        self,
        wg,
        grads: Mapping[str, object],
        dis: set,
        *,
        rs_scale: float = 1.0,
    ):
        """Pack + fast 2D RS a single width group via C++ ``gather_pack_tiles_f32``.

        Returns ``rs`` tensor, or ``None`` if ineligible (caller falls back to sharder).
        """
        import ttnn
        from .ccl import TILE
        from ..rfd4.opt_fused import gather_pack_tiles_f32, tile_pack_unpack_eligible

        if not hasattr(ttnn, "allocate_tensor_on_device"):
            return None
        rm, _cm = self.mshape
        dev = self.device
        wt = wg.cols // TILE
        tail_r = wg.row_block_h - wg.row_block_raw
        entries = []
        tensors_chk = []
        for r in range(rm):
            r_base = r * wg.row_block_h
            for slot in wg.buckets:
                nt = (slot.m // TILE) * wt
                for j in range(slot.k_shard):
                    idx = r * slot.k_shard + j
                    g = None
                    if idx < slot.k:
                        nm = slot.names[idx]
                        if nm not in dis:
                            g = grads.get(nm)
                    t_off = ((r_base + slot.slot_off + j * slot.m) // TILE) * wt
                    entries.append((g, t_off, nt))
                    if g is not None:
                        tensors_chk.append(g)
            if tail_r > 0:
                entries.append((None, ((r_base + wg.row_block_raw) // TILE) * wt, (tail_r // TILE) * wt))

        packed = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, wg.full_rows, wg.cols]),
            ttnn.float32,
            ttnn.TILE_LAYOUT,
            dev,
            ttnn.DRAM_MEMORY_CONFIG,
        )
        if not tile_pack_unpack_eligible(packed, tensors_chk):
            ttnn.deallocate(packed)
            return None
        gather_pack_tiles_f32(entries, packed)
        rs = self._rs_2d_fast(packed, scale=rs_scale)
        ttnn.deallocate(packed)
        return rs

    def _reduce_scatter_width_groups_fast(
        self,
        grads: Mapping[str, object],
        disabled: Collection[str],
        *,
        apply_scale: bool = False,
        width_groups: Optional[Sequence[object]] = None,
    ) -> list:
        """Pack sharded Muon grads via C++ ``gather_pack_tiles_f32`` + fast 2D RS per width group."""
        import ttnn

        assert self.muon_plan is not None and self.muon_sharder is not None
        if width_groups is None:
            wgs = getattr(self, "_local_rs_width_groups", None)
            if wgs is None:
                # Cap per-width-group packed DRAM buffer to <= 256 MB (32 MiB/bank) so 1-Galaxy
                # --ae-backend device + hifi2 (hole=2432, lcf ~52 MiB/bank) never fragments/OOMs
                # on a single 786 MB (94 MiB/bank) all_to_all_async_generic allocation.
                wgs = split_width_groups_for_xhost(
                    self.muon_plan.width_groups, self.mshape, max_chunk_bytes=256 * 1024 * 1024,
                )
                self._local_rs_width_groups = wgs
        else:
            wgs = width_groups
        if not hasattr(ttnn, "allocate_tensor_on_device"):
            return self.muon_sharder.reduce_scatter_width_groups(grads, self.device, disabled=set(disabled))
        dis = set(disabled)
        dev = self.device
        rs_scale = self.muon_sharder.scale if apply_scale else 1.0
        wg_rs = []

        for wg in wgs:
            rs = self._reduce_scatter_one_width_group_fast(wg, grads, dis, rs_scale=rs_scale)
            if rs is None:
                for _pwg, prs in wg_rs:
                    ttnn.deallocate(prs)
                fb = self.muon_sharder.reduce_scatter_width_groups(grads, dev, disabled=dis)
                if rs_scale != 1.0:
                    out_fb = []
                    for fwg, frs in fb:
                        sc = ttnn.multiply(frs, rs_scale)
                        ttnn.deallocate(frs)
                        out_fb.append((fwg, sc))
                    return out_fb
                return fb
            wg_rs.append((wg, rs))
        return wg_rs

    def _finish_width_groups_fast(
        self,
        wg_rs: Sequence[Tuple[object, object]],
        *,
        already_scaled: bool = False,
    ) -> Dict[Tuple[int, int], object]:
        """Run fast ``AG_axis1`` + optional scaling + slot slicing on ``[(wg, rs), ...]``."""
        import ttnn
        from .ccl import _safe_dealloc

        assert self.muon_sharder is not None
        scale = 1.0 if already_scaled else self.muon_sharder.scale
        out: Dict[Tuple[int, int], object] = {}
        for wg, rs in wg_rs:
            tail_r = wg.row_block_h - wg.row_block_raw
            row_block = self._ag_axis_fast(rs, 1, deallocate_input=True)
            if scale != 1.0:
                scaled = ttnn.multiply(row_block, scale)
                ttnn.deallocate(row_block)
                row_block = scaled

            for slot in wg.buckets:
                h = slot.k_shard * slot.m
                if len(wg.buckets) == 1 and tail_r == 0:
                    sl = row_block
                    row_block = None
                else:
                    sl = ttnn.slice(row_block, [0, 0, slot.slot_off, 0], [1, 1, slot.slot_off + h, wg.cols])
                sh = ttnn.reshape(sl, [slot.k_shard, slot.m, wg.cols])
                _safe_dealloc(sl, keep=sh)
                out[slot.shape] = sh

            if row_block is not None and row_block.is_allocated():
                ttnn.deallocate(row_block)
        return out

    def _all_gather_width_groups_fast(self) -> list:
        """Pack sharded Muon masters via ``gather_pack_tiles_f32`` + fast ``AG_axis0``."""
        import ttnn
        from .ccl import TILE
        from ..rfd4.opt_fused import gather_pack_tiles_f32, tile_pack_unpack_eligible

        assert self.muon_plan is not None and self.muon_sharder is not None
        if not hasattr(ttnn, "allocate_tensor_on_device"):
            return self.muon_sharder.all_gather_width_groups(self.sh_master, self.device)
        dev = self.device
        full_wgs = []
        for wg in self.muon_plan.width_groups:
            wt = wg.cols // TILE
            tail_r = wg.row_block_h - wg.row_block_raw
            entries = []
            tensors_chk = []
            for slot in wg.buckets:
                sh = self.sh_master[slot.shape]
                nt = (slot.k_shard * slot.m // TILE) * wt
                entries.append((sh, (slot.slot_off // TILE) * wt, nt))
                tensors_chk.append(sh)
            if tail_r > 0:
                entries.append((None, (wg.row_block_raw // TILE) * wt, (tail_r // TILE) * wt))

            local_blk = ttnn.allocate_tensor_on_device(
                ttnn.Shape([1, 1, wg.row_block_h, wg.cols]),
                ttnn.float32,
                ttnn.TILE_LAYOUT,
                dev,
                ttnn.DRAM_MEMORY_CONFIG,
            )
            if tile_pack_unpack_eligible(local_blk, tensors_chk):
                gather_pack_tiles_f32(entries, local_blk)
            else:
                ttnn.deallocate(local_blk)
                for f in full_wgs:
                    ttnn.deallocate(f)
                return self.muon_sharder.all_gather_width_groups(self.sh_master, dev)

            full = self._ag_axis_fast(local_blk, 0, deallocate_input=True)
            full_wgs.append(full)
        return full_wgs

    def _can_unpack_width_groups_fast(
        self,
        full_wgs: Sequence[object],
        masters: Mapping[str, object],
    ) -> bool:
        """Return True iff every width group can scatter-unpack directly via C++ without MeshTrace staging."""
        from ..rfd4.opt_fused import tile_pack_unpack_eligible

        if self.muon_plan is None or self.muon_sharder is None:
            return False
        for wg, full in zip(self.muon_plan.width_groups, full_wgs):
            dsts = []
            for slot in wg.buckets:
                for nm in slot.names:
                    dst = masters.get(nm)
                    if dst is None or tuple(int(d) for d in dst.shape) != (slot.m, wg.cols):
                        return False
                    dsts.append(dst)
            if not tile_pack_unpack_eligible(full, dsts):
                return False
        return True

    def _unpack_width_groups_fast(
        self,
        full_wgs: Sequence[object],
        masters: Mapping[str, object],
    ) -> None:
        """Unpack gathered width-group tensors directly into ``masters[nm]`` via ``scatter_unpack_tiles_f32``."""
        from .ccl import TILE
        from ..rfd4.opt_fused import scatter_unpack_tiles_f32, tile_pack_unpack_eligible

        assert self.muon_plan is not None and self.muon_sharder is not None
        for wg, full in zip(self.muon_plan.width_groups, full_wgs):
            wt = wg.cols // TILE
            entries = []
            dsts = []
            ok = True
            for slot in wg.buckets:
                nt = (slot.m // TILE) * wt
                for i, nm in enumerate(slot.names):
                    r = i // slot.k_shard
                    j = i % slot.k_shard
                    off = r * wg.row_block_h + slot.slot_off + j * slot.m
                    dst = masters[nm]
                    if tuple(int(d) for d in dst.shape) != (slot.m, wg.cols):
                        ok = False
                        break
                    entries.append((dst, (off // TILE) * wt, nt))
                    dsts.append(dst)
                if not ok:
                    break
            if ok and tile_pack_unpack_eligible(full, dsts):
                scatter_unpack_tiles_f32(full, entries)
            else:
                self.muon_sharder.unpack_width_groups_in_place(full_wgs, masters)
                return

    @staticmethod
    def _unpack_bucket_master_fast(opt, bk) -> None:
        """Bit-exact single-dispatch unpack of ``bk.master_b`` into ``opt.master[nm]`` (MeshTrace-safe)."""
        from ..rfd4.opt_fused import _tile_count, scatter_unpack_tiles_f32, tile_pack_unpack_eligible

        mb = bk.master_b
        dsts = [opt.master.get(nm) for nm in bk.names]
        if mb is None or any(d is None for d in dsts):
            opt._unpack_master(bk, in_place=True)
            return
        nt_total = _tile_count(mb)
        nts = [_tile_count(d) for d in dsts]
        if sum(nts) != nt_total or not tile_pack_unpack_eligible(mb, dsts):
            opt._unpack_master(bk, in_place=True)
            return
        entries = []
        off = 0
        for d, nt in zip(dsts, nts):
            entries.append((d, off, nt))
            off += nt
        scatter_unpack_tiles_f32(mb, entries)

    def _reduce_remaining_single_buffer(
        self,
        rem_in: Mapping[str, object],
        dis: set,
        sh_names: frozenset,
    ):
        """Reduce ALL remaining unsharded Muon + AdamW non-replicated grads in ONE 2D CCL call.

        Packs raw fp32 tiles from every active non-replicated grad (1D, 2D, 3D, non-32-aligned)
        in bucket order into a single ``[1, 1, R_pad, 256]`` buffer via ``gather_pack_tiles_f32``,
        runs one fast 2D all-reduce (``_all_reduce_2d_fast``), and unpacks directly into bucket
        tensors ``(packed_rem_muon, packed_adam)``. Returns ``None`` if ineligible (caller falls back).
        """
        import ttnn
        from .ccl import TILE
        from ..rfd4.opt_fused import (
            _tile_count,
            gather_pack_tiles_f32,
            scatter_unpack_tiles_f32,
            tile_pack_unpack_eligible,
        )

        if not hasattr(ttnn, "allocate_tensor_on_device"):
            return None
        opt = self.base_opt
        dev = self.device
        rm, cm = self.mshape
        rep_set = self.replicated_names

        c_tiles = 8  # cols = 256
        cols = c_tiles * TILE
        row_q_tiles = rm * cm * c_tiles

        gather_entries: List[Tuple[Optional[object], int, int]] = []
        chk_tensors: List[object] = []
        cur_tile = 0

        def _scan(buckets, prefix):
            nonlocal cur_tile
            plan = []
            for bk in buckets:
                if prefix == "m" and any(nm in sh_names for nm in bk.names):
                    continue
                flags = [(nm not in dis) and (rem_in.get(nm) is not None) for nm in bk.names]
                if not any(flags):
                    plan.append(("empty", bk, flags, 0, 0, None))
                    continue
                n_rep = sum(1 for nm in bk.names if nm in rep_set)
                s0, m_d, n_d = bk.canon
                bk_tiles_each = s0 * ((m_d + TILE - 1) // TILE) * ((n_d + TILE - 1) // TILE)
                if n_rep == 0:
                    bk_off = cur_tile
                    for nm, ok in zip(bk.names, flags):
                        g = rem_in[nm] if ok else None
                        if g is not None:
                            if _tile_count(g) != bk_tiles_each:
                                return None
                            chk_tensors.append(g)
                        gather_entries.append((g, cur_tile, bk_tiles_each))
                        cur_tile += bk_tiles_each
                    plan.append(("pure", bk, flags, bk_off, bk.k * bk_tiles_each, None))
                elif n_rep == len(bk.names):
                    # Pure replicated (e.g. host_glue): pack directly, skip CCL.
                    plan.append(("rep", bk, flags, 0, bk_tiles_each, None))
                else:
                    # Mixed bucket: gather only active non-replicated grads into the CCL buffer.
                    mix_slots = []
                    for i_nm, (nm, ok) in enumerate(zip(bk.names, flags)):
                        if ok:
                            g = rem_in[nm]
                            if _tile_count(g) != bk_tiles_each:
                                return None
                            chk_tensors.append(g)
                            if nm not in rep_set:
                                gather_entries.append((g, cur_tile, bk_tiles_each))
                                mix_slots.append((i_nm, nm, cur_tile, bk_tiles_each))
                                cur_tile += bk_tiles_each
                    plan.append(("mix", bk, flags, 0, bk_tiles_each, mix_slots))
            return plan

        muon_plan = _scan(opt._muon_buckets, "m")
        if muon_plan is None:
            return None
        adam_plan = _scan(opt._adam_buckets, "a")
        if adam_plan is None:
            return None

        reduced = None
        if cur_tile > 0:
            padded_tiles = ((cur_tile + row_q_tiles - 1) // row_q_tiles) * row_q_tiles
            rows = (padded_tiles // c_tiles) * TILE
            packed = ttnn.allocate_tensor_on_device(
                ttnn.Shape([1, 1, rows, cols]),
                ttnn.float32,
                ttnn.TILE_LAYOUT,
                dev,
                ttnn.DRAM_MEMORY_CONFIG,
            )
            if not tile_pack_unpack_eligible(packed, chk_tensors):
                ttnn.deallocate(packed)
                return None
            if padded_tiles > cur_tile:
                gather_entries.append((None, cur_tile, padded_tiles - cur_tile))
            gather_pack_tiles_f32(gather_entries, packed)
            reduced = self._all_reduce_2d_fast(packed, scale=self.reducer.scale)
            ttnn.deallocate(packed)

        # Scatter reduced pure buckets + mixed non-rep slots in ONE batched scatter_unpack call.
        pure_scatter: List[Tuple[object, int, int]] = []
        mix_temps: Dict[Tuple[int, int], object] = {}

        def _alloc_buckets(plan, tag_base: int):
            out = []
            for p_idx, (mode, bk, flags, bk_off, aux_t, mix_slots) in enumerate(plan):
                if mode == "empty":
                    out.append((bk, None, flags))
                    continue
                s0, m_d, n_d = bk.canon
                want_shp = (bk.k * s0, m_d, n_d)
                p_buf = self._rem_grad_bufs.get(id(bk))
                if (
                    p_buf is not None
                    and p_buf.is_allocated()
                    and tuple(int(d) for d in p_buf.shape) == want_shp
                ):
                    g_b = p_buf
                else:
                    g_b = ttnn.allocate_tensor_on_device(
                        ttnn.Shape(list(want_shp)),
                        ttnn.float32,
                        ttnn.TILE_LAYOUT,
                        dev,
                        ttnn.DRAM_MEMORY_CONFIG,
                    )
                if mode == "pure":
                    pure_scatter.append((g_b, bk_off, aux_t))
                    out.append((bk, g_b, flags))
                elif mode == "rep":
                    bk_tiles_each = aux_t
                    rep_entries = []
                    rep_chk = []
                    for i_nm, (nm, ok) in enumerate(zip(bk.names, flags)):
                        g = rem_in[nm] if ok else None
                        if g is not None:
                            rep_chk.append(g)
                        rep_entries.append((g, i_nm * bk_tiles_each, bk_tiles_each))
                    if tile_pack_unpack_eligible(g_b, rep_chk):
                        gather_pack_tiles_f32(rep_entries, g_b)
                    else:
                        if g_b is not p_buf:
                            ttnn.deallocate(g_b)
                        g_b, flags = opt._pack_grads(bk, rem_in, dis)
                    out.append((bk, g_b, flags))
                else:
                    # Allocate tiny per-slot temps for mixed non-rep reduced grads, scattered below.
                    for i_nm, nm, t_off, nt in mix_slots:
                        tmp = ttnn.allocate_tensor_on_device(
                            ttnn.Shape([s0, m_d, n_d]),
                            ttnn.float32,
                            ttnn.TILE_LAYOUT,
                            dev,
                            ttnn.DRAM_MEMORY_CONFIG,
                        )
                        mix_temps[(tag_base + p_idx, i_nm)] = tmp
                        pure_scatter.append((tmp, t_off, nt))
                    out.append((bk, g_b, flags))
            return out

        packed_rem_muon = _alloc_buckets(muon_plan, 0)
        packed_adam = _alloc_buckets(adam_plan, 10000)

        if reduced is not None and pure_scatter:
            scatter_unpack_tiles_f32(reduced, pure_scatter)
        if reduced is not None:
            ttnn.deallocate(reduced)

        # Assemble mixed buckets from reduced temps + replicated rem_in entries via gather_pack_tiles_f32.
        for plan, out_list, tag_base in ((muon_plan, packed_rem_muon, 0), (adam_plan, packed_adam, 10000)):
            for p_idx, (mode, bk, flags, _bk_off, bk_tiles_each, _mix_slots) in enumerate(plan):
                if mode != "mix":
                    continue
                g_b = out_list[p_idx][1]
                entries = []
                for i_nm, (nm, ok) in enumerate(zip(bk.names, flags)):
                    if not ok:
                        src = None
                    elif nm not in rep_set:
                        src = mix_temps[(tag_base + p_idx, i_nm)]
                    else:
                        src = rem_in[nm]
                    entries.append((src, i_nm * bk_tiles_each, bk_tiles_each))
                gather_pack_tiles_f32(entries, g_b)

        for tmp in mix_temps.values():
            if tmp.is_allocated():
                ttnn.deallocate(tmp)

        return packed_rem_muon, packed_adam

    def _reduce_remaining_single_buffer_xhost_enqueue(
        self,
        rem_in: Mapping[str, object],
        dis: set,
        sh_names: frozenset,
    ) -> Optional[dict]:
        """Enqueue single-buffer intra-Galaxy CCL + ROW_MAJOR conversion for all remaining grads.

        Packs every non-sharded Muon + AdamW param in deterministic bucket order (zero-filling
        missing/disabled slots so every host exchanges identical byte counts):
          * non-replicated slots -> 1 ``[1, 1, nr_rows, 256]`` tile buffer -> 1 ``_all_reduce_2d_fast``
            (scaled by ``self.reducer.scale``) -> ``to_layout(ROW_MAJOR_LAYOUT)``
          * replicated slots (``self.replicated_names``) -> 1 ``[1, 1, rep_rows, 256]`` tile buffer
            (no intra-Galaxy CCL, matching ``ccl.py`` ``plan.skipped``) -> ``to_layout(ROW_MAJOR_LAYOUT)``
        Returns ``None`` if ineligible so callers fall back cleanly to ``reduce_packed_xhost_start``.
        """
        import ttnn
        from .ccl import TILE
        from ..rfd4.opt_fused import (
            _tile_count,
            gather_pack_tiles_f32,
            tile_pack_unpack_eligible,
        )

        if not hasattr(ttnn, "allocate_tensor_on_device") or not hasattr(ttnn, "to_layout"):
            return None
        opt = self.base_opt
        dev = self.device
        rm, cm = self.mshape
        rep_set = self.replicated_names

        c_tiles = 8  # cols = 256
        cols = c_tiles * TILE
        row_q_tiles = rm * cm * c_tiles

        nr_entries: List[Tuple[Optional[object], int, int]] = []
        nr_chk: List[object] = []
        nr_tile = 0

        rep_entries: List[Tuple[Optional[object], int, int]] = []
        rep_chk: List[object] = []
        rep_tile = 0

        def _scan(buckets, prefix):
            nonlocal nr_tile, rep_tile
            plan = []
            for bk in buckets:
                if prefix == "m" and any(nm in sh_names for nm in bk.names):
                    continue
                flags = [nm not in dis for nm in bk.names]
                s0, m_d, n_d = bk.canon
                bk_tiles_each = s0 * ((m_d + TILE - 1) // TILE) * ((n_d + TILE - 1) // TILE)
                n_rep = sum(1 for nm in bk.names if nm in rep_set)
                if n_rep == 0:
                    bk_off = nr_tile
                    for nm, ok in zip(bk.names, flags):
                        g = rem_in.get(nm) if ok else None
                        if g is not None:
                            if _tile_count(g) != bk_tiles_each:
                                return None
                            nr_chk.append(g)
                        nr_entries.append((g, nr_tile, bk_tiles_each))
                        nr_tile += bk_tiles_each
                    plan.append(("nr", bk, flags, bk_off, bk.k * bk_tiles_each, None))
                elif n_rep == len(bk.names):
                    bk_off = rep_tile
                    for nm, ok in zip(bk.names, flags):
                        g = rem_in.get(nm) if ok else None
                        if g is not None:
                            if _tile_count(g) != bk_tiles_each:
                                return None
                            rep_chk.append(g)
                        rep_entries.append((g, rep_tile, bk_tiles_each))
                        rep_tile += bk_tiles_each
                    plan.append(("rep", bk, flags, bk_off, bk.k * bk_tiles_each, None))
                else:
                    mix_slots = []
                    for i_nm, (nm, ok) in enumerate(zip(bk.names, flags)):
                        g = rem_in.get(nm) if ok else None
                        if g is not None and _tile_count(g) != bk_tiles_each:
                            return None
                        if nm in rep_set:
                            if g is not None:
                                rep_chk.append(g)
                            rep_entries.append((g, rep_tile, bk_tiles_each))
                            mix_slots.append((i_nm, "rep", rep_tile, bk_tiles_each))
                            rep_tile += bk_tiles_each
                        else:
                            if g is not None:
                                nr_chk.append(g)
                            nr_entries.append((g, nr_tile, bk_tiles_each))
                            mix_slots.append((i_nm, "nr", nr_tile, bk_tiles_each))
                            nr_tile += bk_tiles_each
                    plan.append(("mix", bk, flags, 0, bk_tiles_each, mix_slots))
            return plan

        muon_plan = _scan(opt._muon_buckets, "m")
        if muon_plan is None:
            return None
        adam_plan = _scan(opt._adam_buckets, "a")
        if adam_plan is None:
            return None

        nr_rm = None
        nr_shape = None
        nr_sharded = False
        nr_sh_shape = None
        if nr_tile > 0:
            nr_pad_tiles = ((nr_tile + row_q_tiles - 1) // row_q_tiles) * row_q_tiles
            nr_rows = (nr_pad_tiles // c_tiles) * TILE
            nr_shape = (1, 1, nr_rows, cols)
            nr_packed = ttnn.allocate_tensor_on_device(
                ttnn.Shape(list(nr_shape)),
                ttnn.float32,
                ttnn.TILE_LAYOUT,
                dev,
                ttnn.DRAM_MEMORY_CONFIG,
            )
            if not tile_pack_unpack_eligible(nr_packed, nr_chk):
                ttnn.deallocate(nr_packed)
                return None
            if nr_pad_tiles > nr_tile:
                nr_entries.append((None, nr_tile, nr_pad_tiles - nr_tile))
            gather_pack_tiles_f32(nr_entries, nr_packed)
            if self.world > 1:
                # Keep 1/world shard per chip (RS only, skipping pre-D2H AG) so D2H + H2D transfer
                # 1x bytes in parallel across all chips instead of 1-chip read_rep0 + 32x put_replicated.
                nr_rs = self._reduce_scatter_2d_fast(nr_packed, scale=self.reducer.scale)
                ttnn.deallocate(nr_packed)
                nr_rm, owns_rm = prepare_sharded_rm(nr_rs, as_bf16=False)
                if owns_rm:
                    ttnn.deallocate(nr_rs)
                nr_sharded = True
                nr_sh_shape = (self.world, 1, nr_rows // self.world, cols)
            else:
                nr_red = self._all_reduce_2d_fast(nr_packed, scale=self.reducer.scale)
                ttnn.deallocate(nr_packed)
                nr_rm = ttnn.to_layout(nr_red, ttnn.ROW_MAJOR_LAYOUT)
                ttnn.deallocate(nr_red)

        rep_rm = None
        rep_shape = None
        rep_sharded = False
        if rep_tile > 0:
            rep_q_tiles = row_q_tiles if self.world > 1 else c_tiles
            rep_pad_tiles = ((rep_tile + rep_q_tiles - 1) // rep_q_tiles) * rep_q_tiles
            rep_rows = (rep_pad_tiles // c_tiles) * TILE
            rep_shape = (1, 1, rep_rows, cols)
            rep_packed = ttnn.allocate_tensor_on_device(
                ttnn.Shape(list(rep_shape)),
                ttnn.float32,
                ttnn.TILE_LAYOUT,
                dev,
                ttnn.DRAM_MEMORY_CONFIG,
            )
            if not tile_pack_unpack_eligible(rep_packed, rep_chk):
                ttnn.deallocate(rep_packed)
                if nr_rm is not None:
                    ttnn.deallocate(nr_rm)
                return None
            if rep_pad_tiles > rep_tile:
                rep_entries.append((None, rep_tile, rep_pad_tiles - rep_tile))
            gather_pack_tiles_f32(rep_entries, rep_packed)
            rep_rm = ttnn.to_layout(rep_packed, ttnn.ROW_MAJOR_LAYOUT)
            ttnn.deallocate(rep_packed)
            rep_sharded = self.world > 1

        return {
            "muon_plan": muon_plan,
            "adam_plan": adam_plan,
            "nr_rm": nr_rm,
            "nr_shape": nr_shape,
            "nr_sharded": nr_sharded,
            "nr_sh_shape": nr_sh_shape,
            "rep_rm": rep_rm,
            "rep_shape": rep_shape,
            "rep_sharded": rep_sharded,
        }

    def _reduce_remaining_single_buffer_xhost_submit(self, prep: dict, host_ring) -> dict:
        """DMA single-buffer remaining grads (sharded across all chips for ``nr``) and submit to ``host_ring``."""
        import time as _time
        import torch
        import ttnn
        from .xhost import AsyncRingReducer

        t0 = _time.perf_counter()
        nr_tensor = None
        nr_arr = None
        nr_sz = 0
        rep_tensor = None
        rep_arr = None
        rep_sz = 0
        n_bytes = 0

        if prep["nr_rm"] is not None:
            if prep["nr_sharded"]:
                _rem_ht = getattr(self, "_xh_rem_nr_ht", None)
                _rem_buf = getattr(self, "_xh_rem_nr_buf", None)
                if _rem_ht is not None and _rem_buf is not None:
                    ttnn.copy_device_to_host_tensor(prep["nr_rm"], _rem_ht)
                    ttnn.deallocate(prep["nr_rm"])
                    nr_tensor = _rem_buf
                else:
                    from .mesh_dp import wrap_host_sharded_rm
                    _rem_alloc = (
                        (lambda shp, dt: host_ring.alloc_shared_tensor(("spmd_rem_nr",), shp, dt))
                        if hasattr(host_ring, "alloc_shared_tensor") else None
                    )
                    nr_tensor = finish_sharded_rm(
                        prep["nr_rm"],
                        self.device,
                        as_bf16=False,
                        out_buf=_rem_buf,
                        alloc_buf=_rem_alloc,
                        dealloc_rm=True,
                    )
                    self._xh_rem_nr_buf = nr_tensor
                    self._xh_rem_nr_ht = wrap_host_sharded_rm(nr_tensor, self.device, as_bf16=False)
                prep["nr_rm"] = None
            else:
                nr_tensor = read_rep0(prep["nr_rm"], self.device).detach().to(torch.float32).contiguous()
                ttnn.deallocate(prep["nr_rm"])
                prep["nr_rm"] = None
            nr_arr = nr_tensor.numpy()
            nr_sz = int(nr_arr.size)
            n_bytes += int(nr_arr.nbytes)

        if prep["rep_rm"] is not None:
            rep_tensor = read_rep0(prep["rep_rm"], self.device).detach().to(torch.float32).contiguous()
            ttnn.deallocate(prep["rep_rm"])
            prep["rep_rm"] = None
            rep_arr = rep_tensor.numpy()
            rep_sz = int(rep_arr.size)
            n_bytes += int(rep_arr.nbytes)

        d2h_s = _time.perf_counter() - t0

        is_async = isinstance(host_ring, AsyncRingReducer)
        nr_sync_res = None
        rep_sync_res = None
        if nr_sz > 0:
            if is_async:
                host_ring.submit("spmd_rem_nr", nr_arr, in_place=True)
            else:
                nr_sync_res = host_ring.allreduce_sum(nr_arr, in_place=True)
        if rep_sz > 0:
            if is_async:
                host_ring.submit("spmd_rem_rep", rep_arr, in_place=True)
            else:
                rep_sync_res = host_ring.allreduce_sum(rep_arr, in_place=True)

        prep["nr_sz"] = nr_sz
        prep["rep_sz"] = rep_sz
        prep["nr_tensor"] = nr_tensor
        prep["nr_arr"] = nr_arr
        prep["nr_sync_res"] = nr_sync_res
        prep["rep_tensor"] = rep_tensor
        prep["rep_arr"] = rep_arr
        prep["rep_sync_res"] = rep_sync_res
        prep["has_work"] = (nr_sz > 0) or (rep_sz > 0)
        prep["d2h_s"] = d2h_s
        prep["n_bytes"] = n_bytes
        return prep

    def _reduce_remaining_single_buffer_xhost_finish(
        self,
        state: dict,
        host_ring,
    ) -> Tuple[Tuple[list, list], float, float]:
        """Wait on ``spmd_rem_nr``/``spmd_rem_rep``, upload sharded + 2D AG on-device, and scatter into buckets."""
        import time as _time
        import numpy as np
        import torch
        import ttnn
        from ..rfd4.opt_fused import gather_pack_tiles_f32, scatter_unpack_tiles_f32
        from .xhost import AsyncRingReducer

        is_async = isinstance(host_ring, AsyncRingReducer)
        nr_sz = state["nr_sz"]
        rep_sz = state["rep_sz"]

        t0 = _time.perf_counter()
        nr_res = None
        rep_res = None
        if nr_sz > 0:
            nr_res = host_ring.wait("spmd_rem_nr") if is_async else state["nr_sync_res"]
        if rep_sz > 0:
            rep_res = host_ring.wait("spmd_rem_rep") if is_async else state["rep_sync_res"]
        t1 = _time.perf_counter()

        dev = self.device
        nr_dev = None
        rep_dev = None
        if nr_sz > 0:
            if state["nr_sharded"]:
                _nr_ht = getattr(self, "_xh_rem_nr_ht", None)
                if (
                    _nr_ht is not None
                    and state["nr_tensor"] is not None
                    and nr_res is state["nr_arr"]
                    and state["nr_tensor"] is getattr(self, "_xh_rem_nr_buf", None)
                ):
                    _nr_rm_dev = _nr_ht.to(dev)
                    nr_sh = ttnn.to_layout(_nr_rm_dev, ttnn.TILE_LAYOUT)
                    if nr_sh is not _nr_rm_dev:
                        ttnn.deallocate(_nr_rm_dev)
                else:
                    if state["nr_tensor"] is not None and nr_res is state["nr_arr"]:
                        t_nr = state["nr_tensor"]
                    else:
                        t_nr = torch.from_numpy(np.ascontiguousarray(nr_res)).reshape(state["nr_sh_shape"])
                    nr_sh = put_sharded(t_nr, dev, dtype=ttnn.float32)
                nr_dev = self._all_gather_2d_fast(nr_sh, deallocate_input=True, axis1_first=False)
            else:
                t_nr = torch.from_numpy(np.ascontiguousarray(nr_res).reshape(state["nr_shape"]))
                nr_dev = put_replicated(t_nr, dev, dtype=ttnn.float32)
        if rep_sz > 0:
            if state["rep_sharded"]:
                _, _, rep_rows, rep_cols = state["rep_shape"]
                if state["rep_tensor"] is not None and rep_res is state["rep_arr"]:
                    t_rep_base = state["rep_tensor"]
                else:
                    t_rep_base = torch.from_numpy(np.ascontiguousarray(rep_res))
                t_rep_sh = t_rep_base.reshape(self.world, 1, rep_rows // self.world, rep_cols)
                rep_sh = put_sharded(t_rep_sh, dev, dtype=ttnn.float32)
                rep_dev = self._all_gather_2d_fast(rep_sh, deallocate_input=True, axis1_first=True)
            else:
                t_rep = torch.from_numpy(np.ascontiguousarray(rep_res).reshape(state["rep_shape"]))
                rep_dev = put_replicated(t_rep, dev, dtype=ttnn.float32)

        nr_scatter: List[Tuple[object, int, int]] = []
        rep_scatter: List[Tuple[object, int, int]] = []
        mix_temps: Dict[Tuple[int, int], object] = {}

        def _alloc_buckets(plan, tag_base: int):
            out = []
            for p_idx, (mode, bk, flags, bk_off, aux_t, mix_slots) in enumerate(plan):
                if not any(flags):
                    out.append((bk, None, flags))
                    continue
                s0, m_d, n_d = bk.canon
                want_shp = (bk.k * s0, m_d, n_d)
                p_buf = self._rem_grad_bufs.get(id(bk))
                if (
                    p_buf is not None
                    and p_buf.is_allocated()
                    and tuple(int(d) for d in p_buf.shape) == want_shp
                ):
                    g_b = p_buf
                else:
                    g_b = ttnn.allocate_tensor_on_device(
                        ttnn.Shape(list(want_shp)),
                        ttnn.float32,
                        ttnn.TILE_LAYOUT,
                        dev,
                        ttnn.DRAM_MEMORY_CONFIG,
                    )
                if mode == "nr":
                    nr_scatter.append((g_b, bk_off, aux_t))
                    out.append((bk, g_b, flags))
                elif mode == "rep":
                    rep_scatter.append((g_b, bk_off, aux_t))
                    out.append((bk, g_b, flags))
                else:
                    for i_nm, kind, t_off, nt in mix_slots:
                        tmp = ttnn.allocate_tensor_on_device(
                            ttnn.Shape([s0, m_d, n_d]),
                            ttnn.float32,
                            ttnn.TILE_LAYOUT,
                            dev,
                            ttnn.DRAM_MEMORY_CONFIG,
                        )
                        mix_temps[(tag_base + p_idx, i_nm)] = tmp
                        if kind == "rep":
                            rep_scatter.append((tmp, t_off, nt))
                        else:
                            nr_scatter.append((tmp, t_off, nt))
                    out.append((bk, g_b, flags))
            return out

        packed_rem_muon = _alloc_buckets(state["muon_plan"], 0)
        packed_adam = _alloc_buckets(state["adam_plan"], 10000)

        if nr_dev is not None and nr_scatter:
            scatter_unpack_tiles_f32(nr_dev, nr_scatter)
        if rep_dev is not None and rep_scatter:
            scatter_unpack_tiles_f32(rep_dev, rep_scatter)
        if nr_dev is not None:
            ttnn.deallocate(nr_dev)
        if rep_dev is not None:
            ttnn.deallocate(rep_dev)

        for plan, out_list, tag_base in (
            (state["muon_plan"], packed_rem_muon, 0),
            (state["adam_plan"], packed_adam, 10000),
        ):
            for p_idx, (mode, bk, flags, _bk_off, bk_tiles_each, _mix_slots) in enumerate(plan):
                if mode != "mix" or not any(flags):
                    continue
                g_b = out_list[p_idx][1]
                entries = [
                    (mix_temps[(tag_base + p_idx, i_nm)] if ok else None, i_nm * bk_tiles_each, bk_tiles_each)
                    for i_nm, ok in enumerate(flags)
                ]
                gather_pack_tiles_f32(entries, g_b)

        for tmp in mix_temps.values():
            if tmp.is_allocated():
                ttnn.deallocate(tmp)

        t2 = _time.perf_counter()
        return (packed_rem_muon, packed_adam), (t1 - t0), (t2 - t1)

    def _read_gnorm_vectors(self, sh_sq, rem_sq):
        """Read sharded-Muon and remaining per-param squared norms in ONE chip-0 D2H transfer.

        Gathers the tiny ``[N_sh, 1, 1]`` axis-0 sharded norm vector across ``cluster_axis=0``
        (Ethernet Ring/Linear), concatenates ``rem_sq`` if present, and executes a single
        ``read_rep0`` instead of ``rm + 1`` sequential D2H transfers (100% bit-exact).
        """
        import ttnn
        from .ccl import _safe_dealloc

        rm, _cm = self.mshape
        if (
            rm > 1
            and self.muon_sharder is not None
            and hasattr(ttnn, "all_gather")
            and hasattr(ttnn, "Topology")
        ):
            n_sh = int(sh_sq.shape[0])
            topo0 = (
                ttnn.Topology.Ring
                if (rm == self.full_shape[0] and self.muon_sharder.ag_ring and not self.muon_sharder.force_linear)
                else ttnn.Topology.Linear
            )
            sh4 = ttnn.reshape(sh_sq, [1, n_sh, 1, 1])
            g0 = ttnn.all_gather(sh4, dim=0, cluster_axis=0, topology=topo0, num_links=1)
            _safe_dealloc(sh4, keep=sh_sq)
            g0f = ttnn.reshape(g0, [rm * n_sh, 1, 1])
            _safe_dealloc(g0, keep=g0f)
            if rem_sq is not None:
                joined = ttnn.concat([g0f, rem_sq], dim=0)
                vals = read_rep0(joined, self.device).float().numpy().reshape(-1)
                ttnn.deallocate(joined)
                ttnn.deallocate(g0f)
                sh_arr = vals[:rm * n_sh].reshape(rm, n_sh)
                return [sh_arr[r] for r in range(rm)], vals[rm * n_sh:]
            vals = read_rep0(g0f, self.device).float().numpy().reshape(-1)
            ttnn.deallocate(g0f)
            sh_arr = vals.reshape(rm, n_sh)
            return [sh_arr[r] for r in range(rm)], None

        row_vecs = read_axis0_vectors(sh_sq, self.mshape, self.device)
        rem_vals = (
            read_rep0(rem_sq, self.device).float().numpy().reshape(-1)
            if rem_sq is not None else None
        )
        return row_vecs, rem_vals

    def _try_traced_gnorm_and_pack(
        self,
        tracer,
        ordered_slots: list,
        grad_shards: Mapping[Tuple[int, int], object],
        rem_grads: Mapping[str, object],
        dis: set,
        sh_names: frozenset,
    ):
        """Trace sharded-Muon grad norms + unsharded Muon/AdamW grad packing + norms in one MeshTrace.

        Returns ``(sh_sq_buf, packed_rem_muon, packed_adam, rem_sq_buf, rem_meta)`` on hit,
        or ``None`` on first-seen signature / disabled tracer so caller runs eager and seeds buffers.
        """
        if tracer is None or not getattr(tracer, "enabled", False) or not ordered_slots:
            return None
        if self._gnorm_sh_buf is None or not self._gnorm_sh_buf.is_allocated():
            return None

        import ttnn
        from .device_optim import (
            _concat_dim0_exact_f32,
            _safe_dealloc,
            _sum_sq_last2_exact_f32,
        )

        opt = self.base_opt
        inputs: List[object] = [grad_shards[slot.shape] for slot in ordered_slots]
        n_sh = len(inputs)

        rem_muon_bks = [bk for bk in opt._muon_buckets if not any(nm in sh_names for nm in bk.names)]
        adam_bks = list(opt._adam_buckets)

        pack_spec = []
        packed_rem_muon = []
        packed_adam = []
        rem_meta = []
        rem_sig_parts = []

        for kind, bks, out_list in (("muon", rem_muon_bks, packed_rem_muon), ("adam", adam_bks, packed_adam)):
            for idx, bk in enumerate(bks):
                flags = tuple((nm not in dis) and (rem_grads.get(nm) is not None) for nm in bk.names)
                if not any(flags):
                    out_list.append((bk, None, list(flags)))
                    rem_sig_parts.append((kind, idx, False))
                    continue
                pbuf = self._gnorm_pack_bufs.get((kind, idx))
                if pbuf is None or not pbuf.is_allocated():
                    return None
                pos_list = []
                for nm, ok in zip(bk.names, flags):
                    if ok:
                        pos_list.append(len(inputs))
                        inputs.append(rem_grads[nm])
                    else:
                        pos_list.append(-1)
                pack_spec.append((kind, idx, bk, flags, tuple(pos_list), pbuf))
                out_list.append((bk, pbuf, list(flags)))
                rem_meta.append((kind, bk, list(flags)))
                rem_sig_parts.append((kind, idx, True))

        rem_sig = tuple(rem_sig_parts)
        rem_buf = self._gnorm_rem_bufs.get(rem_sig) if rem_meta else None
        if rem_meta and (rem_buf is None or not rem_buf.is_allocated()):
            return None

        addr = self._buf_addr
        trace_key = (
            self._state_epoch,
            tuple(s.shape for s in ordered_slots),
            addr(self._gnorm_sh_buf),
            addr(rem_buf) if rem_buf is not None else 0,
            tuple((k, i, fl, addr(pb)) for k, i, _bk, fl, _pl, pb in pack_spec),
        )
        input_sig = tuple((tuple(int(d) for d in x.shape), x.dtype) for x in inputs)

        def _body(staged: Sequence[object]) -> None:
            sh_slices = [_sum_sq_last2_exact_f32(staged[i]) for i in range(n_sh)]
            if len(sh_slices) == 1:
                sh_j = sh_slices[0]
            else:
                sh_j = _concat_dim0_exact_f32(sh_slices)
                for s in sh_slices:
                    ttnn.deallocate(s)
            ttnn.copy(sh_j, self._gnorm_sh_buf)
            ttnn.deallocate(sh_j)

            rem_parts = []
            for _kind, _idx, bk, flags, pos_list, pbuf in pack_spec:
                s0, m, n_dim = bk.canon
                pieces = []
                owned = []
                z1 = None
                for ok, pos in zip(flags, pos_list):
                    if ok:
                        g = staged[pos]
                        p = ttnn.reshape(g, (s0, m, n_dim))
                        pieces.append(p)
                        owned.append((p, g))
                    else:
                        if z1 is None:
                            z1 = opt._bucket_zero1(bk)
                        pieces.append(z1)
                g_b = _concat_dim0_exact_f32(pieces)
                for p, orig in owned:
                    _safe_dealloc(p, keep=orig)
                ttnn.copy(g_b, pbuf)
                ttnn.deallocate(g_b)
                rem_parts.append(_sum_sq_last2_exact_f32(pbuf))

            if rem_parts:
                if len(rem_parts) == 1:
                    rem_j = rem_parts[0]
                else:
                    rem_j = _concat_dim0_exact_f32(rem_parts)
                    for p in rem_parts:
                        ttnn.deallocate(p)
                ttnn.copy(rem_j, rem_buf)
                ttnn.deallocate(rem_j)

        ran = tracer.run_in_place_trace(
            "gnorm_pack", trace_key, inputs, _body,
            warm_key="gnorm_pack", share_slots_key=input_sig,
        )
        if not ran:
            return None
        return self._gnorm_sh_buf, packed_rem_muon, packed_adam, rem_buf, rem_meta

    def _try_traced_gnorm_only(
        self,
        tracer,
        ordered_slots: list,
        grad_shards: Mapping[Tuple[int, int], object],
        packed_rem_muon: list,
        packed_adam: list,
    ):
        """Trace grad-norm sum-of-squares over sharded Muon + pre-packed reduced buckets (~30 inputs).

        Returns ``(sh_sq_buf, rem_sq_buf, rem_meta)`` on hit, or ``None`` on first-seen signature.
        """
        if tracer is None or not getattr(tracer, "enabled", False) or not ordered_slots:
            return None
        if self._gnorm_sh_buf is None or not self._gnorm_sh_buf.is_allocated():
            return None

        import ttnn
        from .device_optim import _concat_dim0_exact_f32, _sum_sq_last2_exact_f32

        inputs: List[object] = []
        sh_srcs: List[Tuple[bool, object]] = []
        sh_pers_addrs: List[int] = []
        for slot in ordered_slots:
            g_sh = grad_shards[slot.shape]
            if g_sh is self._sh_grad_bufs.get(slot.shape):
                sh_srcs.append((False, g_sh))
                sh_pers_addrs.append(self._buf_addr(g_sh))
            else:
                sh_srcs.append((True, len(inputs)))
                inputs.append(g_sh)
                sh_pers_addrs.append(0)

        rem_srcs: List[Tuple[bool, object]] = []
        rem_meta = []
        rem_sig_parts = []
        for kind, packed in (("muon", packed_rem_muon), ("adam", packed_adam)):
            for idx_b, (bk, g_b, flags) in enumerate(packed):
                if g_b is None:
                    rem_sig_parts.append((kind, idx_b, False, 0))
                    continue
                if g_b is self._rem_grad_bufs.get(id(bk)):
                    rem_srcs.append((False, g_b))
                    rem_sig_parts.append((kind, idx_b, True, self._buf_addr(g_b)))
                else:
                    rem_srcs.append((True, len(inputs)))
                    inputs.append(g_b)
                    rem_sig_parts.append((kind, idx_b, True, 0))
                rem_meta.append((kind, bk, flags))

        rem_sig_buf = tuple((k, i, has) for k, i, has, _a in rem_sig_parts)
        rem_buf = self._gnorm_rem_bufs.get(rem_sig_buf) if rem_meta else None
        if rem_meta and (rem_buf is None or not rem_buf.is_allocated()):
            return None

        addr = self._buf_addr
        trace_key = (
            "gnorm_only",
            self._state_epoch,
            tuple(s.shape for s in ordered_slots),
            tuple(sh_pers_addrs),
            addr(self._gnorm_sh_buf),
            addr(rem_buf) if rem_buf is not None else 0,
            tuple(rem_sig_parts),
        )
        input_sig = tuple((tuple(int(d) for d in x.shape), x.dtype) for x in inputs)

        def _body(staged: Sequence[object]) -> None:
            from ..rfd4.opt_fused import gather_pack_tiles_f32, tile_pack_unpack_eligible

            sh_slices = [
                _sum_sq_last2_exact_f32(staged[ref] if is_st else ref)
                for is_st, ref in sh_srcs
            ]
            if len(sh_slices) == 1:
                ttnn.copy(sh_slices[0], self._gnorm_sh_buf)
                ttnn.deallocate(sh_slices[0])
            elif tile_pack_unpack_eligible(self._gnorm_sh_buf, sh_slices):
                entries = []
                off = 0
                for s in sh_slices:
                    nt = int(s.shape[0])
                    entries.append((s, off, nt))
                    off += nt
                gather_pack_tiles_f32(entries, self._gnorm_sh_buf)
                for s in sh_slices:
                    ttnn.deallocate(s)
            else:
                sh_j = _concat_dim0_exact_f32(sh_slices)
                for s in sh_slices:
                    ttnn.deallocate(s)
                ttnn.copy(sh_j, self._gnorm_sh_buf)
                ttnn.deallocate(sh_j)

            if rem_srcs:
                rem_parts = [
                    _sum_sq_last2_exact_f32(staged[ref] if is_st else ref)
                    for is_st, ref in rem_srcs
                ]
                if len(rem_parts) == 1:
                    ttnn.copy(rem_parts[0], rem_buf)
                    ttnn.deallocate(rem_parts[0])
                elif tile_pack_unpack_eligible(rem_buf, rem_parts):
                    entries = []
                    off = 0
                    for p in rem_parts:
                        nt = int(p.shape[0])
                        entries.append((p, off, nt))
                        off += nt
                    gather_pack_tiles_f32(entries, rem_buf)
                    for p in rem_parts:
                        ttnn.deallocate(p)
                else:
                    rem_j = _concat_dim0_exact_f32(rem_parts)
                    for p in rem_parts:
                        ttnn.deallocate(p)
                    ttnn.copy(rem_j, rem_buf)
                    ttnn.deallocate(rem_j)

        ran = tracer.run_in_place_trace(
            "gnorm_only", trace_key, inputs, _body,
            warm_key="gnorm_only", share_slots_key=input_sig,
        )
        if not ran:
            return None
        return self._gnorm_sh_buf, rem_buf, rem_meta

    def _try_traced_opt_body(
        self,
        tracer,
        sh_slots: list,
        grad_shards: Mapping[Tuple[int, int], object],
        dev_grads: Mapping[str, object],
        packed_rem_muon: list,
        packed_adam: list,
        dis: set,
        *,
        clip_muon: float,
        lr_muon: float,
        clip_adam: float,
        lr_now: float,
        bc1: float,
        bc2: float,
        in_place_masters: bool,
    ) -> bool:
        """Execute Phase B + unsharded Muon + AdamW + EMA inside a single MeshTrace (Trace A)."""
        opt = self.base_opt
        mu = opt.muon
        has_ema = opt.ema is not None
        if not (
            tracer is not None
            and getattr(tracer, "enabled", False)
            and in_place_masters
            and bool(sh_slots)
            and all(s.shape in self.sh_mom for s in sh_slots)
            and (
                not has_ema
                or (
                    all(s.shape in self.sh_ema for s in sh_slots)
                    and opt.ema.n_averaged >= 1
                    and getattr(opt.ema, "_buckets", None) is not None
                    and all(bk.ema_b is not None for bk in opt.ema._buckets)
                )
            )
            and all((g_b is None) or (bk.state1_b is not None) for bk, g_b, _ in packed_rem_muon)
            and all(
                (not any(nm not in dis for nm in bk.names))
                or (g_b is None)
                or (bk.state1_b is not None and bk.state2_b is not None)
                for bk, g_b, _ in packed_adam
            )
        ):
            return False

        import torch
        import ttnn
        from .device_optim import _clone_exact_f32, newton_schulz_device
        from .mesh_dp import mesh_world
        from ..rfd4.opt_fused import (
            adamw_ema_eligible,
            adamw_ema_fused,
            muon_ema_eligible,
            muon_ema_fused,
            muon_momentum_eligible,
            muon_momentum_fused,
        )

        # Pack dynamic per-step scalars into ONE [S, 1, 1] replicated fp32 TILE tensor.
        # Layout: [clip_muon, decay_muon, clip_adam, inv_bc1, inv_bc2, lr_adam, decay_adam_only,
        #          step_scale(ratio_0), ..., step_scale(ratio_{R-1})]
        decay_muon = float(1.0 - lr_muon * mu.weight_decay)
        inv_bc1 = float(1.0 / bc1)
        inv_bc2 = float(1.0 / bc2)
        decay_adam_only = float(1.0 - lr_now * opt.weight_decay)
        ratio_idx: Dict[float, int] = {}
        scalar_vals: List[float] = [
            float(clip_muon),
            decay_muon,
            float(clip_adam),
            inv_bc1,
            inv_bc2,
            float(lr_now),
            decay_adam_only,
        ]
        for slot in sh_slots:
            r = float(mu.ratio(slot.shape))
            if r not in ratio_idx:
                ratio_idx[r] = len(scalar_vals)
                scalar_vals.append(float(-lr_muon * r))
        for bk, g_b, _ in packed_rem_muon:
            if g_b is not None:
                r = float(mu.ratio(bk.shape))
                if r not in ratio_idx:
                    ratio_idx[r] = len(scalar_vals)
                    scalar_vals.append(float(-lr_muon * r))

        rep_cls = getattr(ttnn, "ReplicateTensorToMesh", None)
        sc_kw = (
            {"mesh_mapper": rep_cls(self.device)}
            if (rep_cls is not None and mesh_world(self.device) > 1) else {}
        )
        scalars_dev = ttnn.from_torch(
            torch.tensor(scalar_vals, dtype=torch.float32).reshape(-1, 1, 1),
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            device=self.device,
            **sc_kw,
        )

        inputs: List[object] = [scalars_dev]
        sh_spec = []
        for slot in sh_slots:
            g_sh = grad_shards[slot.shape]
            if g_sh is self._sh_grad_bufs.get(slot.shape):
                g_ref = (False, g_sh)
                g_paddr = self._buf_addr(g_sh)
            else:
                g_ref = (True, len(inputs))
                inputs.append(g_sh)
                g_paddr = 0
            # Padding slots (i >= slot.k) stay zero-filled and are never read by gnorm,
            # AG_axis0 unpack, or host gathers, while muon_momentum_fused, newton_schulz_device,
            # and muon_ema_fused are independent per leading slice. Checking only real params
            # 0..slot.k-1 drops unnecessary padding masks and unlocks fused Muon kernels for all
            # 10 sharded buckets. When a real param IS disabled/missing (e.g. d=1 recycle params),
            # bind persistent cached masks directly (keyed by buffer address in trace_key) so
            # inputs/share_slots_key stay identical across d=1 and d>=2 (zero staging DRAM jump
            # and zero per-step H2D / async dealloc after non-blocking execute_trace).
            real_flags = tuple(
                (slot.names[i] not in dis) and (dev_grads.get(slot.names[i]) is not None)
                for i in range(slot.k)
            )
            if all(real_flags):
                m_pair = None
            else:
                fl_pad = real_flags + (False,) * (slot.k_pad - slot.k)
                m_pair = self._get_cached_sh_masks(slot, fl_pad)
            sh_spec.append((slot, g_ref, g_paddr, real_flags, m_pair))

        rem_muon_spec = []
        for idx, (bk, g_b, flags) in enumerate(packed_rem_muon):
            fl_t = tuple(bool(f) for f in flags)
            has_g = g_b is not None
            if not has_g:
                g_ref = None
                g_paddr = 0
            elif g_b is self._rem_grad_bufs.get(id(bk)):
                g_ref = (False, g_b)
                g_paddr = self._buf_addr(g_b)
            else:
                g_ref = (True, len(inputs))
                inputs.append(g_b)
                g_paddr = 0
            m_pair = None
            if has_g and not all(fl_t):
                m_pair = self._get_cached_masks("rem_muon", idx, fl_t, bk.canon[0])
            rem_muon_spec.append((bk, g_ref, g_paddr, fl_t, m_pair))

        adam_spec = []
        for idx, (bk, g_b, _flags) in enumerate(packed_adam):
            en_t = tuple(nm not in dis for nm in bk.names)
            has_g = g_b is not None
            has_s1 = bk.state1_b is not None
            if not has_g:
                g_ref = None
                g_paddr = 0
            elif g_b is self._rem_grad_bufs.get(id(bk)):
                g_ref = (False, g_b)
                g_paddr = self._buf_addr(g_b)
            else:
                g_ref = (True, len(inputs))
                inputs.append(g_b)
                g_paddr = 0
            m_pair = None
            if any(en_t) and not all(en_t):
                m_pair = self._get_cached_masks("adam", idx, en_t, bk.canon[0])
            adam_spec.append((bk, g_ref, g_paddr, en_t, has_s1, m_pair))

        # Key on epoch, active/enabled flags, and exact persistent buffer addresses.
        addr = self._buf_addr
        sh_addrs = tuple(
            (s.shape, real_flags,
             (addr(m_pair[0]), addr(m_pair[1])) if m_pair is not None else (0, 0),
             g_paddr,
             addr(self.sh_master[s.shape]), addr(self.sh_mom[s.shape]),
             addr(self.sh_ema[s.shape]) if has_ema else 0)
            for s, _g_ref, g_paddr, real_flags, m_pair in sh_spec
        )
        rm_key = tuple(
            (bk.shape, g_ref is not None, fl_t,
             (addr(m_pair[0]), addr(m_pair[1])) if m_pair is not None else (0, 0),
             g_paddr, addr(bk.master_b), addr(bk.state1_b),
             addr(bk.ema_b) if has_ema else 0,
             tuple(addr(opt.master[nm]) for nm in bk.names))
            for bk, g_ref, g_paddr, fl_t, m_pair in rem_muon_spec
        )
        ad_key = tuple(
            (bk.shape, g_ref is not None, en_t, has_s1,
             (addr(m_pair[0]), addr(m_pair[1])) if m_pair is not None else (0, 0),
             g_paddr, addr(bk.master_b),
             addr(bk.state1_b), addr(bk.state2_b),
             addr(bk.ema_b) if has_ema else 0,
             tuple(addr(opt.master[nm]) for nm in bk.names))
            for bk, g_ref, g_paddr, en_t, has_s1, m_pair in adam_spec
        )
        trace_key = (
            self._state_epoch,
            has_ema,
            len(scalar_vals),
            opt.ns_mode,
            mu.ns_steps,
            tuple(mu.ns_coefficients),
            sh_addrs,
            rm_key,
            ad_key,
        )

        one_minus_mu = float(1.0 - mu.momentum)
        b1, b2 = float(opt.beta1), float(opt.beta2)
        om1, om2 = float(1.0 - b1), float(1.0 - b2)
        wd_adam = float(opt.weight_decay)
        eps_adam = float(opt.eps)
        ema_decay_f = float(opt.ema.decay) if has_ema else 0.999
        ema_w = float(1.0 - opt.ema.decay) if has_ema else 0.0

        def _body(staged: Sequence[object]) -> None:
            sc_vec = staged[0]
            sc_cache: Dict[int, object] = {}
            ema_done: set[int] = set()

            def _sc(i: int):
                t = sc_cache.get(i)
                if t is None:
                    t = ttnn.slice(sc_vec, [i, 0, 0], [i + 1, 1, 1])
                    sc_cache[i] = t
                return t

            clip_m_t = _sc(0)
            decay_m_t = _sc(1)
            clip_a_t = _sc(2)
            inv_bc1_t = _sc(3)
            inv_bc2_t = _sc(4)
            lr_a_t = _sc(5)
            decay_a_only_t = _sc(6)

            # 1. Sharded Muon buckets (1/rm): momentum -> NS -> master -> EMA, all in-place.
            for slot, g_ref, _g_paddr, _real_flags, m_pair in sh_spec:
                shp = slot.shape
                g_sh = staged[g_ref[1]] if g_ref[0] else g_ref[1]
                m_prev = self.sh_mom[shp]
                w_prev = self.sh_master[shp]
                has_mask = m_pair is not None

                if (not has_mask) and muon_momentum_eligible(g_sh, m_prev, scalars=sc_vec):
                    u_b = muon_momentum_fused(
                        g_sh,
                        m_prev,
                        momentum=float(mu.momentum),
                        nesterov=bool(mu.nesterov),
                        scalars=sc_vec,
                        clip_idx=0,
                    )
                else:
                    g_eff = ttnn.multiply(g_sh, clip_m_t)
                    diff = ttnn.subtract(g_eff, m_prev)
                    scaled = ttnn.multiply(diff, one_minus_mu)
                    ttnn.deallocate(diff)
                    if not has_mask:
                        ttnn.add(m_prev, scaled, output_tensor=m_prev)
                        ttnn.deallocate(scaled)
                    else:
                        buf_cand = ttnn.add(m_prev, scaled)
                        ttnn.deallocate(scaled)
                        ma, mi = m_pair
                        p1 = ttnn.multiply(buf_cand, ma)
                        p2 = ttnn.multiply(m_prev, mi)
                        ttnn.deallocate(buf_cand)
                        ttnn.add(p1, p2, output_tensor=m_prev)
                        ttnn.deallocate(p1)
                        ttnn.deallocate(p2)

                    if mu.nesterov:
                        d2 = ttnn.subtract(m_prev, g_eff)
                        s2 = ttnn.multiply(d2, one_minus_mu)
                        ttnn.deallocate(d2)
                        u_b = ttnn.subtract(m_prev, s2)
                        ttnn.deallocate(s2)
                    else:
                        u_b = _clone_exact_f32(m_prev)
                    ttnn.deallocate(g_eff)

                o_b = newton_schulz_device(
                    u_b,
                    steps=mu.ns_steps,
                    coeffs=mu.ns_coefficients,
                    eps=mu.eps,
                    mode=opt.ns_mode,
                )
                ttnn.deallocate(u_b)

                r_idx = ratio_idx[float(mu.ratio(shp))]
                e_prev = self.sh_ema[shp] if has_ema else None
                if (not has_mask) and muon_ema_eligible(w_prev, o_b, ema=e_prev, scalars=sc_vec):
                    muon_ema_fused(
                        w_prev,
                        o_b,
                        ema=e_prev,
                        ema_decay=ema_decay_f,
                        scalars=sc_vec,
                        scalar_indices=(1, r_idx),
                    )
                    ttnn.deallocate(o_b)
                else:
                    step_sc_t = _sc(r_idx)
                    t2 = ttnn.multiply(o_b, step_sc_t)
                    ttnn.deallocate(o_b)
                    t1 = ttnn.multiply(w_prev, decay_m_t)
                    if not has_mask:
                        ttnn.add(t1, t2, output_tensor=w_prev)
                        ttnn.deallocate(t1)
                        ttnn.deallocate(t2)
                    else:
                        w_cand = ttnn.add(t1, t2)
                        ttnn.deallocate(t1)
                        ttnn.deallocate(t2)
                        ma, mi = m_pair
                        p1 = ttnn.multiply(w_cand, ma)
                        p2 = ttnn.multiply(w_prev, mi)
                        ttnn.deallocate(w_cand)
                        ttnn.add(p1, p2, output_tensor=w_prev)
                        ttnn.deallocate(p1)
                        ttnn.deallocate(p2)

                    if has_ema:
                        ediff = ttnn.subtract(w_prev, e_prev)
                        esc = ttnn.multiply(ediff, ema_w)
                        ttnn.deallocate(ediff)
                        ttnn.add(e_prev, esc, output_tensor=e_prev)
                        ttnn.deallocate(esc)

            # 2. Remaining unsharded Muon buckets (in-place).
            for bk, g_ref, _g_paddr, fl_t, m_pair in rem_muon_spec:
                if g_ref is None:
                    continue
                g_b = staged[g_ref[1]] if g_ref[0] else g_ref[1]
                all_active = all(fl_t)

                if all_active and muon_momentum_eligible(g_b, bk.state1_b, scalars=sc_vec):
                    u_b = muon_momentum_fused(
                        g_b,
                        bk.state1_b,
                        momentum=float(mu.momentum),
                        nesterov=bool(mu.nesterov),
                        scalars=sc_vec,
                        clip_idx=0,
                    )
                else:
                    g_eff = ttnn.multiply(g_b, clip_m_t)
                    diff = ttnn.subtract(g_eff, bk.state1_b)
                    scaled = ttnn.multiply(diff, one_minus_mu)
                    ttnn.deallocate(diff)
                    if all_active:
                        ttnn.add(bk.state1_b, scaled, output_tensor=bk.state1_b)
                        ttnn.deallocate(scaled)
                    else:
                        buf_cand = ttnn.add(bk.state1_b, scaled)
                        ttnn.deallocate(scaled)
                        ma, mi = m_pair
                        p1 = ttnn.multiply(buf_cand, ma)
                        p2 = ttnn.multiply(bk.state1_b, mi)
                        ttnn.deallocate(buf_cand)
                        ttnn.add(p1, p2, output_tensor=bk.state1_b)
                        ttnn.deallocate(p1)
                        ttnn.deallocate(p2)

                    if mu.nesterov:
                        d2 = ttnn.subtract(bk.state1_b, g_eff)
                        s2 = ttnn.multiply(d2, one_minus_mu)
                        ttnn.deallocate(d2)
                        u_b = ttnn.subtract(bk.state1_b, s2)
                        ttnn.deallocate(s2)
                    else:
                        u_b = _clone_exact_f32(bk.state1_b)
                    ttnn.deallocate(g_eff)

                o_b = newton_schulz_device(
                    u_b,
                    steps=mu.ns_steps,
                    coeffs=mu.ns_coefficients,
                    eps=mu.eps,
                    mode=opt.ns_mode,
                )
                ttnn.deallocate(u_b)

                r_idx = ratio_idx[float(mu.ratio(bk.shape))]
                e_b = bk.ema_b if has_ema else None
                if all_active and muon_ema_eligible(bk.master_b, o_b, ema=e_b, scalars=sc_vec):
                    muon_ema_fused(
                        bk.master_b,
                        o_b,
                        ema=e_b,
                        ema_decay=ema_decay_f,
                        scalars=sc_vec,
                        scalar_indices=(1, r_idx),
                    )
                    if has_ema:
                        ema_done.add(id(bk))
                    ttnn.deallocate(o_b)
                else:
                    step_sc_t = _sc(r_idx)
                    t1 = ttnn.multiply(bk.master_b, decay_m_t)
                    t2 = ttnn.multiply(o_b, step_sc_t)
                    ttnn.deallocate(o_b)
                    if all_active:
                        ttnn.add(t1, t2, output_tensor=bk.master_b)
                        ttnn.deallocate(t1)
                        ttnn.deallocate(t2)
                    else:
                        cand = ttnn.add(t1, t2)
                        ttnn.deallocate(t1)
                        ttnn.deallocate(t2)
                        ma, mi = m_pair
                        p1 = ttnn.multiply(cand, ma)
                        p2 = ttnn.multiply(bk.master_b, mi)
                        ttnn.deallocate(cand)
                        ttnn.add(p1, p2, output_tensor=bk.master_b)
                        ttnn.deallocate(p1)
                        ttnn.deallocate(p2)

                self._unpack_bucket_master_fast(opt, bk)

            # 3. AdamW buckets (in-place).
            for bk, g_ref, _g_paddr, en_t, has_s1, m_pair in adam_spec:
                if not any(en_t):
                    continue
                all_enabled = all(en_t)
                if g_ref is None and not has_s1 and wd_adam == 0.0:
                    continue

                g_b = None if g_ref is None else (staged[g_ref[1]] if g_ref[0] else g_ref[1])
                e_b = bk.ema_b if has_ema else None
                if (
                    g_b is not None
                    and all_enabled
                    and has_s1
                    and adamw_ema_eligible(
                        bk.master_b, g_b, bk.state1_b, bk.state2_b,
                        ema=e_b, scalars=sc_vec,
                    )
                ):
                    adamw_ema_fused(
                        bk.master_b,
                        g_b,
                        bk.state1_b,
                        bk.state2_b,
                        ema=e_b,
                        beta1=b1,
                        beta2=b2,
                        eps=eps_adam,
                        wd=wd_adam,
                        ema_decay=ema_decay_f,
                        scalars=sc_vec,
                        scalar_indices=(2, 3, 4, 5),
                    )
                    if has_ema:
                        ema_done.add(id(bk))
                    self._unpack_bucket_master_fast(opt, bk)
                    continue

                if g_b is None:
                    if has_s1:
                        if all_enabled:
                            ttnn.multiply(bk.state1_b, b1, output_tensor=bk.state1_b)
                            ttnn.multiply(bk.state2_b, b2, output_tensor=bk.state2_b)
                        else:
                            m_cand = ttnn.multiply(bk.state1_b, b1)
                            v_cand = ttnn.multiply(bk.state2_b, b2)
                            ma, mi = m_pair
                            m1 = ttnn.multiply(m_cand, ma)
                            m2 = ttnn.multiply(bk.state1_b, mi)
                            v1 = ttnn.multiply(v_cand, ma)
                            v2 = ttnn.multiply(bk.state2_b, mi)
                            ttnn.deallocate(m_cand)
                            ttnn.deallocate(v_cand)
                            ttnn.add(m1, m2, output_tensor=bk.state1_b)
                            ttnn.add(v1, v2, output_tensor=bk.state2_b)
                            ttnn.deallocate(m1)
                            ttnn.deallocate(m2)
                            ttnn.deallocate(v1)
                            ttnn.deallocate(v2)
                else:
                    g_eff = ttnn.multiply(g_b, clip_a_t)
                    g2 = ttnn.square(g_eff)
                    mb = ttnn.multiply(bk.state1_b, b1)
                    mg = ttnn.multiply(g_eff, om1)
                    vb = ttnn.multiply(bk.state2_b, b2)
                    vg = ttnn.multiply(g2, om2)
                    ttnn.deallocate(g2)
                    ttnn.deallocate(g_eff)
                    if all_enabled:
                        ttnn.add(mb, mg, output_tensor=bk.state1_b)
                        ttnn.add(vb, vg, output_tensor=bk.state2_b)
                        ttnn.deallocate(mb)
                        ttnn.deallocate(mg)
                        ttnn.deallocate(vb)
                        ttnn.deallocate(vg)
                    else:
                        m_cand = ttnn.add(mb, mg)
                        v_cand = ttnn.add(vb, vg)
                        ttnn.deallocate(mb)
                        ttnn.deallocate(mg)
                        ttnn.deallocate(vb)
                        ttnn.deallocate(vg)
                        ma, mi = m_pair
                        m1 = ttnn.multiply(m_cand, ma)
                        m2 = ttnn.multiply(bk.state1_b, mi)
                        v1 = ttnn.multiply(v_cand, ma)
                        v2 = ttnn.multiply(bk.state2_b, mi)
                        ttnn.deallocate(m_cand)
                        ttnn.deallocate(v_cand)
                        ttnn.add(m1, m2, output_tensor=bk.state1_b)
                        ttnn.add(v1, v2, output_tensor=bk.state2_b)
                        ttnn.deallocate(m1)
                        ttnn.deallocate(m2)
                        ttnn.deallocate(v1)
                        ttnn.deallocate(v2)

                if not has_s1:
                    if all_enabled:
                        ttnn.multiply(bk.master_b, decay_a_only_t, output_tensor=bk.master_b)
                    else:
                        cand = ttnn.multiply(bk.master_b, decay_a_only_t)
                        ma, mi = m_pair
                        p1 = ttnn.multiply(cand, ma)
                        p2 = ttnn.multiply(bk.master_b, mi)
                        ttnn.deallocate(cand)
                        ttnn.add(p1, p2, output_tensor=bk.master_b)
                        ttnn.deallocate(p1)
                        ttnn.deallocate(p2)
                else:
                    m_hat = ttnn.multiply(bk.state1_b, inv_bc1_t)
                    v_hat = ttnn.multiply(bk.state2_b, inv_bc2_t)
                    sqv = ttnn.sqrt(v_hat)
                    ttnn.deallocate(v_hat)
                    den = ttnn.add(sqv, eps_adam)
                    ttnn.deallocate(sqv)
                    ratio = ttnn.divide(m_hat, den)
                    ttnn.deallocate(m_hat)
                    ttnn.deallocate(den)
                    if wd_adam != 0.0:
                        wd_term = ttnn.multiply(bk.master_b, wd_adam)
                        comb = ttnn.add(ratio, wd_term)
                        ttnn.deallocate(ratio)
                        ttnn.deallocate(wd_term)
                        ratio = comb
                    upd = ttnn.multiply(ratio, lr_a_t)
                    ttnn.deallocate(ratio)
                    if all_enabled:
                        ttnn.subtract(bk.master_b, upd, output_tensor=bk.master_b)
                        ttnn.deallocate(upd)
                    else:
                        cand = ttnn.subtract(bk.master_b, upd)
                        ttnn.deallocate(upd)
                        ma, mi = m_pair
                        p1 = ttnn.multiply(cand, ma)
                        p2 = ttnn.multiply(bk.master_b, mi)
                        ttnn.deallocate(cand)
                        ttnn.add(p1, p2, output_tensor=bk.master_b)
                        ttnn.deallocate(p1)
                        ttnn.deallocate(p2)

                self._unpack_bucket_master_fast(opt, bk)

            # 4. Non-sharded EMA buckets not already updated by fused AdamW/Muon kernels.
            if has_ema:
                for bk in opt.ema._buckets:
                    if id(bk) in ema_done:
                        continue
                    e = bk.ema_b
                    ediff = ttnn.subtract(bk.master_b, e)
                    esc = ttnn.multiply(ediff, ema_w)
                    ttnn.deallocate(ediff)
                    ttnn.add(e, esc, output_tensor=e)
                    ttnn.deallocate(esc)

            for t in sc_cache.values():
                ttnn.deallocate(t)

        input_sig = tuple((tuple(x.shape), x.dtype) for x in inputs)
        # Separate warm_key whenever a variant introduces masked or missing-grad fallback paths
        # (e.g. d=1 skipping recycle params after d>=2 warmed only the all-active fused path) so
        # first encounter warms fallback kernels eagerly instead of refusing trace capture.
        warm_sig = (
            "opt_body",
            tuple(m_pair is not None for _s, _gr, _ga, _rf, m_pair in sh_spec),
            tuple((g_ref is not None, m_pair is not None) for _bk, g_ref, _ga, _fl, m_pair in rem_muon_spec),
            tuple((g_ref is not None, m_pair is not None) for _bk, g_ref, _ga, _en, _s1, m_pair in adam_spec),
        )
        ran = tracer.run_in_place_trace(
            "opt_body", trace_key, inputs, _body,
            warm_key=warm_sig, share_slots_key=input_sig,
        )
        # Defer deallocating scalars_dev by one step so its DRAM address is never reused
        # while CQ 0 is still executing ttnn.copy(scalars_dev, slot) + non-blocking opt_body.
        prev_sc = getattr(self, "_prev_opt_scalars_dev", None)
        if prev_sc is not None and prev_sc.is_allocated():
            ttnn.deallocate(prev_sc)
        self._prev_opt_scalars_dev = scalars_dev
        if not ran:
            return False

        if has_ema:
            opt.ema.n_averaged += 1
        keep_sh = {id(t) for t in self._sh_grad_bufs.values()}
        for slot in sh_slots:
            g_sh = grad_shards[slot.shape]
            if id(g_sh) not in keep_sh and g_sh.is_allocated():
                ttnn.deallocate(g_sh)
        keep_packed = {id(t) for t in self._gnorm_pack_bufs.values()} | {
            id(t) for t in self._rem_grad_bufs.values()
        }
        for _bk, g_b, _flags in packed_rem_muon:
            if g_b is not None and id(g_b) not in keep_packed and g_b.is_allocated():
                ttnn.deallocate(g_b)
        for _bk, g_b, _flags in packed_adam:
            if g_b is not None and id(g_b) not in keep_packed and g_b.is_allocated():
                ttnn.deallocate(g_b)
        return True

    def _xhost_reduce_replicated(
        self,
        grads: Mapping[str, object],
        keys: Sequence[str],
        host_ring,
        *,
        orig_grads: Mapping[str, object] = (),
        buckets: int = 4,
    ) -> Dict[str, object]:
        """All-reduce replicated MeshDevice gradients across ``host_ring`` in deterministic key order.

        Keys missing from ``grads`` (or ``None``) are zero-filled before reduction so every host
        exchanges identical byte lengths even when a parameter had no local gradient on one Galaxy.
        """
        import numpy as np
        import torch
        import ttnn
        from .device_optim import _safe_dealloc
        from .xhost import AsyncRingReducer, reduce_named_arrays

        if not keys or host_ring is None or host_ring.world <= 1:
            return dict(grads)
        opt = self.base_opt
        orig = orig_grads if isinstance(orig_grads, Mapping) else {}
        host_arrs: Dict[str, Optional[np.ndarray]] = {}
        shapes: Dict[str, tuple[int, ...]] = {}
        for nm in keys:
            shapes[nm] = tuple(int(d) for d in opt.shapes[nm])
            g = grads.get(nm)
            if g is not None:
                host_arrs[nm] = read_rep0(g, self.device).detach().to(torch.float32).contiguous().numpy()
            else:
                host_arrs[nm] = None
        n_b = buckets if isinstance(host_ring, AsyncRingReducer) else 1
        reduced = reduce_named_arrays(host_ring, host_arrs, shapes, keys=keys, buckets=n_b)
        out = dict(grads)
        for nm in keys:
            old = out.get(nm)
            t_cpu = torch.from_numpy(reduced[nm])
            out[nm] = put_replicated(t_cpu, self.device, dtype=ttnn.float32)
            if old is not None and old is not orig.get(nm):
                _safe_dealloc(old)
        return out

    def step(
        self,
        dev_grads: Mapping[str, object],
        *,
        disabled: Collection[str] = (),
        free_grads: bool = False,
        skip_reduce_for_broken_arm: bool = False,
        profile_sync: bool = False,
        in_place_masters: bool = False,
        free_skip: Optional[set] = None,
        tracer=None,
        host_ring=None,
        ring_dtype: str = "fp32",
        skip_nonfinite: bool = True,
        on_xhost_idle=None,
    ) -> dict:
        """Run one synchronized SPMD optimizer step on ``MeshDevice``."""
        import time as _time
        import ttnn

        skip = set(free_skip) if free_skip is not None else ()

        if not self.use_zero1_muon:
            from .xhost import RingPeerError, sync_step_commit
            sync_s = 0.0
            xhost_sync_s = 0.0
            use_xh = host_ring is not None and host_ring.world > 1 and not skip_reduce_for_broken_arm
            if skip_reduce_for_broken_arm:
                rfn = None
            elif profile_sync or use_xh:
                def rfn(g):
                    nonlocal sync_s, xhost_sync_s
                    if profile_sync:
                        ttnn.synchronize_device(self.device)
                        _ts0 = _time.time()
                    out = self.reducer(g)
                    if profile_sync:
                        ttnn.synchronize_device(self.device)
                        sync_s += _time.time() - _ts0
                    if use_xh:
                        ttnn.synchronize_device(self.device)
                        _xh0 = _time.time()
                        all_keys = sorted(self.base_opt.shapes)
                        out = self._xhost_reduce_replicated(out, all_keys, host_ring, orig_grads=g)
                        # Two-phase commit across active hosts BEFORE base_opt.step mutates state.
                        sync_step_commit(True, host_ring, break_reduce=False)
                        ttnn.synchronize_device(self.device)
                        xhost_sync_s += _time.time() - _xh0
                    return out
            else:
                rfn = self.reducer
            step_kw = dict(reduce_fn=rfn, disabled=disabled, free_grads=free_grads)
            if in_place_masters:
                step_kw["in_place_masters"] = True
            if skip:
                step_kw["free_skip"] = skip
            try:
                info = self.base_opt.step(dev_grads, **step_kw)
            except RingPeerError:
                if free_grads:
                    for nm, g in dev_grads.items():
                        if g is not None and g.is_allocated() and nm not in skip:
                            ttnn.deallocate(g)
                raise
            if profile_sync:
                info["sync_s"] = round(sync_s, 5)
            if use_xh:
                info["xhost_sync_s"] = round(xhost_sync_s, 5)
            return info

        import numpy as np
        from .device_optim import (
            _clone_exact_f32,
            _concat_dim0_exact_f32,
            _safe_dealloc,
            _slice_exact_f32,
            _sum_sq_last2_exact_f32,
            newton_schulz_device,
        )

        assert self.muon_sharder is not None and self.muon_plan is not None
        opt = self.base_opt
        dis = set(disabled)
        sh_names = self.muon_plan.sharded_names
        sync_s = 0.0
        xhost_sync_s = 0.0
        xhost_phase: Optional[Dict[str, float]] = {} if profile_sync else None
        opt_phase: Optional[Dict[str, float]] = {} if profile_sync else None

        # 1. Phase A: RS_2D -> AG_ax1 for sharded Muon + exact 2D all-reduce for remaining params.
        if profile_sync:
            ttnn.synchronize_device(self.device)
            _ts0 = _time.time()
        prepacked_rem = None
        grad_shards = {}
        rem_grads = {}
        packed_rem_muon = []
        packed_adam = []

        def _cleanup_step_temps() -> None:
            keep_sh = {id(t) for t in getattr(self, "_sh_grad_bufs", {}).values()}
            for g_sh in grad_shards.values():
                if g_sh is not None and id(g_sh) not in keep_sh and g_sh.is_allocated():
                    ttnn.deallocate(g_sh)
            keep_packed = {id(t) for t in getattr(self, "_gnorm_pack_bufs", {}).values()} | {
                id(t) for t in getattr(self, "_rem_grad_bufs", {}).values()
            }
            for _bk, g_b, _flags in packed_rem_muon:
                if g_b is not None and id(g_b) not in keep_packed and g_b.is_allocated():
                    ttnn.deallocate(g_b)
            for _bk, g_b, _flags in packed_adam:
                if g_b is not None and id(g_b) not in keep_packed and g_b.is_allocated():
                    ttnn.deallocate(g_b)
            if not skip_reduce_for_broken_arm:
                for nm, g in rem_grads.items():
                    if g is not None and g is not dev_grads.get(nm):
                        _safe_dealloc(g)
            if free_grads:
                for nm, g in dev_grads.items():
                    if g is not None and g.is_allocated() and nm not in skip:
                        ttnn.deallocate(g)

        from .xhost import RingPeerError, sync_step_commit
        if skip_reduce_for_broken_arm:
            # Deliberate broken arm for G5 verification: drop cross-rank reduction on sharded Muon.
            grad_shards = {}
            for wg in self.muon_plan.width_groups:
                for slot in wg.buckets:
                    pieces = []
                    owned = []
                    for j in range(slot.k_shard):
                        nm = slot.names[j] if j < slot.k else None
                        g = dev_grads.get(nm) if (nm and nm not in dis) else None
                        if g is not None:
                            p = ttnn.reshape(g, [1, slot.m, slot.cols])
                            pieces.append(p)
                            owned.append((p, g))
                        else:
                            z = ttnn.zeros(
                                [1, slot.m, slot.cols], dtype=ttnn.float32,
                                layout=ttnn.TILE_LAYOUT, device=self.device,
                            )
                            pieces.append(z)
                            owned.append((z, None))
                    grad_shards[slot.shape] = _concat_dim0_exact_f32(pieces)
                    for p, orig in owned:
                        _safe_dealloc(p, keep=orig)
            rem_grads = {nm: g for nm, g in dev_grads.items() if nm not in sh_names}
        else:
            rem_in = {nm: g for nm, g in dev_grads.items() if nm not in sh_names}
            use_xh = host_ring is not None and host_ring.world > 1
            xhost_sync_s = 0.0
            if use_xh:
                import torch as _torch
                from .xhost import AsyncRingReducer
                as_bf16 = (str(ring_dtype).lower() == "bf16")
                _xh0 = _time.time()
                _ring_red0 = float(getattr(host_ring, "reduce_s", 0.0))
                if not hasattr(self, "_xh_wg_bufs"):
                    self._xh_wg_bufs = {}
                if not hasattr(self, "_xh_wg_ht"):
                    self._xh_wg_ht = {}
                _xh_wg_cache = getattr(self, "_xh_width_groups_by_dt", None)
                if _xh_wg_cache is None:
                    _xh_wg_cache = {}
                    self._xh_width_groups_by_dt = _xh_wg_cache
                xh_wgs = _xh_wg_cache.get(as_bf16)
                if xh_wgs is None:
                    # split_width_groups_for_xhost sizes chunks in fp32 bytes (4 B/elem); double
                    # the cap for bf16 (2 B/elem) so bf16 keeps the same ~96 MB wire chunking
                    # (4 chunks instead of 7 tiny chunks, cutting device drains + TCP barriers).
                    import os as _os
                    _wg_cap_mib = int(
                        _os.environ.get("TT_BIO_XHOST_WG_CAP_MIB", str(192 if as_bf16 else 96))
                        or (192 if as_bf16 else 96)
                    )
                    xh_wgs = split_width_groups_for_xhost(
                        self.muon_plan.width_groups, self.mshape,
                        max_chunk_bytes=max(32, _wg_cap_mib) * 1024 * 1024,
                    )
                    _xh_wg_cache[as_bf16] = xh_wgs

                # True 3-way pipelined xhost:
                # Drain cur_rm.cpu() on CQ 0 FIRST (so DMA[i] never blocks behind Device[i+1]),
                # immediately enqueue Device RS+cast+RM[i+1], then run 32-shard CPU copy[i] and
                # 100GbE TCP submit[i] in parallel with Device[i+1]:
                #   Device RS[i+1]  ||  CPU shard copy[i]  ||  100GbE TCP[0..i]
                # followed immediately by:
                #   100GbE TCP[i+1..]  ||  PCIe H2D[i] + Device AG_axis1[i]
                _t_rem_ccl0 = _time.perf_counter()
                _rem_single_prep = self._reduce_remaining_single_buffer_xhost_enqueue(
                    rem_in, dis, sh_names,
                )
                _t_rem_ccl1 = _time.perf_counter()

                _use_uch = self._can_use_unified_xhost_chunks()
                _uch_meta = self._get_unified_muon_meta() if _use_uch else None
                if _use_uch and _uch_meta is not None:
                    import os as _os
                    _uch_max_mb = max(40, int(_os.environ.get("TT_BIO_XHOST_CHUNK_MIB", "320") or 320))
                    _xh_items = self._build_ag_chunks(_uch_meta, _uch_max_mb * 1024 * 1024)
                else:
                    _use_uch = False
                    _xh_items = xh_wgs

                def _enqueue_wg(item):
                    if _use_uch:
                        rs = self._reduce_scatter_unified_chunk_xhost(item, dev_grads, dis)
                    else:
                        rs = self._reduce_scatter_one_width_group_fast(item, dev_grads, dis)
                    if rs is None:
                        return None
                    rm_t, owns_rm = prepare_sharded_rm(rs, as_bf16=as_bf16)
                    if owns_rm:
                        ttnn.deallocate(rs)
                    return rm_t

                _wg_pending = []
                _muon_bytes = 0
                _d2h_muon_s = 0.0
                _rem_single_state = None
                _rem_state = None
                _ccl_rem_s = _t_rem_ccl1 - _t_rem_ccl0
                _d2h_rem_s = 0.0

                _cur_rm = None
                try:
                    # Drain rem_in DMA before enqueueing chunk[0] so rem_in enters 100GbE immediately,
                    # overlapping rem_in TCP with Device chunk[0].
                    if _rem_single_prep is not None:
                        _rem_single_state = self._reduce_remaining_single_buffer_xhost_submit(
                            _rem_single_prep, host_ring,
                        )
                        _d2h_rem_s = _rem_single_state["d2h_s"]

                    _cur_rm = _enqueue_wg(_xh_items[0]) if _xh_items else None
                    _fast_wg_ok = (not _xh_items) or (_cur_rm is not None)
                    if not _fast_wg_ok and _use_uch:
                        _use_uch = False
                        _xh_items = xh_wgs
                        _cur_rm = _enqueue_wg(_xh_items[0]) if _xh_items else None
                        _fast_wg_ok = (not _xh_items) or (_cur_rm is not None)

                    if _fast_wg_ok:
                        from .mesh_dp import wrap_host_sharded_rm as _wrap_host_sharded_rm
                        for _wi, _wg in enumerate(_xh_items):
                            _bkey = ("uch" if _use_uch else "wg", _wi, as_bf16)
                            _ht = self._xh_wg_ht.get(_bkey)
                            _t_cached = self._xh_wg_bufs.get(_bkey)
                            if _ht is not None and _t_cached is not None:
                                _td0 = _time.perf_counter()
                                try:
                                    ttnn.copy_device_to_host_tensor(_cur_rm, _ht)
                                finally:
                                    ttnn.deallocate(_cur_rm)
                                _cur_rm = None
                                _t_cpu = _t_cached
                                _d2h_muon_s += _time.perf_counter() - _td0
                                _muon_bytes += int(_t_cpu.numel() * _t_cpu.element_size())
                                if isinstance(host_ring, AsyncRingReducer):
                                    if as_bf16:
                                        host_ring.submit_bf16(f"spmd_wg:{_wi}", _t_cpu.view(_torch.uint16).numpy(), in_place=True)
                                    else:
                                        host_ring.submit(f"spmd_wg:{_wi}", _t_cpu.numpy(), in_place=True)
                                else:
                                    if as_bf16:
                                        host_ring.allreduce_sum_bf16(_t_cpu.view(_torch.uint16).numpy(), in_place=True)
                                    else:
                                        host_ring.allreduce_sum(_t_cpu.numpy(), in_place=True)
                                _wg_pending.append((_wg, _t_cpu))
                                _nxt_rm = _enqueue_wg(_xh_items[_wi + 1]) if (_wi + 1) < len(_xh_items) else None
                                if (_wi + 1) < len(_xh_items) and _nxt_rm is None:
                                    _fast_wg_ok = False
                                    _use_uch = False
                                    for _pwi in range(len(_wg_pending)):
                                        if isinstance(host_ring, AsyncRingReducer):
                                            host_ring.wait(f"spmd_wg:{_pwi}")
                                    _wg_pending.clear()
                                    break
                                _cur_rm = _nxt_rm
                                continue

                            _td0 = _time.perf_counter()
                            try:
                                _host_t = _cur_rm.cpu() if hasattr(_cur_rm, "cpu") else _cur_rm
                            finally:
                                ttnn.deallocate(_cur_rm)
                            _cur_rm = None
                            _td1 = _time.perf_counter()
                            _nxt_rm = _enqueue_wg(_xh_items[_wi + 1]) if (_wi + 1) < len(_xh_items) else None
                            if (_wi + 1) < len(_xh_items) and _nxt_rm is None:
                                # Rare fallback mid-loop: drain current and drop to sharder for remaining.
                                _fast_wg_ok = False
                                _use_uch = False
                                for _pwi in range(len(_wg_pending)):
                                    if isinstance(host_ring, AsyncRingReducer):
                                        host_ring.wait(f"spmd_wg:{_pwi}")
                                _wg_pending.clear()
                                break
                            _td2 = _time.perf_counter()
                            _wg_alloc = (
                                (lambda shp, dt, _k=_bkey: host_ring.alloc_shared_tensor(_k, shp, dt))
                                if hasattr(host_ring, "alloc_shared_tensor") else None
                            )
                            _t_cpu = copy_host_sharded_rm(
                                _host_t, self.device, as_bf16=as_bf16,
                                out_buf=self._xh_wg_bufs.get(_bkey),
                                alloc_buf=_wg_alloc,
                            )
                            self._xh_wg_bufs[_bkey] = _t_cpu
                            _wrapped_ht = _wrap_host_sharded_rm(_t_cpu, self.device, as_bf16=as_bf16)
                            if _wrapped_ht is not None:
                                self._xh_wg_ht[_bkey] = _wrapped_ht
                            _d2h_muon_s += (_td1 - _td0) + (_time.perf_counter() - _td2)
                            _muon_bytes += int(_t_cpu.numel() * _t_cpu.element_size())
                            if isinstance(host_ring, AsyncRingReducer):
                                if as_bf16:
                                    host_ring.submit_bf16(f"spmd_wg:{_wi}", _t_cpu.view(_torch.uint16).numpy(), in_place=True)
                                else:
                                    host_ring.submit(f"spmd_wg:{_wi}", _t_cpu.numpy(), in_place=True)
                            else:
                                if as_bf16:
                                    host_ring.allreduce_sum_bf16(_t_cpu.view(_torch.uint16).numpy(), in_place=True)
                                else:
                                    host_ring.allreduce_sum(_t_cpu.numpy(), in_place=True)
                            _wg_pending.append((_wg, _t_cpu))
                            _cur_rm = _nxt_rm

                    if not _fast_wg_ok:
                        wg_rs = self._reduce_scatter_width_groups_fast(dev_grads, dis)
                        ttnn.synchronize_device(self.device)
                        _td0 = _time.perf_counter()
                        for _wi, (_wg, _rs) in enumerate(wg_rs):
                            _bkey = ("fb", _wi, as_bf16)
                            _t_cpu = read_sharded_rm(
                                _rs, self.device, as_bf16=as_bf16, out_buf=self._xh_wg_bufs.get(_bkey),
                            )
                            self._xh_wg_bufs[_bkey] = _t_cpu
                            ttnn.deallocate(_rs)
                            _muon_bytes += int(_t_cpu.numel() * _t_cpu.element_size())
                            if isinstance(host_ring, AsyncRingReducer):
                                if as_bf16:
                                    host_ring.submit_bf16(f"spmd_wg:{_wi}", _t_cpu.view(_torch.uint16).numpy(), in_place=True)
                                else:
                                    host_ring.submit(f"spmd_wg:{_wi}", _t_cpu.numpy(), in_place=True)
                            else:
                                if as_bf16:
                                    host_ring.allreduce_sum_bf16(_t_cpu.view(_torch.uint16).numpy(), in_place=True)
                                else:
                                    host_ring.allreduce_sum(_t_cpu.numpy(), in_place=True)
                            _wg_pending.append((_wg, _t_cpu))
                        _d2h_muon_s = _time.perf_counter() - _td0

                    if _rem_single_state is None:
                        _tr0 = _time.perf_counter()
                        _rem_all_shapes = {
                            nm: tuple(int(d) for d in opt.shapes[nm])
                            for nm in opt.shapes
                            if nm not in sh_names
                        }
                        _rem_state = self.reducer.reduce_packed_xhost_start(
                            rem_in, host_ring, all_shapes=_rem_all_shapes, device=self.device,
                        )
                        _ccl_rem_s = (_time.perf_counter() - _tr0) - _rem_state["d2h_s"]
                        _d2h_rem_s = _rem_state["d2h_s"]

                    # Finish remaining-grads BEFORE idle callback & Muon waits: spmd_rem_{nr,rep}
                    # were submitted first and are already complete on TCP while spmd_wg:* are still
                    # in flight over 100GbE, so rem H2D + AG_2D + scatter_unpack queue non-blocking
                    # on CQ 0 before on_xhost_idle() runs frozen DeviceAE(step+1).
                    if _rem_single_state is not None:
                        prepacked_rem, _wait_rem_s, _h2d_rem_s = self._reduce_remaining_single_buffer_xhost_finish(
                            _rem_single_state, host_ring,
                        )
                        packed_rem_muon, packed_adam = prepacked_rem
                        rem_grads = {}
                        _rem_bytes = int(_rem_single_state["n_bytes"])
                        _n_rem_packed = (1 if _rem_single_state["nr_sz"] > 0 else 0) + (
                            1 if _rem_single_state["rep_sz"] > 0 else 0
                        )
                    else:
                        rem_grads, _wait_rem_s, _h2d_rem_s = self.reducer.reduce_packed_xhost_finish(
                            _rem_state, host_ring, self.device,
                        )
                        _rem_bytes = int(_rem_state["n_bytes"])
                        _n_rem_packed = int(_rem_state["n_packed"])

                    # Run optional idle-device callback (e.g. frozen DeviceAE encode for step t+1)
                    # while spmd_wg:* chunks are still reducing over 100GbE in SubprocessRingReducer.
                    _idle_cb_s = 0.0
                    if on_xhost_idle is not None and _wg_pending and isinstance(host_ring, AsyncRingReducer):
                        _tidle0 = _time.perf_counter()
                        on_xhost_idle()
                        _idle_cb_s = _time.perf_counter() - _tidle0

                    # Pipeline TCP wait -> H2D -> AG_axis1 per sub-group so H2D + AG_axis1 of group i
                    # overlaps TCP transfer of groups i+1..K-1.
                    _wait_sh_s = 0.0
                    _h2d_sh_s = 0.0
                    _ag1_sh_s = 0.0
                    grad_shards = {}
                    for _wi, (_wg, _t_cpu) in enumerate(_wg_pending):
                        _tw0 = _time.perf_counter()
                        if isinstance(host_ring, AsyncRingReducer):
                            host_ring.wait(f"spmd_wg:{_wi}")
                        _tw1 = _time.perf_counter()
                        _bkey_h2d = ("uch" if _use_uch else "wg", _wi, as_bf16)
                        _ht_h2d = self._xh_wg_ht.get(_bkey_h2d)
                        if _ht_h2d is not None and _t_cpu is self._xh_wg_bufs.get(_bkey_h2d):
                            _rm_dev = _ht_h2d.to(self.device)
                            _rs_dev = ttnn.to_layout(_rm_dev, ttnn.TILE_LAYOUT)
                            if _rs_dev is not _rm_dev:
                                ttnn.deallocate(_rm_dev)
                        else:
                            _rs_dev = put_sharded(
                                _t_cpu, self.device,
                                dtype=(ttnn.bfloat16 if as_bf16 else ttnn.float32),
                            )
                        if as_bf16:
                            _rs_f32 = ttnn.typecast(_rs_dev, ttnn.float32)
                            ttnn.deallocate(_rs_dev)
                            _rs_dev = _rs_f32
                        _tw2 = _time.perf_counter()
                        if _use_uch:
                            self._finish_unified_chunk_xhost(
                                _wg, _rs_dev, scale=self.muon_sharder.scale,
                            )
                        else:
                            grad_shards.update(self._finish_width_groups_fast([(_wg, _rs_dev)]))
                        _tw3 = _time.perf_counter()
                        _wait_sh_s += _tw1 - _tw0
                        _h2d_sh_s += _tw2 - _tw1
                        _ag1_sh_s += _tw3 - _tw2
                except RingPeerError:
                    if _cur_rm is not None and getattr(_cur_rm, "is_allocated", lambda: False)():
                        ttnn.deallocate(_cur_rm)
                    _cleanup_step_temps()
                    raise

                if _use_uch and _uch_meta is not None:
                    grad_shards = {
                        slot.shape: self._sh_grad_bufs[slot.shape]
                        for slot, _, _, _ in _uch_meta["slot_layout"]
                    }

                _t_p4 = _time.perf_counter()
                if xhost_phase is not None or profile_sync:
                    ttnn.synchronize_device(self.device)
                _t_p5 = _time.perf_counter()
                xhost_sync_s = _time.time() - _xh0
                if xhost_phase is not None:
                    xhost_phase["d2h_muon_s"] = round(_d2h_muon_s, 5)
                    xhost_phase["ccl_rem_s"] = round(_ccl_rem_s, 5)
                    xhost_phase["d2h_rem_s"] = round(_d2h_rem_s, 5)
                    xhost_phase["wait_muon_s"] = round(_wait_sh_s, 5)
                    xhost_phase["h2d_muon_s"] = round(_h2d_sh_s, 5)
                    xhost_phase["ag1_muon_s"] = round(_ag1_sh_s, 5)
                    xhost_phase["wait_rem_s"] = round(_wait_rem_s, 5)
                    xhost_phase["h2d_rem_s"] = round(_h2d_rem_s, 5)
                    xhost_phase["idle_cb_s"] = round(_idle_cb_s, 5)
                    xhost_phase["final_sync_s"] = round(_t_p5 - _t_p4, 5)
                    xhost_phase["ring_reduce_s"] = round(float(getattr(host_ring, "reduce_s", 0.0)) - _ring_red0, 5)
                    xhost_phase["n_wg"] = len(_wg_pending)
                    xhost_phase["unified_chunks"] = bool(_use_uch)
                    xhost_phase["n_rem_packed"] = _n_rem_packed
                    xhost_phase["rem_single_buf"] = _rem_single_state is not None
                    xhost_phase["muon_MB"] = round(_muon_bytes / 1e6, 2)
                    xhost_phase["rem_MB"] = round(_rem_bytes / 1e6, 2)
                    xhost_phase["ring_dtype"] = "bf16" if as_bf16 else "fp32"
            else:
                grad_shards = self._reduce_scatter_and_finish_unified(dev_grads, dis)
                if grad_shards is None:
                    _fused_scale = hasattr(ttnn, "allocate_tensor_on_device")
                    _wg_rs_fast = self._reduce_scatter_width_groups_fast(
                        dev_grads, dis, apply_scale=_fused_scale
                    )
                    grad_shards = self._finish_width_groups_fast(
                        _wg_rs_fast, already_scaled=_fused_scale
                    )
                _single_rem = self._reduce_remaining_single_buffer(rem_in, dis, sh_names)
                if _single_rem is not None:
                    packed_rem_muon, packed_adam = _single_rem
                else:
                    # Fallback to bucketed DeviceCCLReducer path if any tensor is non-DRAM/non-tile.
                    packed_to_reduce = {}
                    pre_owned_keys = set()
                    rep_set = self.replicated_names

                    def _prep_buckets(buckets, prefix):
                        spec = []
                        for idx, bk in enumerate(buckets):
                            if prefix == "m" and any(nm in sh_names for nm in bk.names):
                                continue
                            n_rep = sum(1 for nm in bk.names if nm in rep_set)
                            if n_rep == 0:
                                g_b, flags = opt._pack_grads(bk, rem_in, dis)
                                key = f"__{prefix}:{idx}" if g_b is not None else None
                                if key is not None:
                                    packed_to_reduce[key] = g_b
                                    pre_owned_keys.add(key)
                                spec.append(("pure", bk, key, g_b, flags))
                            elif n_rep == len(bk.names):
                                g_b, flags = opt._pack_grads(bk, rem_in, dis)
                                spec.append(("rep", bk, None, g_b, flags))
                            else:
                                s0, m, n_dim = bk.canon
                                nr_pieces = []
                                nr_owned = []
                                nr_indices = []
                                for i_nm, nm in enumerate(bk.names):
                                    if nm not in rep_set and nm not in dis and rem_in.get(nm) is not None:
                                        g = rem_in[nm]
                                        p = ttnn.reshape(g, (s0, m, n_dim))
                                        nr_pieces.append(p)
                                        nr_owned.append((p, g))
                                        nr_indices.append(i_nm)
                                if nr_pieces:
                                    g_nr = _concat_dim0_exact_f32(nr_pieces)
                                    for p, orig in nr_owned:
                                        _safe_dealloc(p, keep=orig)
                                    mkey = f"__{prefix}_mix:{idx}"
                                    packed_to_reduce[mkey] = g_nr
                                    pre_owned_keys.add(mkey)
                                else:
                                    mkey = None
                                spec.append(("mix", bk, mkey, nr_indices, None))
                        return spec

                    raw_rem_muon = _prep_buckets(opt._muon_buckets, "m")
                    raw_adam = _prep_buckets(opt._adam_buckets, "a")
                    reduced_packed = self.reducer(packed_to_reduce) if packed_to_reduce else {}
                    for key in pre_owned_keys:
                        _safe_dealloc(packed_to_reduce[key], keep=reduced_packed.get(key))

                    def _finish_buckets(spec):
                        out_list = []
                        for mode, bk, key, aux, flags in spec:
                            if mode == "pure":
                                out_list.append((bk, reduced_packed.get(key) if key is not None else None, flags))
                            elif mode == "rep":
                                out_list.append((bk, aux, flags))
                            else:
                                nr_indices = aux
                                nr_pos = {idx_i: k for k, idx_i in enumerate(nr_indices)}
                                red_nr = reduced_packed.get(key) if key is not None else None
                                fl_mix = [
                                    (nm not in dis) and (rem_in.get(nm) is not None)
                                    for nm in bk.names
                                ]
                                if not any(fl_mix):
                                    if red_nr is not None:
                                        _safe_dealloc(red_nr)
                                    out_list.append((bk, None, fl_mix))
                                    continue
                                s0, m, n_dim = bk.canon
                                pieces = []
                                temp_views = []
                                temp_slices = []
                                z1 = None
                                i_cur = 0
                                n_bk = len(bk.names)
                                n_nr = len(nr_indices)
                                while i_cur < n_bk:
                                    if i_cur in nr_pos:
                                        k_start = nr_pos[i_cur]
                                        run_len = 1
                                        while (
                                            (i_cur + run_len) in nr_pos
                                            and nr_pos[i_cur + run_len] == k_start + run_len
                                        ):
                                            run_len += 1
                                        if k_start == 0 and run_len == n_nr:
                                            pieces.append(red_nr)
                                        else:
                                            sl = _slice_exact_f32(
                                                red_nr,
                                                [k_start * s0, 0, 0],
                                                [(k_start + run_len) * s0, m, n_dim],
                                            )
                                            pieces.append(sl)
                                            temp_slices.append(sl)
                                        i_cur += run_len
                                    elif fl_mix[i_cur]:
                                        g = rem_in[bk.names[i_cur]]
                                        p = ttnn.reshape(g, (s0, m, n_dim))
                                        pieces.append(p)
                                        temp_views.append((p, g))
                                        i_cur += 1
                                    else:
                                        if z1 is None:
                                            z1 = opt._bucket_zero1(bk)
                                        pieces.append(z1)
                                        i_cur += 1
                                g_mix = _concat_dim0_exact_f32(pieces)
                                for p, orig in temp_views:
                                    _safe_dealloc(p, keep=orig)
                                for sl in temp_slices:
                                    _safe_dealloc(sl, keep=g_mix)
                                if red_nr is not None:
                                    _safe_dealloc(red_nr, keep=g_mix)
                                out_list.append((bk, g_mix, fl_mix))
                        return out_list

                    packed_rem_muon = _finish_buckets(raw_rem_muon)
                    packed_adam = _finish_buckets(raw_adam)
                prepacked_rem = (packed_rem_muon, packed_adam)
                rem_grads = {}
        if profile_sync:
            ttnn.synchronize_device(self.device)
            _rs_dt = _time.time() - _ts0
            sync_s += _rs_dt
            opt_phase["rs_s"] = round(_rs_dt, 5)
            _t_gn0 = _time.time()

        # 2. Schedule & exact global norms + dead_grads across all 558 params (MeshDevice-safe).
        # Defer mutating opt.steps / beta*_pow until gradients pass the finite check so a
        # synchronized NaN/Inf skip leaves optimizer state and EMA completely untouched.
        lr_now = opt.lr if opt.schedule is None else float(opt.schedule(opt.steps))
        lr_muon = (
            lr_now if (opt.muon is None or opt.muon.schedule is None)
            else float(opt.muon.schedule(opt.steps))
        )
        next_beta1_pow = opt.beta1_pow * opt.beta1
        next_beta2_pow = opt.beta2_pow * opt.beta2
        bc1 = 1.0 - next_beta1_pow
        bc2 = 1.0 - next_beta2_pow

        dead: set[str] = set()
        ordered_slots = [slot for wg in self.muon_plan.width_groups for slot in wg.buckets]
        if prepacked_rem is not None:
            packed_rem_muon, packed_adam = prepacked_rem
            for _kind, packed in (("muon", packed_rem_muon), ("adam", packed_adam)):
                for bk, g_b, _flags in packed:
                    if g_b is None:
                        dead.update(bk.names)
            traced_go = self._try_traced_gnorm_only(
                tracer, ordered_slots, grad_shards, packed_rem_muon, packed_adam,
            )
            if traced_go is not None:
                sh_sq_buf, rem_sq_buf, rem_meta = traced_go
                row_vecs, rem_vals = self._read_gnorm_vectors(sh_sq_buf, rem_sq_buf)
            else:
                sh_sq_slices = [_sum_sq_last2_exact_f32(grad_shards[slot.shape]) for slot in ordered_slots]
                if len(sh_sq_slices) == 1:
                    sh_sq_joined = sh_sq_slices[0]
                else:
                    sh_sq_joined = _concat_dim0_exact_f32(sh_sq_slices)
                    for s in sh_sq_slices:
                        ttnn.deallocate(s)
                if tracer is not None and getattr(tracer, "enabled", False) and self._gnorm_sh_buf is None:
                    self._gnorm_sh_buf = ttnn.clone(sh_sq_joined)
                row_vecs = read_axis0_vectors(sh_sq_joined, self.mshape, self.device)
                ttnn.deallocate(sh_sq_joined)

                rem_parts = []
                rem_meta = []
                rem_sig_parts = []
                for group_kind, packed in (("muon", packed_rem_muon), ("adam", packed_adam)):
                    for idx_b, (bk, g_b, flags) in enumerate(packed):
                        if g_b is None:
                            rem_sig_parts.append((group_kind, idx_b, False))
                            continue
                        rem_parts.append(_sum_sq_last2_exact_f32(g_b))
                        rem_meta.append((group_kind, bk, flags))
                        rem_sig_parts.append((group_kind, idx_b, True))

                rem_vals = None
                if rem_parts:
                    if len(rem_parts) == 1:
                        rem_joined = rem_parts[0]
                    else:
                        rem_joined = _concat_dim0_exact_f32(rem_parts)
                        for p in rem_parts:
                            ttnn.deallocate(p)
                    rem_sig = tuple(rem_sig_parts)
                    if (tracer is not None and getattr(tracer, "enabled", False)
                            and rem_sig not in self._gnorm_rem_bufs):
                        self._gnorm_rem_bufs[rem_sig] = ttnn.clone(rem_joined)
                    rem_vals = read_rep0(rem_joined, self.device).float().numpy().reshape(-1)
                    ttnn.deallocate(rem_joined)
        else:
            traced_gp = self._try_traced_gnorm_and_pack(
                tracer, ordered_slots, grad_shards, rem_grads, dis, sh_names,
            )
            if traced_gp is not None:
                sh_sq_buf, packed_rem_muon, packed_adam, rem_sq_buf, rem_meta = traced_gp
                row_vecs, rem_vals = self._read_gnorm_vectors(sh_sq_buf, rem_sq_buf)
                for group_kind, packed in (("muon", packed_rem_muon), ("adam", packed_adam)):
                    for bk, g_b, _flags in packed:
                        if g_b is None:
                            dead.update(bk.names)
            else:
                sh_sq_slices = [_sum_sq_last2_exact_f32(grad_shards[slot.shape]) for slot in ordered_slots]
                if len(sh_sq_slices) == 1:
                    sh_sq_joined = sh_sq_slices[0]
                else:
                    sh_sq_joined = _concat_dim0_exact_f32(sh_sq_slices)
                    for s in sh_sq_slices:
                        ttnn.deallocate(s)
                if tracer is not None and getattr(tracer, "enabled", False) and self._gnorm_sh_buf is None:
                    self._gnorm_sh_buf = ttnn.clone(sh_sq_joined)
                row_vecs = read_axis0_vectors(sh_sq_joined, self.mshape, self.device)
                ttnn.deallocate(sh_sq_joined)

                packed_rem_muon = []
                rem_muon_idx = 0
                for bk in opt._muon_buckets:
                    if any(nm in sh_names for nm in bk.names):
                        continue
                    g_b, flags = opt._pack_grads(bk, rem_grads, dis)
                    if (g_b is not None and tracer is not None and getattr(tracer, "enabled", False)
                            and ("muon", rem_muon_idx) not in self._gnorm_pack_bufs):
                        self._gnorm_pack_bufs[("muon", rem_muon_idx)] = ttnn.clone(g_b)
                    packed_rem_muon.append((bk, g_b, flags))
                    rem_muon_idx += 1
                packed_adam = []
                for adam_idx, bk in enumerate(opt._adam_buckets):
                    g_b, flags = opt._pack_grads(bk, rem_grads, dis)
                    if (g_b is not None and tracer is not None and getattr(tracer, "enabled", False)
                            and ("adam", adam_idx) not in self._gnorm_pack_bufs):
                        self._gnorm_pack_bufs[("adam", adam_idx)] = ttnn.clone(g_b)
                    packed_adam.append((bk, g_b, flags))

                rem_parts = []
                rem_meta = []
                rem_sig_parts = []
                for group_kind, packed in (("muon", packed_rem_muon), ("adam", packed_adam)):
                    for idx_b, (bk, g_b, flags) in enumerate(packed):
                        if g_b is None:
                            dead.update(bk.names)
                            rem_sig_parts.append((group_kind, idx_b, False))
                            continue
                        rem_parts.append(_sum_sq_last2_exact_f32(g_b))
                        rem_meta.append((group_kind, bk, flags))
                        rem_sig_parts.append((group_kind, idx_b, True))

                rem_vals = None
                if rem_parts:
                    if len(rem_parts) == 1:
                        rem_joined = rem_parts[0]
                    else:
                        rem_joined = _concat_dim0_exact_f32(rem_parts)
                        for p in rem_parts:
                            ttnn.deallocate(p)
                    rem_sig = tuple(rem_sig_parts)
                    if (tracer is not None and getattr(tracer, "enabled", False)
                            and rem_sig not in self._gnorm_rem_bufs):
                        self._gnorm_rem_bufs[rem_sig] = ttnn.clone(rem_joined)
                    rem_vals = read_rep0(rem_joined, self.device).float().numpy().reshape(-1)
                    ttnn.deallocate(rem_joined)

        rm = self.mshape[0]
        sh_sq = 0.0
        slot_off = 0
        for slot in ordered_slots:
            for r0 in range(rm):
                vec = row_vecs[r0]
                for j in range(slot.k_shard):
                    idx = r0 * slot.k_shard + j
                    if idx >= slot.k:
                        continue
                    nm = slot.names[idx]
                    if nm in dis or (dev_grads.get(nm) is None and (host_ring is None or host_ring.world <= 1 or skip_reduce_for_broken_arm)):
                        dead.add(nm)
                    else:
                        p_sq = float(vec[slot_off + j])
                        if p_sq == 0.0:
                            dead.add(nm)
                        sh_sq += p_sq
            slot_off += slot.k_shard

        rem_muon_sq = 0.0
        adam_sq = 0.0
        if rem_vals is not None:
            off = 0
            for group_kind, bk, flags in rem_meta:
                s0 = bk.canon[0]
                for i, (nm, ok) in enumerate(zip(bk.names, flags)):
                    sl = rem_vals[off + i * s0:off + (i + 1) * s0]
                    if not ok:
                        dead.add(nm)
                    else:
                        p_sq = float(np.sum(sl, dtype=np.float64))
                        if p_sq == 0.0:
                            dead.add(nm)
                        if group_kind == "muon":
                            rem_muon_sq += p_sq
                        else:
                            adam_sq += p_sq
                off += bk.k * s0

        muon_sq_total = sh_sq + rem_muon_sq
        muon_gnorm = (
            math.sqrt(muon_sq_total)
            if (math.isfinite(muon_sq_total) and muon_sq_total >= 0.0)
            else (float("nan") if math.isnan(muon_sq_total) else float("inf"))
        )
        adam_gnorm = (
            math.sqrt(adam_sq)
            if (math.isfinite(adam_sq) and adam_sq >= 0.0)
            else (float("nan") if math.isnan(adam_sq) else float("inf"))
        )
        opt.last_grad_norm = adam_gnorm
        opt.last_grad_norm_muon = muon_gnorm
        opt.last_dead_grads = frozenset(dead)

        if skip_nonfinite and not (math.isfinite(muon_gnorm) and math.isfinite(adam_gnorm)):
            _local_commit_ok = False
        else:
            _local_commit_ok = True

        # Two-phase commit across all active hosts BEFORE mutating weights, moments, or EMA.
        try:
            _step_commit_ok = sync_step_commit(
                _local_commit_ok, host_ring, break_reduce=skip_reduce_for_broken_arm,
            )
        except RingPeerError:
            _cleanup_step_temps()
            raise

        if not _step_commit_ok:
            _cleanup_step_temps()
            out = {
                "step": opt.steps,
                "lr": lr_now,
                "lr_muon": lr_muon,
                "grad_norm": adam_gnorm,
                "grad_norm_muon": muon_gnorm,
                "clip": 0.0,
                "clip_adam": 0.0,
                "clip_muon": 0.0,
                "dead_grads": dead,
                "skipped_nan": True,
            }
            if host_ring is not None and host_ring.world > 1 and not skip_reduce_for_broken_arm:
                out["xhost_sync_s"] = round(xhost_sync_s, 5)
                if xhost_phase:
                    out["xhost_phase"] = xhost_phase
            return out

        opt.steps += 1
        opt.beta1_pow = next_beta1_pow
        opt.beta2_pow = next_beta2_pow
        clip_muon = opt.clip_coef(muon_gnorm)
        clip_adam = opt.clip_coef(adam_gnorm)

        # 3. Phase B + unsharded Muon + AdamW + EMA: single MeshTrace (Trace A) when steady-state.
        if profile_sync:
            ttnn.synchronize_device(self.device)
            opt_phase["gnorm_s"] = round(_time.time() - _t_gn0, 5)
            _t_ob0 = _time.time()
        mu = opt.muon
        one_minus_mu = float(1.0 - mu.momentum)
        sh_slots = [slot for wg in self.muon_plan.width_groups for slot in wg.buckets]

        traced_body = self._try_traced_opt_body(
            tracer,
            sh_slots,
            grad_shards,
            dev_grads,
            packed_rem_muon,
            packed_adam,
            dis,
            clip_muon=clip_muon,
            lr_muon=lr_muon,
            clip_adam=clip_adam,
            lr_now=lr_now,
            bc1=bc1,
            bc2=bc2,
            in_place_masters=in_place_masters,
        )

        if not traced_body:
            masks = self.muon_sharder.active_masks_for_step(dev_grads, dis, self.device)
            u_list = []
            for slot in sh_slots:
                shp = slot.shape
                g_sh = grad_shards[shp]
                g_eff = ttnn.multiply(g_sh, float(clip_muon)) if clip_muon != 1.0 else g_sh
                m_prev = self.sh_mom.get(shp)
                m_pair = masks[shp]
                if m_prev is None:
                    buf_new = ttnn.multiply(g_eff, one_minus_mu)
                    self.sh_mom[shp] = buf_new
                else:
                    diff = ttnn.subtract(g_eff, m_prev)
                    scaled = ttnn.multiply(diff, one_minus_mu)
                    ttnn.deallocate(diff)
                    buf_cand = ttnn.add(m_prev, scaled)
                    ttnn.deallocate(scaled)
                    if m_pair is None:
                        buf_new = buf_cand
                    else:
                        ma, mi = m_pair
                        p1 = ttnn.multiply(buf_cand, ma)
                        p2 = ttnn.multiply(m_prev, mi)
                        ttnn.deallocate(buf_cand)
                        buf_new = ttnn.add(p1, p2)
                        ttnn.deallocate(p1)
                        ttnn.deallocate(p2)
                    if in_place_masters:
                        ttnn.copy(buf_new, m_prev)
                        ttnn.deallocate(buf_new)
                        buf_new = m_prev
                    else:
                        ttnn.deallocate(m_prev)
                        self.sh_mom[shp] = buf_new

                if mu.nesterov:
                    d2 = ttnn.subtract(buf_new, g_eff)
                    s2 = ttnn.multiply(d2, one_minus_mu)
                    ttnn.deallocate(d2)
                    u_b = ttnn.subtract(buf_new, s2)
                    ttnn.deallocate(s2)
                else:
                    u_b = _clone_exact_f32(buf_new)

                if g_eff is not g_sh:
                    ttnn.deallocate(g_eff)
                if g_sh is not self._sh_grad_bufs.get(shp):
                    ttnn.deallocate(g_sh)

                u_list.append(u_b)

            def _run_ns_all(us):
                return [
                    newton_schulz_device(
                        u_cur, steps=mu.ns_steps, coeffs=mu.ns_coefficients, eps=mu.eps,
                        mode=opt.ns_mode,
                    )
                    for u_cur in us
                ]

            if tracer is not None and sh_slots:
                ns_key = (
                    "muon_ns",
                    tuple((s.k_shard, s.m, s.cols) for s in sh_slots),
                    opt.ns_mode, mu.ns_steps, tuple(mu.ns_coefficients),
                )
                o_list = tracer.run_muon_ns_batch(ns_key, u_list, _run_ns_all)
            else:
                o_list = _run_ns_all(u_list)
            for u_cur in u_list:
                ttnn.deallocate(u_cur)

            for slot, o_b in zip(sh_slots, o_list):
                shp = slot.shape
                m_pair = masks[shp]
                w_prev = self.sh_master[shp]
                decay_scale = float(1.0 - lr_muon * mu.weight_decay)
                step_scale = float(-lr_muon * mu.ratio(shp))
                t2 = ttnn.multiply(o_b, step_scale)
                ttnn.deallocate(o_b)
                if decay_scale == 1.0:
                    w_cand = ttnn.add(w_prev, t2)
                    ttnn.deallocate(t2)
                else:
                    t1 = ttnn.multiply(w_prev, decay_scale)
                    w_cand = ttnn.add(t1, t2)
                    ttnn.deallocate(t1)
                    ttnn.deallocate(t2)

                if m_pair is None:
                    w_new = w_cand
                else:
                    ma, mi = m_pair
                    p1 = ttnn.multiply(w_cand, ma)
                    p2 = ttnn.multiply(w_prev, mi)
                    ttnn.deallocate(w_cand)
                    w_new = ttnn.add(p1, p2)
                    ttnn.deallocate(p1)
                    ttnn.deallocate(p2)
                    ttnn.deallocate(ma)
                    ttnn.deallocate(mi)
                if in_place_masters:
                    ttnn.copy(w_new, w_prev)
                    ttnn.deallocate(w_new)
                    w_new = w_prev
                else:
                    ttnn.deallocate(w_prev)
                    self.sh_master[shp] = w_new

                if opt.ema is not None:
                    if opt.ema.n_averaged == 0:
                        e_slot = self.sh_ema.get(shp)
                        if in_place_masters and e_slot is not None and e_slot.is_allocated():
                            ttnn.copy(w_new, e_slot)
                        else:
                            new_e = _clone_exact_f32(w_new)
                            _safe_dealloc(e_slot, keep=new_e)
                            self.sh_ema[shp] = new_e
                    else:
                        e_prev = self.sh_ema[shp]
                        diff = ttnn.subtract(w_new, e_prev)
                        sc = ttnn.multiply(diff, float(1.0 - opt.ema.decay))
                        ttnn.deallocate(diff)
                        e_nxt = ttnn.add(e_prev, sc)
                        ttnn.deallocate(sc)
                        if in_place_masters:
                            ttnn.copy(e_nxt, e_prev)
                            ttnn.deallocate(e_nxt)
                        else:
                            ttnn.deallocate(e_prev)
                            self.sh_ema[shp] = e_nxt

            # 4. Step remaining unsharded Muon + AdamW buckets identically on every chip.
            ip_kw = {"in_place_masters": True} if in_place_masters else {}
            keep_packed = {id(t) for t in self._gnorm_pack_bufs.values()} | {
                id(t) for t in self._rem_grad_bufs.values()
            }
            for bk, g_b, flags in packed_rem_muon:
                opt._step_muon_bucket(bk, g_b, flags, clip_muon, lr_muon, **ip_kw)
                if g_b is not None and id(g_b) not in keep_packed and g_b.is_allocated():
                    ttnn.deallocate(g_b)
            for bk, g_b, _flags in packed_adam:
                opt._step_adam_bucket(bk, g_b, dis, clip_adam, lr_now, bc1, bc2, **ip_kw)
                if g_b is not None and id(g_b) not in keep_packed and g_b.is_allocated():
                    ttnn.deallocate(g_b)
            if opt.ema is not None:
                opt.ema.update(in_place=in_place_masters)

        # 5. Phase C: AG_axis0 -> bit-identical replicated masters for all sharded Muon params.
        if profile_sync:
            ttnn.synchronize_device(self.device)
            _ts1 = _time.time()
            opt_phase["opt_body_s"] = round(_ts1 - _t_ob0, 5)
        can_in_place_ag = in_place_masters and all(
            opt.master.get(nm) is not None for nm in self.muon_plan.sharded_names
        )
        import os as _os
        _use_unified_ag = _os.environ.get("TT_BIO_AG_UNIFIED", "0").strip().lower() in ("1", "true", "yes", "on")
        _unified_ag_dt = None
        if can_in_place_ag:
            if _use_unified_ag:
                _unified_ag_dt = self._all_gather_and_unpack_unified(
                    opt.master, profile_sync=profile_sync, opt_phase=opt_phase,
                )
            if _unified_ag_dt is None:
                _unified_ag_dt = self._all_gather_and_unpack_chunked(
                    opt.master, profile_sync=profile_sync, opt_phase=opt_phase,
                )
        if _unified_ag_dt is not None:
            if profile_sync:
                sync_s += _unified_ag_dt
            full_wgs = []
            ag_done = True
        else:
            full_wgs = self._all_gather_width_groups_fast()
            if profile_sync:
                ttnn.synchronize_device(self.device)
                _ag_dt = _time.time() - _ts1
                sync_s += _ag_dt
                opt_phase["ag_s"] = round(_ag_dt, 5)
                _t_au0 = _time.time()
            ag_done = False

        if not ag_done and can_in_place_ag and self._can_unpack_width_groups_fast(full_wgs, opt.master):
            # Direct C++ batched scatter (~11 dispatches total): skips the 786 MB
            # MeshTrace staging copy (~3.8 ms/step + 786 MB DRAM).
            self._unpack_width_groups_fast(full_wgs, opt.master)
            ag_done = True
        elif not ag_done and can_in_place_ag and tracer is not None and getattr(tracer, "enabled", False):
            ag_key = (
                self._state_epoch,
                tuple(tuple(int(d) for d in f.shape) for f in full_wgs),
                tuple(self._buf_addr(opt.master[nm]) for nm in sorted(self.muon_plan.sharded_names)),
            )
            ag_done = tracer.run_in_place_trace(
                "ag_unpack",
                ag_key,
                full_wgs,
                lambda staged: self.muon_sharder.unpack_width_groups_in_place(staged, opt.master),
            )
        if not ag_done:
            if can_in_place_ag:
                self.muon_sharder.unpack_width_groups_in_place(full_wgs, opt.master)
            else:
                for wg, full in zip(self.muon_plan.width_groups, full_wgs):
                    for slot in wg.buckets:
                        for i, nm in enumerate(slot.names):
                            r = i // slot.k_shard
                            j = i % slot.k_shard
                            off = r * wg.row_block_h + slot.slot_off + j * slot.m
                            sl = ttnn.slice(full, [0, 0, off, 0], [1, 1, off + slot.m, wg.cols])
                            new_m = ttnn.reshape(sl, [slot.m, wg.cols])
                            _safe_dealloc(sl, keep=new_m)
                            old_m = opt.master.get(nm)
                            opt.master[nm] = new_m
                            _safe_dealloc(old_m, keep=new_m)
        for full in full_wgs:
            if full.is_allocated():
                ttnn.deallocate(full)

        if not skip_reduce_for_broken_arm:
            for nm, g in rem_grads.items():
                if g is not None and g is not dev_grads.get(nm):
                    _safe_dealloc(g)
        if free_grads:
            for nm, g in dev_grads.items():
                if g is not None and g.is_allocated() and nm not in skip:
                    ttnn.deallocate(g)

        out = {
            "step": opt.steps,
            "lr": lr_now,
            "lr_muon": lr_muon,
            "grad_norm": adam_gnorm,
            "grad_norm_muon": muon_gnorm,
            "clip": clip_adam,
            "clip_adam": clip_adam,
            "clip_muon": clip_muon,
            "dead_grads": dead,
        }
        if profile_sync:
            if _unified_ag_dt is None:
                ttnn.synchronize_device(self.device)
                opt_phase["ag_unpack_s"] = round(_time.time() - _t_au0, 5)
            out["sync_s"] = round(sync_s, 5)
            out["opt_phase"] = opt_phase
        if host_ring is not None and host_ring.world > 1 and not skip_reduce_for_broken_arm:
            out["xhost_sync_s"] = round(xhost_sync_s, 5)
            if xhost_phase:
                out["xhost_phase"] = xhost_phase
        return out

    def host_master(self) -> Dict[str, "np.ndarray"]:
        """Return full host fp32 master dict across both unsharded and axis-0 sharded Muon buckets."""
        out = self.base_opt.host_master()
        if self.use_zero1_muon and self.muon_sharder is not None and self.sh_master:
            out.update(self.muon_sharder.gather_host_shards(self.sh_master))
        return out

    def set_grad_scale(self, new_scale: float) -> None:
        """Atomically update the gradient reduction scale on both Muon sharder and CCL reducer."""
        sc = float(new_scale)
        if sc <= 0.0 or not math.isfinite(sc):
            raise ValueError(f"grad scale must be finite and > 0, got {new_scale!r}")
        if self.muon_sharder is not None:
            self.muon_sharder.scale = sc
        if getattr(self, "reducer", None) is not None:
            self.reducer.scale = sc

    def rescale_for_hosts(self, old_hosts: int, new_hosts: int) -> None:
        """Atomically rescale reduction divisor when active host count shrinks ``old_hosts -> new_hosts``.

        Preserves ``scale == 1.0`` when the caller applies ``1 / global_bs`` at loss-seed time
        (avoiding double scaling) while atomically updating non-unit divisors by ``old_hosts / new_hosts``.
        """
        oh = max(1, int(old_hosts))
        nh = max(1, int(new_hosts))
        if oh == nh:
            return
        factor = float(oh) / float(nh)
        if self.muon_sharder is not None and float(self.muon_sharder.scale) != 1.0:
            self.muon_sharder.scale = float(self.muon_sharder.scale) * factor
        if getattr(self, "reducer", None) is not None and float(self.reducer.scale) != 1.0:
            self.reducer.scale = float(self.reducer.scale) * factor

    def master_digest(self) -> str:
        """SHA-256 prefix over sorted fp32 master bytes across all parameters."""
        import hashlib

        hm = self.host_master()
        h = hashlib.sha256()
        for k in sorted(hm):
            h.update(hm[k].tobytes())
        return h.hexdigest()[:16]

    def optimizer_consensus_digest(self) -> str:
        """SHA-256 prefix over optimizer step counters, moments, and EMA shadow across all params."""
        import hashlib
        import struct as _struct

        h = hashlib.sha256()
        opt = self.base_opt
        ema_n = int(opt.ema.n_averaged) if getattr(opt, "ema", None) is not None else -1
        h.update(_struct.pack("!qddq", int(opt.steps), float(opt.beta1_pow), float(opt.beta2_pow), ema_n))
        fams = self.state_families()
        for fam in sorted(fams):
            h.update(fam.encode("utf-8"))
            sub = fams[fam]
            for nm in sorted(sub):
                h.update(nm.encode("utf-8"))
                h.update(sub[nm].tobytes())
        return h.hexdigest()[:16]

    def host_ema_shadow(self) -> Dict[str, "np.ndarray"]:
        """Return full host EMA shadow combining replicated and axis-0 sharded Muon buckets."""
        out: Dict[str, Any] = {}
        if self.base_opt.ema is None or self.base_opt.ema.n_averaged == 0:
            return out
        out.update(self.base_opt.ema.host_shadow())
        if self.use_zero1_muon and self.muon_sharder is not None and self.sh_ema:
            out.update(self.muon_sharder.gather_host_shards(self.sh_ema))
        return out

    def state_dict(self) -> dict:
        return self.base_opt.state_dict()

    def load_state_dict(self, d: dict) -> None:
        self.base_opt.load_state_dict(d)

    def drop_unowned(self) -> None:
        self.base_opt.drop_unowned()

    def state_families(self) -> Dict[str, Dict[str, "np.ndarray"]]:
        """Per-parameter host fp32 optimizer and EMA state dicts across replicated and sharded buckets."""
        import numpy as np

        fams = self.base_opt.state_families()
        if self.use_zero1_muon and self.muon_sharder is not None and self.muon_plan is not None:
            mom = dict(fams.get("momentum_buffer", {}))
            if self.sh_mom:
                mom.update(self.muon_sharder.gather_host_shards(self.sh_mom))
            else:
                for wg in self.muon_plan.width_groups:
                    for slot in wg.buckets:
                        for nm in slot.names:
                            mom[nm] = np.zeros(slot.shape, dtype=np.float32)
            fams["momentum_buffer"] = mom
            if self.base_opt.ema is not None and self.base_opt.ema.n_averaged > 0:
                ema = dict(fams.get("ema_shadow", {}))
                if self.sh_ema:
                    ema.update(self.muon_sharder.gather_host_shards(self.sh_ema))
                else:
                    ema.update(self.muon_sharder.gather_host_shards(self.sh_master))
                fams["ema_shadow"] = ema
        return fams

    def load_host_state(
        self,
        masters: Mapping[str, object],
        families: Mapping[str, Mapping[str, object]] = (),
    ) -> None:
        """Reload checkpoint masters, moments, and EMA across replicated and axis-0 sharded buckets."""
        import numpy as np
        from .device_optim import _safe_dealloc

        fams = dict(families) if families else {}
        self._state_epoch += 1
        self.base_opt.load_host_state(masters, fams)
        if not (self.use_zero1_muon and self.muon_sharder is not None and self.muon_plan is not None):
            return

        sh_names = self.muon_plan.sharded_names

        def _replace_shards(
            dst: Dict[Tuple[int, int], object],
            src_map: Optional[Mapping[str, object]],
        ) -> None:
            new_map = (
                self.muon_sharder.shard_initial_masters(src_map, self.device)
                if src_map is not None else {}
            )
            for shp, old_t in list(dst.items()):
                _safe_dealloc(old_t, keep=new_map.get(shp))
            dst.clear()
            dst.update(new_map)

        _replace_shards(self.sh_master, masters)

        mom = fams.get("momentum_buffer")
        if mom and any(nm in mom for nm in sh_names):
            mom_full = {
                nm: (mom[nm] if nm in mom else np.zeros(self.base_opt.shapes[nm], dtype=np.float32))
                for nm in sh_names
            }
            _replace_shards(self.sh_mom, mom_full)
        else:
            _replace_shards(self.sh_mom, None)

        if self.base_opt.ema is not None:
            es = fams.get("ema_shadow")
            if es and any(nm in es for nm in sh_names):
                ema_full = {nm: (es[nm] if nm in es else masters[nm]) for nm in sh_names}
                _replace_shards(self.sh_ema, ema_full)
            else:
                _replace_shards(self.sh_ema, None)
        else:
            _replace_shards(self.sh_ema, None)

        gathered = self.muon_sharder.all_gather_masters(self.sh_master, self.device)
        for nm, new_m in gathered.items():
            old_m = self.base_opt.master.get(nm)
            self.base_opt.master[nm] = new_m
            _safe_dealloc(old_m, keep=new_m)
        self._ensure_persistent_state()

    def deallocate(self) -> None:
        import ttnn

        self.reducer.deallocate_caches()
        if self.muon_sharder is not None:
            self.muon_sharder.deallocate_caches()
        for d in (self.sh_master, self.sh_mom, self.sh_ema):
            for v in d.values():
                if v is not None and v.is_allocated():
                    ttnn.deallocate(v)
            d.clear()
        for m_act, m_inact in self._mask_cache.values():
            for m in (m_act, m_inact):
                if m is not None and m.is_allocated():
                    ttnn.deallocate(m)
        self._mask_cache.clear()
        prev_sc = getattr(self, "_prev_opt_scalars_dev", None)
        if prev_sc is not None and prev_sc.is_allocated():
            ttnn.deallocate(prev_sc)
        self._prev_opt_scalars_dev = None
        if self._gnorm_sh_buf is not None and self._gnorm_sh_buf.is_allocated():
            ttnn.deallocate(self._gnorm_sh_buf)
        self._gnorm_sh_buf = None
        for d in (self._gnorm_rem_bufs, self._gnorm_pack_bufs):
            for v in d.values():
                if v is not None and v.is_allocated():
                    ttnn.deallocate(v)
            d.clear()
        for bk in (*getattr(self.base_opt, "_muon_buckets", ()), *getattr(self.base_opt, "_adam_buckets", ())):
            ema_b = getattr(bk, "ema_b", None)
            if ema_b is not None and ema_b.is_allocated():
                ttnn.deallocate(ema_b)
                bk.ema_b = None
