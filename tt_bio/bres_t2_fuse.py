"""Wormhole cross-site fusion planner: ``bmm_res`` -> L1 NoC all-to-all scatter -> ``trimul_t2pk``.

On RFD4 Wormhole ``336 b4`` (``B=4, S=352, C_x=256, C_z=384, bfp8``, ``8x9 = 72`` cores), keeping ``x``
in DRAM costs ``5.66 GB`` write (``bmm_res``) + ``5.66 GB`` read (``t2pk``) per depth-3 call
(``50.05 ms / 0.751 s/d``). Three architectures were evaluated for eliminating ``x`` from DRAM:

1. **Row-strip local (no cross-core sharing):** fails DRAM physics. Computing one ``32``-row strip
   across all ``256`` channels reads ``a`` and ``b`` ``11x`` each (``124.6 GB`` read, ``7.53 s/d``).
2. **2D spatial-tile mesh (multicast ``a``/``b``, ``x[b]`` resident):** fails L1 on ``8x9``.
   ``11x11`` spatial tiles force ``ceil(11/8) x ceil(11/9) = 2x2 = 4`` tiles on the worst-case core
   (``1,114,112 B`` of ``x_buf`` alone, leaving only ``71,998 B`` under the ``1,186,110 B`` gate).
3. **Channel-parallel ``bmm_res`` -> L1 NoC scatter of ``x[b]`` -> in-place retile + ``t2pk``:**
   processes ``b = 0..B-1`` sequentially inside one op. Phase 1 runs channel-parallel ``bmm_res``
   (1x DRAM read of ``a`` and ``b``) and scatters ``x[b, c, i, j]`` directly over NoC into the
   owner core's ``x_buf`` (``<= 2`` spatial tiles/core = ``557,056 B``). Phase 2 retiles both owned
   spatial tiles in-place (aliasing ``c_28``/``c_29`` onto ``c_1`` ``wp`` buffer, ``196,608 B``),
   loads ``wp`` once, and runs ``t2pk`` at ``Mb=2, ln_batch=True, ln_fused=1, no_gb=True, psig=2``
   with ``c_16`` aliased onto ``c_4`` (``1,063,936 B <= 1,186,110 B``, ``122,174 B`` headroom).
   Optional L1->L1 work-stealing lets the ``23`` 1-tile cores pull ``16`` rows from ``49`` 2-tile
   cores, raising Phase 2 balance from ``84.0%`` to ``99.6%``.

Phase 1 (this module) is opt-in and card-free; Phase 2/3 hardware kernels stay gated behind the
``trimul_bres_t2_fuse`` lever (off all default lever sets and inside ``TRAIN_DROPS``).
"""

from __future__ import annotations

from dataclasses import dataclass

from tt_bio.envflags import env_flag

TILE = 32
BFP8_TILE_BYTES = 1088
BF16_TILE_BYTES = 2048
FP32_TILE_BYTES = 4096
WH_L1_CAP_85 = 1_186_110  # 0.85 * 1,395,424 B Wormhole B0 L1 bank cap
WH_L1_CAP_91 = int(0.91 * 1_395_424)
WH_GRID = (8, 9)
WH_NCORES = WH_GRID[0] * WH_GRID[1]
WH_DRAM_RD_GBS = 248.0
WH_DRAM_WR_GBS = 208.0
SD_PER_MS_D3 = 0.015  # 15 depth-3 calls per design at 336 b4

BH_L1_CAP_85 = 1_242_496  # 0.85 * 1,461,760 B Blackhole p300c L1 bank cap
BH_L1_CAP_100 = 1_461_760
BH_GRID = (11, 10)
BH_NCORES = BH_GRID[0] * BH_GRID[1]  # 110
BH_DRAM_GBS = 435.2  # measured p300c GDDR6 ceiling @1350 MHz


def default_l1_cap_85(ncores: int) -> int:
    """Return the 0.85 L1 CB cap for the given grid size (defaulting to WH if unknown)."""
    return BH_L1_CAP_85 if ncores == BH_NCORES else WH_L1_CAP_85


@dataclass(frozen=True)
class PhaseBudget:
    """Exact per-core L1 CB byte breakdown."""

    x_buf_bytes: int
    phase1_ta0_bytes: int
    phase1_ta1_bytes: int
    phase2_bytes: int
    wp_bytes: int
    retile_scratch_bytes: int
    x_buf_tiles_per_core: int
    mb: int
    ln_batch: bool
    xc_p_alias: bool

    @property
    def peak_bytes(self) -> int:
        return max(self.phase1_ta0_bytes, self.phase1_ta1_bytes, self.phase2_bytes)

    @property
    def fits_85(self) -> bool:
        return self.peak_bytes <= WH_L1_CAP_85


def phase1_cb_bytes(
    mt: int,
    kt: int,
    nt: int,
    *,
    x_buf_bytes: int,
    b_depth: int = 2,
    a_depth: int = 2,
    transpose_a: bool = False,
) -> int:
    """Channel-parallel ``bmm_res`` scratch + resident ``x_buf`` per core (bfp8 ``a``/``b``/``out``)."""
    b_cb = b_depth * kt * nt * BFP8_TILE_BYTES
    a_raw = a_depth * kt * BFP8_TILE_BYTES
    a_stage = (kt * BF16_TILE_BYTES) if transpose_a else 0
    out_cb = 2 * nt * BFP8_TILE_BYTES
    return x_buf_bytes + b_cb + a_raw + a_stage + out_cb


def phase2_t2pk_cb_bytes(
    kt: int,
    nt: int,
    mb: int,
    *,
    x_buf_bytes: int = 0,
    psig: int = 2,
    ln_batch: bool = True,
    ln_fused: int = 1,
    no_gb: bool = True,
    drop_var: bool = True,
    mr_alias: bool = True,
    xc_p_alias: bool = True,
    with_c0: bool = False,
    with_c15: bool = False,
    pk_in: int = 0,
    z_bf16: bool = False,
) -> tuple[int, bool]:
    """Exact ``t2pk`` CB bytes matching ``trimul_tail._t2pk_cb_bytes`` for bfp8 ``x``/``g``/``z``.

    When ``with_c0=False`` and ``with_c15=False``, ``x_buf`` is retiled in-place (using ``c_1``
    ``wp`` as the ``64 * bf16`` scratch buffer before ``wp`` is loaded) and read directly as
    ``c_0``. With ``ln_batch=True``, ``c_16`` only needs ``mb * kt * 4096 B``, so it may alias
    onto ``c_4`` (``p`` + ``psig`` = ``2 * mb * nt * 2048 B``) even when ``mb == 2``.
    """
    blk = mb * nt
    ln_s = mb if ln_batch else 1
    ln_k = mb * kt if ln_batch else kt
    tmp_k = mb if (no_gb and ln_batch and (int(ln_fused) & 1)) else ln_k
    gb_tiles = 0 if no_gb else 2 * kt
    var_tiles = 0 if (drop_var and ln_batch and (int(ln_fused) & 1)) else ln_s
    mr_on = bool(mr_alias and ln_batch and (int(ln_fused) & 1))
    # For standalone T2PK (with_c0=True), c_4 also aliases retile scratch (2*32*bf16 = 128 KiB).
    # For in-place fusion (with_c0=False), c_28/c_29 alias onto c_1 (wp), so c_4 only needs ln_k*f32.
    p_bytes = 2 * blk * BF16_TILE_BYTES
    xc_need = ln_k * FP32_TILE_BYTES if (not with_c0 and not with_c15) else max(ln_k * FP32_TILE_BYTES, 2 * TILE * BF16_TILE_BYTES)
    xcp_on = bool(xc_p_alias and psig == 2 and no_gb and p_bytes >= xc_need)
    xc_rt_bytes = 0 if xcp_on else xc_need
    c0_b = (TILE * kt * BFP8_TILE_BYTES) if with_c0 else 0
    c15_b = (TILE * pk_in * BFP8_TILE_BYTES) if with_c15 else 0
    z_tb = BF16_TILE_BYTES if z_bf16 else BFP8_TILE_BYTES
    p2 = (
        c0_b
        + kt * nt * BF16_TILE_BYTES  # c_1 wp (doubles as retile scratch when in-place)
        + 2 * blk * z_tb             # c_2 out
        + mb * kt * BF16_TILE_BYTES  # c_3 xn
        + blk * BF16_TILE_BYTES      # c_4 p
        + 2 * blk * BFP8_TILE_BYTES  # c_5 g
        + 2 * blk * z_tb             # c_7 z residual
        + (gb_tiles + 1) * BF16_TILE_BYTES  # c_8 gamma/beta or scalar
        + (1 + (ln_s if mr_on else 2 * ln_s) + var_tiles + tmp_k) * FP32_TILE_BYTES
        + xc_rt_bytes
        + c15_b
        + (blk * (BF16_TILE_BYTES if psig == 2 else FP32_TILE_BYTES) if psig else 0)
    )
    return x_buf_bytes + p2, xcp_on


def plan_wh_fusion(
    s_tiles: int = 11,
    c_x_tiles: int = 8,
    c_z_tiles: int = 12,
    ncores: int = WH_NCORES,
    mb: int = 2,
    ln_batch: bool = True,
    b_depth: int = 2,
    z_bf16: bool = False,
) -> PhaseBudget:
    """Compute exact per-core L1 budget for Architecture 3 (all-to-all L1 scatter + in-place retile)."""
    spatial_tiles = s_tiles * s_tiles
    max_tiles = (spatial_tiles + ncores - 1) // ncores
    x_buf_bytes = max_tiles * (c_x_tiles * TILE) * BFP8_TILE_BYTES
    wp_bytes = c_x_tiles * c_z_tiles * BF16_TILE_BYTES
    retile_scratch = 2 * TILE * BF16_TILE_BYTES  # 32 rm + 32 tz = 131,072 B
    p1_ta0 = phase1_cb_bytes(s_tiles, s_tiles, s_tiles, x_buf_bytes=x_buf_bytes, b_depth=b_depth, transpose_a=False)
    p1_ta1 = phase1_cb_bytes(s_tiles, s_tiles, s_tiles, x_buf_bytes=x_buf_bytes, b_depth=b_depth, transpose_a=True)
    p2, xcp_on = phase2_t2pk_cb_bytes(
        c_x_tiles,
        c_z_tiles,
        mb,
        x_buf_bytes=x_buf_bytes,
        ln_batch=ln_batch,
        with_c0=False,
        with_c15=False,
        z_bf16=z_bf16,
    )
    return PhaseBudget(
        x_buf_bytes=x_buf_bytes,
        phase1_ta0_bytes=p1_ta0,
        phase1_ta1_bytes=p1_ta1,
        phase2_bytes=p2,
        wp_bytes=wp_bytes,
        retile_scratch_bytes=retile_scratch,
        x_buf_tiles_per_core=max_tiles,
        mb=mb,
        ln_batch=ln_batch,
        xc_p_alias=xcp_on,
    )


def x_owner_map(
    mt: int = 11,
    nt: int = 11,
    ncores: int = WH_NCORES,
    b_chunk: int = 1,
) -> dict[tuple[int, int], tuple[int, int]]:
    """Map every spatial tile ``(i, j)`` (for ``b_chunk=1``) to ``(core_id, slot)``.

    For ``mt=nt=11, ncores=72``: ``121`` spatial tiles -> ``49`` cores own ``2`` tiles, ``23`` cores
    own ``1`` tile (``slot in {0, 1}``). For chunked ``b_chunk > 1``, use
    ``x_owner_map_chunked(b_chunk, mt, nt, ncores)``.
    """
    out: dict[tuple[int, int], tuple[int, int]] = {}
    counts = [0] * ncores
    idx = 0
    for _db in range(b_chunk):
        for i in range(mt):
            for j in range(nt):
                c = idx % ncores
                slot = counts[c]
                counts[c] += 1
                if _db == 0:
                    out[(i, j)] = (c, slot)
                idx += 1
    return out


def x_owner_map_chunked(
    b_chunk: int,
    mt: int,
    nt: int,
    ncores: int = WH_NCORES,
) -> dict[tuple[int, int, int], tuple[int, int]]:
    """Map every ``(db, i, j)`` in a chunk to ``(core_id, slot)``, matching ``common.hpp:x_owner``."""
    out: dict[tuple[int, int, int], tuple[int, int]] = {}
    for db in range(b_chunk):
        for i in range(mt):
            for j in range(nt):
                idx = (db * mt + i) * nt + j
                out[(db, i, j)] = (idx % ncores, idx // ncores)
    return out


def work_steal_plan(
    mt: int = 11,
    nt: int = 11,
    ncores: int = WH_NCORES,
    rows_per_tile: int = TILE,
) -> tuple[list[list[tuple[int, int, int, int]]], float]:
    """Partition all ``mt * nt * rows_per_tile`` row-tiles across ``ncores`` for Phase 2.

    Each core keeps as many of its own row-tiles as fit its target share; the ``23`` 1-tile cores
    pull the excess rows from the ``49`` 2-tile cores over L1->L1 NoC.
    Returns ``(per_core_slices, balance)`` where each slice is ``(i, j, row0, nrows)``.
    """
    owners = x_owner_map(mt, nt, ncores)
    total_rows = mt * nt * rows_per_tile
    base, rem = divmod(total_rows, ncores)
    targets = [base + (1 if c < rem else 0) for c in range(ncores)]

    assigned: list[list[tuple[int, int, int, int]]] = [[] for _ in range(ncores)]
    excess: list[tuple[int, int, int, int]] = []
    for (i, j), (c, _slot) in owners.items():
        used = sum(s[3] for s in assigned[c])
        room = targets[c] - used
        if room >= rows_per_tile:
            assigned[c].append((i, j, 0, rows_per_tile))
        elif room > 0:
            assigned[c].append((i, j, 0, room))
            excess.append((i, j, room, rows_per_tile - room))
        else:
            excess.append((i, j, 0, rows_per_tile))

    ex_idx = 0
    ex_off = 0
    for c in range(ncores):
        need = targets[c] - sum(s[3] for s in assigned[c])
        while need > 0:
            i, j, r0, rc = excess[ex_idx]
            rem_rc = rc - ex_off
            take = min(need, rem_rc)
            assigned[c].append((i, j, r0 + ex_off, take))
            need -= take
            ex_off += take
            if ex_off == rc:
                ex_idx += 1
                ex_off = 0

    max_load = max(sum(s[3] for s in slices) for slices in assigned)
    balance = total_rows / (max_load * ncores)
    return assigned, balance


def dram_bytes_and_floor_ms(
    batch: int = 4,
    s_tiles: int = 11,
    c_x_tiles: int = 8,
    c_z_tiles: int = 12,
    calls_d3: int = 42,
) -> dict[str, float]:
    """Compare unfused ``bmm_res + t2pk`` vs fused compulsory DRAM traffic and floor time."""
    x_call = batch * (c_x_tiles * TILE) * s_tiles * s_tiles * BFP8_TILE_BYTES
    z_call = batch * s_tiles * s_tiles * TILE * c_z_tiles * BFP8_TILE_BYTES
    unfused_r = calls_d3 * (3 * x_call + 2 * z_call)  # a, b, x, g, z
    unfused_w = calls_d3 * (x_call + z_call)          # x, z
    fused_r = calls_d3 * (2 * x_call + 2 * z_call)    # a, b, g, z
    fused_w = calls_d3 * z_call                       # z
    unfused_ms = unfused_r / (WH_DRAM_RD_GBS * 1e6) + unfused_w / (WH_DRAM_WR_GBS * 1e6)
    fused_ms = fused_r / (WH_DRAM_RD_GBS * 1e6) + fused_w / (WH_DRAM_WR_GBS * 1e6)
    return {
        "x_call_mb": x_call / 1e6,
        "z_call_mb": z_call / 1e6,
        "unfused_ms": unfused_ms,
        "fused_ms": fused_ms,
        "saved_ms": unfused_ms - fused_ms,
        "saved_sd": (unfused_ms - fused_ms) * SD_PER_MS_D3,
    }


def eligible_shape(
    batch: int,
    s: int,
    c_x: int,
    c_z: int,
    ncores: int = WH_NCORES,
    *,
    mb: int = 2,
    b_depth: int = 2,
    l1_cap: int | None = None,
    z_bf16: bool = False,
) -> tuple[bool, str]:
    """Pure-host eligibility check for Architecture 3 fusion (WH 8x9/8x8 and BH p300c 11x10)."""
    if s % TILE or c_x % TILE or c_z % TILE:
        return False, "alignment"
    if batch < 1 or ncores < 1:
        return False, "shape"
    cap = default_l1_cap_85(ncores) if l1_cap is None else int(l1_cap)
    plan = plan_wh_fusion(
        s // TILE, c_x // TILE, c_z // TILE, ncores=ncores, mb=mb, ln_batch=True, b_depth=b_depth, z_bf16=z_bf16
    )
    if plan.peak_bytes > cap:
        return False, f"l1:{plan.peak_bytes}>{cap}"
    return True, "ok"


def retile_phase_bytes(c_x_tiles: int = 8) -> int:
    """Peak non-``x_buf`` L1 bytes needed during retile of one spatial tile slot.

    Because the output order ``[i][ct]`` overwrites unread ``[ct][c]`` indices inside ``x_buf[slot]``,
    we stage the ``c_x_tiles * 32`` retiled bfp8 tiles alongside ``cb_rm`` (32 bf16) and ``cb_tz``
    (32 bf16) inside Phase 2's ``506,880 B`` scratch budget before ``Wp``/``g``/``z`` are loaded:
    ``65,536 + 65,536 + 278,528 = 409,600 B <= 506,880 B`` (``97,280 B`` headroom).
    """
    return 2 * TILE * BF16_TILE_BYTES + (c_x_tiles * TILE) * BFP8_TILE_BYTES


def channel_partition(total_channels: int, ncores: int = WH_NCORES) -> list[tuple[int, int]]:
    """Partition ``total_channels`` across ``ncores`` as ``(first_ch, count_ch)`` pairs."""
    base, rem = divmod(total_channels, ncores)
    out: list[tuple[int, int]] = []
    cur = 0
    for c in range(ncores):
        cnt = base + (1 if c < rem else 0)
        out.append((cur, cnt))
        cur += cnt
    return out


def build_phase2_blocks(
    mt: int = 11,
    nt: int = 11,
    ncores: int = WH_NCORES,
    mb: int = 2,
    b_chunk: int = 1,
) -> list[list[tuple[int, int, int, int]]]:
    """Owner-only Phase 2 block list per core: ``(spatial_i, spatial_j, row0, slot | (db << 8))``."""
    owners = x_owner_map_chunked(b_chunk, mt, nt, ncores)
    blocks: list[list[tuple[int, int, int, int]]] = [[] for _ in range(ncores)]
    for (db, i, j), (core_id, slot) in owners.items():
        packed_slot = slot | (db << 8)
        for row0 in range(0, TILE, mb):
            blocks[core_id].append((i, j, row0, packed_slot))
    return blocks


def _align_up(v: int, a: int = 32) -> int:
    return (v + a - 1) & ~(a - 1)


def pool_layout_bytes(
    s_tiles: int = 11,
    c_x_tiles: int = 8,
    c_z_tiles: int = 12,
    mb: int = 2,
    transpose_a: bool = False,
    *,
    ncores: int = WH_NCORES,
    b_chunk: int = 1,
    persist_w: bool = False,
    b_depth: int = 2,
    has_bias: bool = False,
    z_bf16: bool = False,
) -> dict[str, int]:
    """Exact byte sizes matching ``tt_bio/kernels/bres_t2_fuse/common.hpp:PoolLayout``."""
    sp = s_tiles * s_tiles
    blk = mb * c_z_tiles

    p1_b = b_depth * sp * BFP8_TILE_BYTES
    p1_a = 2 * s_tiles * (BF16_TILE_BYTES if transpose_a else BFP8_TILE_BYTES)
    p1_araw = (2 * s_tiles * BFP8_TILE_BYTES) if transpose_a else 0
    p1_out = 2 * s_tiles * BFP8_TILE_BYTES
    p1_total = _align_up(_align_up(_align_up(_align_up(p1_b) + p1_a) + p1_araw) + p1_out)

    rt_rm = TILE * BF16_TILE_BYTES
    rt_tz = TILE * BF16_TILE_BYTES
    rt_x = c_x_tiles * TILE * BFP8_TILE_BYTES
    rt_total = _align_up(_align_up(_align_up(rt_rm) + rt_tz) + rt_x)

    z_tb = BF16_TILE_BYTES if z_bf16 else BFP8_TILE_BYTES
    wp_bytes = c_x_tiles * c_z_tiles * BF16_TILE_BYTES
    p2_w = 0 if persist_w else wp_bytes
    p2_p = 2 * blk * BF16_TILE_BYTES
    p2_out = 2 * blk * z_tb
    p2_g = 2 * blk * BFP8_TILE_BYTES
    p2_z = 2 * blk * z_tb
    p2_ln = mb * c_x_tiles * BF16_TILE_BYTES
    p2_bias = (c_z_tiles * BF16_TILE_BYTES) if has_bias else 0
    p2_total = _align_up(
        _align_up(
            _align_up(
                _align_up(
                    _align_up(
                        _align_up(_align_up(p2_w) + p2_p) + p2_out
                    ) + p2_g
                ) + p2_z
            ) + p2_ln
        ) + p2_bias
    )

    pool_lcm = 69_632  # lcm(1088, 2048, 4096) required by CircularBufferConfig
    raw_pool = max(p1_total, rt_total, p2_total)
    pool_size = ((raw_pool + pool_lcm - 1) // pool_lcm) * pool_lcm
    max_tiles = (sp * b_chunk + ncores - 1) // ncores
    x_buf = max_tiles * (c_x_tiles * TILE) * BFP8_TILE_BYTES
    w_cb = wp_bytes if persist_w else 0
    # scaler (bf16), eps (fp32), mean (mb*fp32), tmp (c_x_tiles*fp32), 3x32B sync (P1, RT, WR)
    fixed = BF16_TILE_BYTES + FP32_TILE_BYTES + (mb + c_x_tiles) * FP32_TILE_BYTES + 96
    return {
        "p1_total": p1_total,
        "rt_total": rt_total,
        "p2_total": p2_total,
        "pool_size": pool_size,
        "x_buf": x_buf,
        "w_cb": w_cb,
        "fixed": fixed,
        "total_l1": x_buf + w_cb + pool_size + fixed,
        "xc_need": mb * c_x_tiles * FP32_TILE_BYTES,
        "p2_p": p2_p,
    }


def _kernel_dir() -> str:
    import os
    return os.path.join(os.path.dirname(__file__), "kernels", "bres_t2_fuse")


def build_core_runtime_args(
    s_tiles: int,
    c_x_tiles: int,
    ncores: int = WH_NCORES,
    mb: int = 2,
    b_chunk: int = 1,
) -> list[list[int]]:
    """Build per-core runtime args matching ``reader.cpp`` / ``writer.cpp`` / ``compute.cpp``."""
    ch_part = channel_partition(c_x_tiles * TILE, ncores)
    owners = x_owner_map_chunked(b_chunk, s_tiles, s_tiles, ncores)
    owned_counts = [0] * ncores
    for core_id, _slot in owners.values():
        owned_counts[core_id] += 1
    p2_blocks = build_phase2_blocks(s_tiles, s_tiles, ncores, mb=mb, b_chunk=b_chunk)
    max_blocks = max((len(blks) for blks in p2_blocks), default=0)
    target_len = 5 + 4 * max_blocks
    args: list[list[int]] = []
    for c in range(ncores):
        first_ch, count_ch = ch_part[c]
        blks = p2_blocks[c]
        row = [c, first_ch, count_ch, owned_counts[c], len(blks)]
        for si, sj, row0, slot in blks:
            row.extend([si, sj, row0, slot])
        if len(row) < target_len:
            row.extend([0] * (target_len - len(row)))
        args.append(row)
    return args


def _const_tile(ttnn_mod, dev, value: float, dtype):
    import torch
    t = torch.full((TILE, TILE), value, dtype=torch.float32)
    return ttnn_mod.from_torch(
        t, dtype=dtype, layout=ttnn_mod.TILE_LAYOUT, device=dev,
        memory_config=ttnn_mod.DRAM_MEMORY_CONFIG,
    )


_CACHE: dict[tuple, dict] = {}
_CONSTS: dict[tuple, tuple] = {}


def default_b_chunk(
    batch: int,
    s_tiles: int,
    c_x_tiles: int,
    c_z_tiles: int,
    *,
    mb: int = 2,
    ncores: int = WH_NCORES,
    transpose_a: bool = False,
    l1_cap: int | None = None,
    z_bf16: bool = False,
) -> int:
    """Return the largest ``b_chunk <= min(batch, 32)`` fitting ``l1_cap`` (max 2 slots/core)."""
    cap = default_l1_cap_85(ncores) if l1_cap is None else int(l1_cap)
    sp = s_tiles * s_tiles
    best = 1
    for bc in range(1, min(batch, 32) + 1):
        if (sp * bc + ncores - 1) // ncores > 2:
            break
        pl = pool_layout_bytes(
            s_tiles, c_x_tiles, c_z_tiles, mb=mb, transpose_a=transpose_a,
            ncores=ncores, b_chunk=bc, z_bf16=z_bf16,
        )
        if pl["total_l1"] <= cap:
            best = bc
    return best


DECLINE_WHY: dict[str, int] = {}


def _decline(reason: str) -> None:
    if len(DECLINE_WHY) < 32:
        DECLINE_WHY[reason] = DECLINE_WHY.get(reason, 0) + 1
    return None


def fused_bres_t2(
    a,
    b,
    wp,
    g,
    z,
    *,
    bias=None,
    transpose_a: bool = False,
    transpose_b: bool = False,
    eps: float = 1e-5,
    mb: int | None = None,
    b_chunk: int | None = None,
    b_depth: int | None = None,
    grid: tuple[int, int] = WH_GRID,
    l1_cap: int | None = None,
):
    """Execute fused ``bmm_res -> L1 NoC scatter -> retile -> t2pk`` updating ``z`` in place.

    Returns ``z`` on success or ``None`` if shape/L1/alignment checks decline.
    Requires ``ttnn`` and a Wormhole B0 or Blackhole p300c device holding the operands in DRAM.
    """
    import os
    import ttnn

    if z.dtype not in (ttnn.bfloat8_b, ttnn.bfloat16):
        return _decline(f"z_dt:{z.dtype}")
    z_bf16 = z.dtype == ttnn.bfloat16

    sa = [int(d) for d in a.shape]
    sb = [int(d) for d in b.shape]
    sz = [int(d) for d in z.shape]
    if len(sa) != 4 or len(sb) != 4 or len(sz) != 4:
        return _decline(f"rank:sa={sa}:sb={sb}:sz={sz}")
    batch, c_x, s = sa[0], sa[1], sa[3] if transpose_a else sa[2]
    c_z = sz[3]
    gx, gy = grid
    ncores = gx * gy
    cap = default_l1_cap_85(ncores) if l1_cap is None else int(l1_cap)

    st = s // TILE
    kt_c = c_x // TILE
    nt_z = c_z // TILE
    allow_b1 = not env_flag("BRES_T2_NO_B1", False)
    if b_depth is not None:
        bd_candidates = (int(b_depth),)
    elif allow_b1:
        bd_candidates = (2, 1)
    else:
        bd_candidates = (2,)
    mb_candidates = (int(mb),) if mb is not None else (2, 1)
    has_bias = bias is not None
    if has_bias and (bias.dtype != ttnn.bfloat16 or int(bias.shape[-2]) != TILE or int(bias.shape[-1]) != c_z):
        return _decline(f"bias:dt={bias.dtype}:sh={list(bias.shape)}:cz={c_z}")
    allow_pw = not env_flag("BRES_T2_NO_PERSIST_W", False)

    mb_sel = None
    bd_sel = None
    persist_w = False
    bc = 1
    pl = None
    last_rsn = "none"
    for mb_try in mb_candidates:
        if mb_try not in (1, 2, 4):
            continue
        ok_any = False
        for bd_try in bd_candidates:
            if bd_try not in (1, 2):
                continue
            ok, _reason = eligible_shape(
                batch, s, c_x, c_z, ncores=ncores, mb=mb_try, b_depth=bd_try, l1_cap=cap, z_bf16=z_bf16
            )
            if ok:
                ok_any = True
                break
            last_rsn = f"elig:{_reason}"
        if not ok_any:
            continue
        if b_chunk is None:
            bc_try = default_b_chunk(
                batch, st, kt_c, nt_z, mb=mb_try, ncores=ncores, transpose_a=transpose_a, l1_cap=cap, z_bf16=z_bf16
            )
        else:
            bc_try = int(b_chunk)
            if bc_try < 1 or bc_try > 32:
                return _decline(f"bc:{bc_try}")
            bc_try = min(bc_try, batch)
        # Prefer (b_depth=2, persist_w=True), then (2, False), then (1, True), then (1, False) under cap.
        plan_order = []
        for bd_try in bd_candidates:
            if bd_try not in (1, 2):
                continue
            if allow_pw:
                plan_order.append((bd_try, True))
            plan_order.append((bd_try, False))
        for bd_try, pw_try in plan_order:
            cand = pool_layout_bytes(
                st, kt_c, nt_z, mb=mb_try, transpose_a=transpose_a, ncores=ncores,
                b_chunk=bc_try, persist_w=pw_try, b_depth=bd_try, has_bias=has_bias, z_bf16=z_bf16,
            )
            if cand["total_l1"] <= cap and cand["xc_need"] <= cand["p2_p"]:
                mb_sel, bd_sel, persist_w, bc, pl = mb_try, bd_try, pw_try, bc_try, cand
                break
            last_rsn = f"pl:l1={cand['total_l1']}/{cap}:xc={cand['xc_need']}/{cand['p2_p']}:bd={bd_try}:pw={pw_try}"
        if pl is not None:
            break
    if pl is None or bd_sel is None or mb_sel is None:
        return _decline(f"plan:{last_rsn}:b={batch}:s={s}:cx={c_x}:cz={c_z}:g={gx}x{gy}:z16={int(z_bf16)}:hb={int(has_bias)}:ta={int(transpose_a)}")
    mb = mb_sel

    dev = a.device()
    ck = (dev.id(), c_x, eps)
    consts = _CONSTS.get(ck)
    if consts is None:
        scaler = _const_tile(ttnn, dev, 1.0 / float(c_x), ttnn.bfloat16)
        eps_t = _const_tile(ttnn, dev, float(eps), ttnn.float32)
        consts = _CONSTS[ck] = (scaler, eps_t)
    scaler, eps_t = consts

    sbw = 4 if (nt_z % 4 == 0) else (2 if (nt_z % 2 == 0) else 1)
    fid_map = {
        "lofi": ttnn.MathFidelity.LoFi,
        "hifi2": ttnn.MathFidelity.HiFi2,
        "hifi3": ttnn.MathFidelity.HiFi3,
        "hifi4": ttnn.MathFidelity.HiFi4,
    }
    fid_name = os.environ.get("BRES_T2_FID", "hifi4").lower()
    p1_fid_name = os.environ.get("BRES_T2_P1_FID", "hifi2").lower()
    p2_fid_name = os.environ.get("BRES_T2_P2_FID", "hifi2").lower()
    math_fid = fid_map.get(fid_name, ttnn.MathFidelity.HiFi4)
    p1_fid = fid_map.get(p1_fid_name, ttnn.MathFidelity.HiFi2)
    p2_fid = fid_map.get(p2_fid_name, ttnn.MathFidelity.HiFi2)
    bfp8_precise = env_flag("BRES_T2_BFP8_PRECISE", True)
    z8_fp32 = env_flag("BRES_T2_Z8_FP32", True)
    key = (
        dev.id(), batch, st, kt_c, nt_z, mb, bc, bool(transpose_a), bool(transpose_b),
        gx, gy, sbw, persist_w, bd_sel, has_bias, z_bf16, fid_name, p1_fid_name, p2_fid_name, bfp8_precise, z8_fp32,
    )
    entry = _CACHE.get(key)
    if entry is None:
        kdir = _kernel_dir()
        core_range = ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))
        core_grid = ttnn.CoreRangeSet([core_range])

        sem_p1_even, sem_p1_odd, sem_g_even, sem_g_odd, sem_w_ready, sem_w_valid = 0, 1, 2, 3, 4, 5
        sems = [
            ttnn.SemaphoreDescriptor(id=sid, core_ranges=core_grid, initial_value=0)
            for sid in (sem_p1_even, sem_p1_odd, sem_g_even, sem_g_odd, sem_w_ready, sem_w_valid)
        ]

        pool_fmts = [
            ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=BF16_TILE_BYTES),
            # Phase 1 CBs (rebound inside CB_POOL)
            ttnn.CBFormatDescriptor(buffer_index=1, data_format=ttnn.bfloat8_b, page_size=BFP8_TILE_BYTES),
            ttnn.CBFormatDescriptor(
                buffer_index=2,
                data_format=ttnn.bfloat16 if transpose_a else ttnn.bfloat8_b,
                page_size=BF16_TILE_BYTES if transpose_a else BFP8_TILE_BYTES,
            ),
            ttnn.CBFormatDescriptor(buffer_index=3, data_format=ttnn.bfloat8_b, page_size=BFP8_TILE_BYTES),
            ttnn.CBFormatDescriptor(buffer_index=4, data_format=ttnn.bfloat8_b, page_size=BFP8_TILE_BYTES),
            # Phase 2 CBs (rebound inside CB_POOL; CB_W moved out when persist_w=True)
            ttnn.CBFormatDescriptor(
                buffer_index=6,
                data_format=ttnn.bfloat16 if z_bf16 else ttnn.bfloat8_b,
                page_size=BF16_TILE_BYTES if z_bf16 else BFP8_TILE_BYTES,
            ),
            ttnn.CBFormatDescriptor(buffer_index=7, data_format=ttnn.bfloat16, page_size=BF16_TILE_BYTES),
            ttnn.CBFormatDescriptor(buffer_index=8, data_format=ttnn.bfloat16, page_size=BF16_TILE_BYTES),
            ttnn.CBFormatDescriptor(buffer_index=9, data_format=ttnn.bfloat8_b, page_size=BFP8_TILE_BYTES),
            ttnn.CBFormatDescriptor(
                buffer_index=13,
                data_format=ttnn.bfloat16 if z_bf16 else ttnn.bfloat8_b,
                page_size=BF16_TILE_BYTES if z_bf16 else BFP8_TILE_BYTES,
            ),
            ttnn.CBFormatDescriptor(buffer_index=16, data_format=ttnn.float32, page_size=FP32_TILE_BYTES),
            # Retile CBs (rebound inside CB_POOL)
            ttnn.CBFormatDescriptor(buffer_index=28, data_format=ttnn.bfloat16, page_size=BF16_TILE_BYTES),
            ttnn.CBFormatDescriptor(buffer_index=29, data_format=ttnn.bfloat16, page_size=BF16_TILE_BYTES),
            ttnn.CBFormatDescriptor(buffer_index=30, data_format=ttnn.bfloat8_b, page_size=BFP8_TILE_BYTES),
        ]
        if not persist_w:
            pool_fmts.append(
                ttnn.CBFormatDescriptor(buffer_index=5, data_format=ttnn.bfloat16, page_size=BF16_TILE_BYTES)
            )
        if has_bias:
            pool_fmts.append(
                ttnn.CBFormatDescriptor(buffer_index=14, data_format=ttnn.bfloat16, page_size=BF16_TILE_BYTES)
            )
        cbs = [
            ttnn.CBDescriptor(
                total_size=pl["pool_size"],
                core_ranges=core_grid,
                format_descriptors=pool_fmts,
            ),
            ttnn.CBDescriptor(
                total_size=BF16_TILE_BYTES,
                core_ranges=core_grid,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=10, data_format=ttnn.bfloat16, page_size=BF16_TILE_BYTES)],
            ),
            ttnn.CBDescriptor(
                total_size=FP32_TILE_BYTES,
                core_ranges=core_grid,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=11, data_format=ttnn.float32, page_size=FP32_TILE_BYTES)],
            ),
            ttnn.CBDescriptor(
                total_size=mb * FP32_TILE_BYTES,
                core_ranges=core_grid,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=12, data_format=ttnn.float32, page_size=FP32_TILE_BYTES)],
            ),
            ttnn.CBDescriptor(
                total_size=kt_c * FP32_TILE_BYTES,
                core_ranges=core_grid,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=17, data_format=ttnn.float32, page_size=FP32_TILE_BYTES)],
            ),
            ttnn.CBDescriptor(
                total_size=32,
                core_ranges=core_grid,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=24, data_format=ttnn.uint32, page_size=32)],
            ),
            ttnn.CBDescriptor(
                total_size=32,
                core_ranges=core_grid,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=25, data_format=ttnn.uint32, page_size=32)],
            ),
            ttnn.CBDescriptor(
                total_size=32,
                core_ranges=core_grid,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=26, data_format=ttnn.uint32, page_size=32)],
            ),
            ttnn.CBDescriptor(
                total_size=pl["x_buf"],
                core_ranges=core_grid,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=31, data_format=ttnn.bfloat8_b, page_size=BFP8_TILE_BYTES)],
            ),
        ]
        if persist_w:
            cbs.append(
                ttnn.CBDescriptor(
                    total_size=pl["w_cb"],
                    core_ranges=core_grid,
                    format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=5, data_format=ttnn.bfloat16, page_size=BF16_TILE_BYTES)],
                )
            )

        # Resolve physical/virtual NoC coords once per (device, grid).
        packed_xy = []
        xs, ys = [], []
        for c in range(ncores):
            phys = dev.worker_core_from_logical_core(ttnn.CoreCoord(c % gx, c // gx))
            px, py = int(phys.x), int(phys.y)
            xs.append(px)
            ys.append(py)
            packed_xy.append(((px & 0xFF) << 8) | (py & 0xFF))
        c0_x, c0_y = xs[0], ys[0]
        x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
        is_rect = ((x1 - x0 + 1) * (y1 - y0 + 1) == ncores)
        wp_mcast = 1 if (is_rect and ncores > 1 and not env_flag("BRES_T2_NO_WP_MCAST", False)) else 0
        sender_xy = ((c0_x & 0xFFFF) << 16) | (c0_y & 0xFFFF)

        rt_args_per_core = build_core_runtime_args(st, kt_c, ncores=ncores, mb=mb, b_chunk=bc)
        rt_desc = [(ttnn.CoreCoord(c % gx, c // gx), rt_args_per_core[c]) for c in range(ncores)]

        reader_ct = [
            batch, st, kt_c, nt_z, mb, int(transpose_a), int(transpose_b),
            ncores, sem_p1_even, sem_p1_odd, bc, sem_w_ready, sem_w_valid, wp_mcast, int(persist_w), int(bd_sel),
            int(has_bias),
        ]
        for t in (a, b, wp, g, z, scaler, eps_t):
            reader_ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        if has_bias:
            reader_ct.extend(ttnn.TensorAccessorArgs(bias).get_compile_time_args())

        writer_ct = [batch, st, kt_c, nt_z, mb, int(transpose_a), ncores, sem_p1_even, sem_p1_odd, sem_g_even, sem_g_odd, bc, int(persist_w), int(bd_sel)]
        writer_ct.extend(ttnn.TensorAccessorArgs(z).get_compile_time_args())

        import struct
        eps_bits = struct.unpack("<I", struct.pack("<f", float(eps)))[0]
        compute_ct = [batch, st, kt_c, nt_z, mb, int(transpose_a), int(transpose_b), sbw, bc, ncores, eps_bits, int(persist_w), int(bd_sel), int(has_bias)]

        dm_defines = [("BRES_T2_Z_BF16", "1" if z_bf16 else "0")]
        k_reader = ttnn.KernelDescriptor(
            kernel_source=os.path.join(kdir, "reader.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=core_grid,
            compile_time_args=reader_ct,
            runtime_args=rt_desc,
            common_runtime_args=[0] * 13,
            defines=dm_defines,
            config=ttnn.ReaderConfigDescriptor(),
        )
        k_writer = ttnn.KernelDescriptor(
            kernel_source=os.path.join(kdir, "writer.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=core_grid,
            compile_time_args=writer_ct,
            runtime_args=rt_desc,
            common_runtime_args=[0] * (3 + ncores),
            defines=dm_defines,
            config=ttnn.WriterConfigDescriptor(),
        )
        compute_defines = [
            ("BRES_T2_P1_FID", str(p1_fid.value)),
            ("BRES_T2_P2_FID", str(p2_fid.value)),
            ("BRES_T2_Z8_FP32", "1" if z8_fp32 else "0"),
            ("BRES_T2_Z_BF16", "1" if z_bf16 else "0"),
        ]
        k_compute = ttnn.KernelDescriptor(
            kernel_source=os.path.join(kdir, "compute.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=core_grid,
            compile_time_args=compute_ct,
            runtime_args=rt_desc,
            common_runtime_args=[],
            defines=compute_defines,
            config=ttnn.ComputeConfigDescriptor(
                math_fidelity=math_fid,
                fp32_dest_acc_en=True,
                math_approx_mode=False,
                bfp8_pack_precise=bfp8_precise,
            ),
        )

        pd = ttnn.ProgramDescriptor(kernels=[k_reader, k_writer, k_compute], semaphores=sems, cbs=cbs)
        entry = _CACHE[key] = {
            "pd": pd,
            "pks": list(pd.kernels),
            "noc_hdr": [c0_x, c0_y, *packed_xy],
            "mcast_hdr": [x0, y0, x1, y1, sender_xy],
        }

    pks = entry["pks"]
    pks[0].common_runtime_args = [
        a.buffer_address(), b.buffer_address(), wp.buffer_address(),
        g.buffer_address(), z.buffer_address(), scaler.buffer_address(), eps_t.buffer_address(),
        *entry["mcast_hdr"],
        bias.buffer_address() if has_bias else 0,
    ]
    pks[1].common_runtime_args = [z.buffer_address(), *entry["noc_hdr"]]
    op_args = [a, b, wp, g, z, scaler, eps_t]
    if has_bias:
        op_args.append(bias)
    ttnn.generic_op(op_args, entry["pd"])
    return z
