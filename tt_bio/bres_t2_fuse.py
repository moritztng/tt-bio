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
    p2 = (
        c0_b
        + kt * nt * BF16_TILE_BYTES  # c_1 wp (doubles as retile scratch when in-place)
        + 2 * blk * BFP8_TILE_BYTES  # c_2 out
        + mb * kt * BF16_TILE_BYTES  # c_3 xn
        + blk * BF16_TILE_BYTES      # c_4 p
        + 2 * blk * BFP8_TILE_BYTES  # c_5 g
        + 2 * blk * BFP8_TILE_BYTES  # c_7 z residual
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
) -> PhaseBudget:
    """Compute exact per-core L1 budget for Architecture 3 (all-to-all L1 scatter + in-place retile)."""
    spatial_tiles = s_tiles * s_tiles
    max_tiles = (spatial_tiles + ncores - 1) // ncores
    x_buf_bytes = max_tiles * (c_x_tiles * TILE) * BFP8_TILE_BYTES
    wp_bytes = c_x_tiles * c_z_tiles * BF16_TILE_BYTES
    retile_scratch = 2 * TILE * BF16_TILE_BYTES  # 32 rm + 32 tz = 131,072 B
    p1_ta0 = phase1_cb_bytes(s_tiles, s_tiles, s_tiles, x_buf_bytes=x_buf_bytes, transpose_a=False)
    p1_ta1 = phase1_cb_bytes(s_tiles, s_tiles, s_tiles, x_buf_bytes=x_buf_bytes, transpose_a=True)
    p2, xcp_on = phase2_t2pk_cb_bytes(
        c_x_tiles,
        c_z_tiles,
        mb,
        x_buf_bytes=x_buf_bytes,
        ln_batch=ln_batch,
        with_c0=False,
        with_c15=False,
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


def x_owner_map(mt: int = 11, nt: int = 11, ncores: int = WH_NCORES) -> dict[tuple[int, int], tuple[int, int]]:
    """Map every spatial tile ``(i, j)`` to a unique ``(core_id, slot)`` with balanced slot counts.

    For ``mt=nt=11, ncores=72``: ``121`` spatial tiles -> ``49`` cores own ``2`` tiles, ``23`` cores
    own ``1`` tile (``slot in {0, 1}``).
    """
    out: dict[tuple[int, int], tuple[int, int]] = {}
    counts = [0] * ncores
    idx = 0
    for i in range(mt):
        for j in range(nt):
            c = idx % ncores
            slot = counts[c]
            counts[c] += 1
            out[(i, j)] = (c, slot)
            idx += 1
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


def eligible_shape(batch: int, s: int, c_x: int, c_z: int, ncores: int = WH_NCORES) -> tuple[bool, str]:
    """Pure-host eligibility check for Architecture 3 fusion."""
    if s % TILE or c_x % TILE or c_z % TILE:
        return False, "alignment"
    if batch < 1 or ncores < 1:
        return False, "shape"
    plan = plan_wh_fusion(s // TILE, c_x // TILE, c_z // TILE, ncores=ncores, mb=2, ln_batch=True)
    if plan.wp_bytes < plan.retile_scratch_bytes:
        return False, "wp_scratch"
    if not plan.fits_85:
        return False, f"l1:{plan.peak_bytes}>{WH_L1_CAP_85}"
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
) -> list[list[tuple[int, int, int, int]]]:
    """Owner-only Phase 2 block list per core: tuples of ``(spatial_i, spatial_j, row0, slot)``."""
    owners = x_owner_map(mt, nt, ncores)
    blocks: list[list[tuple[int, int, int, int]]] = [[] for _ in range(ncores)]
    for (i, j), (core_id, slot) in owners.items():
        for row0 in range(0, TILE, mb):
            blocks[core_id].append((i, j, row0, slot))
    return blocks
