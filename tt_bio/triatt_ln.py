"""Triangle attention's input LayerNorm and its fused q/k/v/gate/bias projection as one kernel.

The pairformer's triangle attention norms the raw pair tensor with `ttnn.layer_norm` and then
reads the normed copy once in `triatt_qkv.qkvgb_heads`. At 512 tokens the normed copy is 67 MB
written and read again per call, 384 calls a fold: 0.153 s of p150a device time in the layer_norm
alone (cen68), at ~335 GB/s, so it is bytes, not math. With c_z = 128 a row tile carries the whole
channel axis in four tiles, so a core can norm a row tile in L1 and project it right there: the
LayerNorm prologue of trimul T1 (kernels/common/ln_prologue.hpp) followed by the qkvgb matmul
against the resident [K, 4c + 32] weight, written straight to the head-major q, k, v, gate and the
[B, S, 32] pair bias that `qkvgb_heads` produces.

Not bit-exact with the two calls it replaces: the statistics are ln_prologue's (two-pass, fp32
CBs) and the normed tile is packed to bf16 before the matmul, as T1 does. Lever `triatt_ln`.
Declines (None) on anything but bf16 TILE interleaved operands (DRAM, or L1 where the CBs still fit beside it) with 32-channel heads and K <= 8 tiles.
`transposed=True` norms x^T for the ending variant without writing it: the reader gathers each row
tile of x^T from the 32 x tiles that hold it and shuffles rows in L1 (reader.cpp TR), so the
`_pair_transpose` before the norm, a full read and write of the pair, is gone. Same arithmetic on the
same values in the same order, so bit-exact with transpose-then-norm.
Lever `triatt_ln_b8` writes q, k and v bfp8 (gate and bias stay bf16, the gated out-projection reads a bf16
gate; the caller narrows the head-major bias after its permute and triatt_sdpa keeps a bf16 destination, so
the fused SDPA and out-projection both still serve): the kernel is bound by its DRAM writes, which cap near 120 GB/s on Wormhole, and this cuts them by 35 %.
Each tile is one core's full-K dot product packed once, so the bytes do not depend on the core grid.
`ln_proj` is the same kernel for a narrow [K, n <= 64] weight with a plain [B, S, n] output
(lever `apb_ln`: the attention-pair-bias projection of the normed pair).
Where the whole weight does not fit a core's L1 (OpenDDE: K 384, [12 x 49] tiles, 1.2 MB), the cores
split into G column groups: each holds 1/G of the weight's columns and norms the same rows, so x is read
G times instead of being normed into DRAM and read back. Each output tile is still one core's full-K
dot product, so the split changes no value. With triatt_ln_b8 two groups split at 2H instead (`b8_cols`),
so each group's bfp8 tiles form one run that ends on a DST block.
"""

from __future__ import annotations
from tt_bio.envflags import env_flag

import math
import struct
from pathlib import Path

import ttnn

from . import dest_guard
from . import mm_generic as MG
from . import ops

KERNEL_DIR = Path(__file__).resolve().parent / "kernels" / "triatt_ln"
TILE = 32
RB = 4          # row tiles per reader barrier
#: the ending variant norms z^T straight out of z (reader.cpp TR) instead of transposing first
TR = True
#: most column groups TR takes; each group gathers x^T on its own, above it the caller transposes first. Two pay on
#: Blackhole: perf/mol1_triattn/tr_ab.py, ending block, add_to_input, transpose-first -> TR, every cell torch.equal
#: (qb2 p300, 1225-1350 MHz): 1024 x c320 54.9 -> 54.3 ms, 512 x c384 (OpenDDE) 15.05 -> 14.2, 512 x c320 flat;
#: five (c448) read 94.7 -> 115 at 1024. Wormhole stays at one: OpenDDE S512 read 13.99 at two groups vs 13.62.
TR_GROUPS = {"wormhole": 1, "blackhole": 2}
#: DRAM banks per part. A head-major output's head pages sit MT row tiles apart, so at MT % banks == 0 one row
#: tile's H pages all land in one bank and the writer's burst queues on it.
DRAM_BANKS = {"wormhole": 12, "blackhole": 8}
#: parts where `head_pitch` gives those outputs a pitch of MT + 1 instead (a spare row tile per head, never read).
#: Blackhole, LN alone (bench at 684fa2311, q/k/v/g torch.equal): 1024 x 320 14.41 -> 11.17 ms,
#: 512 x 320 3.81 -> 3.07, 1024 x 448 34.76 -> 32.59.
#: Wormhole, whole tri-att block (hp_ab.py, .112 chip 22, 1000 MHz, torch.equal): 768 x 384 (H=12) 60.57 -> 58.18 ms (-4.0%).
HEAD_PITCH = {"wormhole": True, "blackhole": True}


def head_pitch(MT) -> int:
    """Spare row tiles per head (0 or 1) the head-major outputs of an MT-row-tile pair get on this part."""
    arch = "wormhole" if _tt().is_wormhole() else "blackhole"
    return int(HEAD_PITCH[arch] and MT % DRAM_BANKS[arch] == 0)
#: parts where the pair bias comes out head-major ([1, bc, S, S], the layout triatt_sdpa reads) instead of [S, S, bc],
#: so the caller's permute goes. Compute transposes the bias tile (h rows, j columns) and the writer gathers
#: row h of 16 such tiles into one half of head h's output tile (writer.cpp HM). Rows run in TR's 16-row units
#: either way, so a core holds the 16 b of a half tile together. Data movement only, so bit-exact with the permute.
BIAS_HEADS = {"wormhole": True, "blackhole": True}
import os as _os
#: write HM bias directly as bfloat8_b when q/k/v/g are bfp8 and every core owns whole 16-row units (skips typecast)
BIAS_B8 = env_flag("TT_BIO_TRIATT_LN_BIAS_B8", False)
BIAS_B8_MULTI = env_flag("TT_BIO_TLN_BIAS_B8_MULTI", False)
MV_CACHE = False
_LCF_CACHE = {}
HB8_ALLOW_L1 = True
#: allow TR (transposed=True) on bfloat8_b x (bit-exact: row k -> row q preserves face exps)
TR_B8 = env_flag("TT_BIO_TRIATT_TR_B8", False)
#: bench-only stage skips (kernels/triatt_ln/compute.cpp ABL; perf/spd_m_protenix/tl_attr.py), 0 in production
ABL = 0
#: reader NOC pacing: in-flight tile reads per noc_async_read_barrier in plain x reads (None = arch default, 0 = off)
R_PACE = None
AUTO_R_PACE = {"wormhole": 1, "blackhole": 1}
#: gather HM bias rows via local L1 CPU load/store instead of local NOC read + barrier (None = arch default)
BG_CPU = None
AUTO_BG_CPU = {"wormhole": True, "blackhole": True}
#: core (0,0) reads w/gamma/beta from DRAM once and 2D-multicasts to the grid (g == 1, !lns; None = arch default)
W_MCAST = None
AUTO_W_MCAST = {"wormhole": True, "blackhole": True}
#: stage-major batched LN + bias-first batched projection (None = arch default, 1 = off, 2..4 = rows/batch)
CMP_BATCH = None
AUTO_CMP_BATCH = {"wormhole": 4, "blackhole": 4}
#: tiles per DST acquire inside CMP_BATCH LN eltwise stages (1..4)
BBLK = 2
#: rotate each core's plain-read rows by its row-split index, so the cores of a group do not all start on the same
#: row residue and hit the same few DRAM banks in lockstep (head-major pages of one row tile are MT apart). Order
#: only: every row is read, computed and written exactly as before. OpenDDE WH normal fold, same chip, CIFs identical,
#: 1000 MHz: 512 -0.75 s, 640 -1.36 s (stgf); per call it moves only the HiFi2 bf16 write (512 9.67 -> 8.77 ms).
STAGGER = True
#: channel tiles per dest acquire in the LayerNorm's eltwise stages (kernels/common/ln_prologue.hpp LN_BLK), bit-identical
LN_BLK = 1
#: row tiles of output the compute-to-writer CBs (c_2, c_4) hold; deeper decouples compute from the writer's bursts
OUT_ROWS = 2
#: minimum row tiles in c_1 (xn_cb); 1 saves Kt*2KB when g=1/mb=1/no-LNS
C1_MIN = 2
#: opt-in LN_FAST_MEAN+LN_FAST_VAR+LN_TMP1 when mb=1 (shrinks c_17 from mb*Kt to 1 fp32 tile, -60 KB at K=512)
LN_FAST = False
#: opt-in: price c_2 as bfp8 in _plan and hm check when triatt_ln_b8 applies (unlocks g=1 at K=512 on Blackhole)
USE_B8_CB_BUDGET = False
#: opt-in g=1 weight-streaming in 4 head chunks (Q, K, V, G+B) via weight_mcast (requires triatt_ln_b8g + BIAS_B8)
W_STREAM = False
WS_BUFS = 1
WS_MB = 2
#: rows a core's range is cut at under TR and HM: 16 whole units, 2 the finest (a core whose range starts or ends inside
#: a unit reads and writes only its rows of the unit's half tiles, in 64 B pieces). 0 picks by `FINE_SPLIT`.
SPLIT = 0
#: parts where `unit_split` cuts every 2 rows once whole units leave the busiest core 1.2x the mean or more. Blackhole,
#: Boltz-2 triatt_ln on 120 cores, ms/call start / end, torch.equal with outputs poisoned first, 1306-1350 MHz:
#: 256 tokens 0.347 / 0.346 -> 0.257 / 0.256 (busiest 32 -> 18 rows), 320 0.362 / 0.361 -> 0.344 /
#: 0.344 (32 -> 28), 448 0.746 / 0.748 -> 0.641 / 0.647 (64 -> 54). 384 (48 -> 40) is the one size it costs: 0.479 /
#: 0.481 -> 0.487 / 0.485 over 10 interleaved passes, ~3 ms a fold; skew alone does not separate it from 320 and 448.
#: 512 (80 rows against a 68.3 mean) stays whole: cut every 2 it reads 0.820 -> 0.884, every 8 0.832, so the call is
#: bound by its bytes there, not its tail.
FINE_SPLIT = {"wormhole": False, "blackhole": True}
#: with two column groups (plain read), the two cores of a pair each read and norm every other row and copy the
#: partner's normed tiles for the rest over the NOC (reader.cpp), so no row is read or normed twice. Same
#: tiles into the same projection, so bit-identical. Only with bfp8 q|k|v (`_share`), i.e. OpenDDE WH fast today.
#: OpenDDE WH fast fold, same chip, 2 paired warm, CIFs identical, 1000 MHz (spd-m-opendde lnf): 512 75.40 -> 74.25 s,
#: 640 117.96 -> 115.72 s, 288 null.
LN_SHARE = True
#: parts where `_plan` may take a column-group count that does not divide the core count, idling the remainder
#: (at most G - 1 cores). Fewer groups read x fewer times; each output tile is still one core's full-K dot
#: product, so the values do not change.
IDLE_CORES = {"wormhole": False, "blackhole": True}
#: LN_SHARE across G >= 3 column groups (plain read, any output dtype): the G cores of a row block read and norm
#: every G-th row each and copy the rest from their partners, so x is read once instead of G times. Bit-identical
#: by the LN_SHARE argument. OpenDDE v2's c_z 512 plans G = 3 on Blackhole (w 65 tiles): torch.equal, tri-att block
#: 4.31 -> 3.83 ms at 256, 16.2 -> 14.4 at 512, 88.3 -> 82.1 at 1024 (lns-1118T1828, qb2). Wormhole (its own plan's G),
#: OpenDDE v2 512 fold on a .103 Galaxy chip, AICLK median 1000 MHz, 2 ABBA pairs (2026-11-21): 168.69 -> 166.15 s, coords
#: sha256 equal.
LN_SHARE_WIDE = {"wormhole": True, "blackhole": True}
_CACHE: dict = {}
#: (served, declined, served with bfp8 q/k/v, served head-pitched, served with a head-major bias)
STATS = [0, 0, 0, 0, 0]
L1_STATS: dict = {}
REJECTS: dict = {}
#: bench/placement override: None follows caller `l1_outs`; string forces subset of "qkvgb" in L1 ("" = DRAM)
L1_OUTS = None
#: when True and L1_OUTS includes any of q/k/v/g, omit head_pitch (unnecessary in L1, saves 6% tiles)
L1_NO_HP = True
#: minimum free L1 bytes/core left for triatt_sdpa_tail CBs when placing triatt_ln outputs in L1
MIN_FREE_L1 = 650_000
#: optional bench/lever override for compute math_fidelity (None keeps caller ckc)
LN_FIDELITY = None
LN_OP_FID = None
LN_MMRED_FAST = env_flag("TT_BIO_TLN_MMRED_FAST", False)  # opt-in: LN_MMRED + LN_FAST_MEAN + LN_FAST_VAR + LN_FUSE_RSTD on layer_norm_row


def _reject(why, x):
    k = (why, tuple(int(d) for d in x.padded_shape))
    REJECTS[k] = REJECTS.get(k, 0) + 1
    STATS[1] += 1
    return None


def _check(x, w, ln_w, ln_b, ckc):
    """Why the operands cannot take the kernel, or None."""
    if ops.taping():
        return "taping"
    if dest_guard.exposed_args((ckc[0], ckc[1], True, ckc[3]), "tri"):
        return "dest_guard"   # all of K accumulates in fp32 DEST: the Wormhole cancellation fault
    b8x = _tt().lever("pair_bfp8z")
    b8w = _tt().lever("triatt_ln_w8")
    for t in (x, w, ln_w, ln_b):
        ok_b8 = (t is x and b8x) or (t is w and b8w)
        if (t.dtype != ttnn.bfloat16 and not (ok_b8 and t.dtype == ttnn.bfloat8_b)) or t.layout != ttnn.TILE_LAYOUT:
            return "dtype"
        if t.memory_config().memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
            return "memcfg"
    shp, pad = [int(d) for d in x.shape], [int(d) for d in x.padded_shape]
    K = shp[-1]
    if len(shp) != 3 or shp != pad or K % TILE or K > 16 * TILE:
        return "act_shape"
    for v in (ln_w, ln_b):
        if int(v.shape[-1]) != K or any(int(d) != 1 for d in list(v.shape)[:-1]):
            return "ln_params"
    return None


def split_rows(m, ncores):
    """Contiguous row-tile ranges [(first, count)] per core, the first m % ncores one longer."""
    out, r0 = [], 0
    for c in range(ncores):
        n = m // ncores + (c < m % ncores)
        out.append((r0, n))
        r0 += n
    return out


def unit_split(m, ncores, fine=False, l1_bias=False):
    """`split_rows` for m rows that run in 16-row units (TR, HM): [(first row, rows)] per core, cut every SPLIT rows, or
    with SPLIT 0 every 2 where `fine`, every core gets a whole unit, and either `l1_bias` (partial bias writes land in
    L1, so any non-divisible unit count wins) or whole units leave the busiest core >= 1.2x the mean (DRAM bias).
    With fewer units than cores each core already holds at most one, and cutting them only adds partial-unit reads."""
    assert SPLIT in (0, 2, 4, 8, 16), f"triatt_ln.SPLIT {SPLIT}: 0 or a 2-row multiple that divides 16 (64 B pieces)"
    units = m // 16
    skewed = (l1_bias and units % ncores != 0) or (5 * 16 * -(-units // ncores) * ncores >= 6 * m)
    cut = SPLIT or (2 if fine and units >= ncores and skewed else 16)
    return [(cut * a, cut * n) for a, n in split_rows(m // cut, ncores)]


def out_page(r, h, H, MT):
    """writer.cpp: head-major page of row tile r, head tile h (kernels/triatt HEAD_MAJOR_MT)."""
    return ((r // MT) * H + h) * MT + r % MT


def _lnblk():
    return [("LN_BLK", str(LN_BLK))] if LN_BLK != 1 else []


def _cb(idx, core_grid, tiles, dtype=ttnn.bfloat16):
    fmt = ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dtype, page_size=MG.tile_bytes(dtype))
    return ttnn.CBDescriptor(total_size=tiles * MG.tile_bytes(dtype), core_ranges=core_grid,
                             format_descriptors=[fmt])


def _ws_cb_bytes(kt, H, tr, mb, ws_bufs, x_dt, w_dt, hm):
    ws_wc = H + 1
    xt = (16 * kt * MG.tile_bytes(x_dt)) if tr else (max(2 * RB, mb + RB) * kt * MG.tile_bytes(x_dt))
    c3 = (16 * MG.tile_bytes(x_dt)) if tr else 0
    c0 = ws_bufs * kt * ws_wc * MG.tile_bytes(w_dt)
    c1 = mb * kt * MG.tile_bytes(ttnn.bfloat16)
    c2 = OUT_ROWS * H * MG.tile_bytes(ttnn.bfloat8_b)
    c4 = mb * MG.tile_bytes(ttnn.bfloat8_b)
    c15 = hm * MG.tile_bytes(ttnn.bfloat8_b)
    c18 = mb * MG.tile_bytes(ttnn.bfloat16)
    c89 = (2 * kt + 1) * MG.tile_bytes(ttnn.bfloat16)
    fp = (1 + 3 * mb + 2 * mb * kt) * MG.tile_bytes(ttnn.float32)
    return c0 + c1 + c2 + c4 + c15 + c18 + xt + c3 + c89 + fp


def _cb_bytes(kt, nw, tr, share=False, mb=1, x_dt=ttnn.bfloat16, w_dt=ttnn.bfloat16,
              b8_cols_n=0, hb8=False):
    """L1 bytes per core of `_build`'s circular buffers."""
    mb = max(1, int(mb))
    xt = tr * 16 * kt if tr else max(2 * RB, mb + RB) * kt
    bf = (max(2, mb) * kt + OUT_ROWS * nw
          + (16 if tr else 0)
          + 2 * kt + 1 + share * (2 * kt + 2))
    fp = (1 + 3 * mb + 2 * mb * kt) * MG.tile_bytes(ttnn.float32)
    return (bf * MG.tile_bytes(ttnn.bfloat16) + kt * nw * MG.tile_bytes(w_dt)
            + xt * MG.tile_bytes(ttnn.bfloat16 if tr else x_dt) + fp)


def _mcast_args(device, gx, gy):
    """weight_mcast.hpp's common args for (0, 0)..(gx-1, gy-1), sender (0, 0), and its two semaphores."""
    phys = lambda cx, cy: device.worker_core_from_logical_core(ttnn.CoreCoord(cx, cy))  # noqa: E731
    lo, hi = phys(0, 0), phys(gx - 1, gy - 1)
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])
    return ([lo.x, lo.y, hi.x, hi.y, gx * gy, (lo.x << 16) | lo.y],
            [ttnn.SemaphoreDescriptor(id=i, core_ranges=grid, initial_value=0) for i in (0, 1)])


_TT = None


def _tt():
    global _TT
    if _TT is None:
        from . import tenstorrent as tt
        _TT = tt
    return _TT


def _lcf(dev):
    if MV_CACHE or env_flag("TT_BIO_TLN_MV_CACHE", False):
        k = dev.id()
        v = _LCF_CACHE.get(k)
        if v is not None:
            return v
        lcf = ttnn.get_memory_view(dev, ttnn.BufferType.L1).largest_contiguous_bytes_free_per_bank
        v = min(lcf) if isinstance(lcf, (list, tuple)) else lcf
        _LCF_CACHE[k] = v
        return v
    lcf = ttnn.get_memory_view(dev, ttnn.BufferType.L1).largest_contiguous_bytes_free_per_bank
    return min(lcf) if isinstance(lcf, (list, tuple)) else lcf


def _plan(kt, nw, tr, dev, ncores, lcf=None, x_dt=ttnn.bfloat16, w_dt=ttnn.bfloat16):
    """(G, columns a group, TR units in c_7) for the fewest column groups whose CBs fit, or None.

    TR units are 16-row x^T units double-buffered (2) or not (1), 0 without TR. Against the L1
    actually free now: the CBs sit below every live L1 buffer, so the largest free block is what
    they may take. At 8 heads x 32 (w 33 tiles wide, Protenix-v2) and K 256 one unit needs 1.12 MB
    of a 1.40 MB Wormhole bank, which a fixed fraction of the bank refused.

    A core's group is c % G and its rows c // G of an even split over the first ncores - ncores % G
    cores; the rest idle. Where `IDLE_CORES` is off G must divide the core count: Blackhole's 130 cores
    then skip 3 and 4, and OpenDDE v2's c_z 512 (w 65 tiles) plans at 5, reading x five times."""
    if lcf is None:
        lcf = _lcf(dev)
    idle = IDLE_CORES["wormhole" if _tt().is_wormhole() else "blackhole"]
    for g in (d for d in range(1, min(ncores, nw) + 1) if idle or ncores % d == 0):
        nwg = -(-nw // g)
        for nb in ((2, 1) if tr else (0,)):
            if _cb_bytes(kt, nwg, nb, _share(g, tr, 1), x_dt=x_dt, w_dt=w_dt) <= lcf:
                return g, nwg, nb
    return None


def _share(g, tr, H, b8=True):
    """LN_SHARE applies: two column groups, plain read, head outputs, bfp8 q|k|v. With bf16 outputs the call is
    bound by its DRAM writes and sharing is slower (512 x c384: HiFi3 7.93 -> 8.72 ms, HiFi2 8.71 -> 9.12), with
    bfp8 it is not (HiFi3 8.02 -> 6.45, HiFi2 7.21 -> 5.66; lnsh3, .103, 1000 MHz)."""
    if tr or H <= 0:
        return False
    return (LN_SHARE and g == 2 and b8) or (g >= 3 and LN_SHARE_WIDE["wormhole" if _tt().is_wormhole() else "blackhole"])


def _nq(nq):
    return [("NQ", "1")] if nq else []


def b8_cols(g, nw, H, gate=False):
    """Per column group (first tile, bfp8 tiles, end tile) for bfp8 q, k, v (and the gate), or None.

    One group: q|k|v(|g) are its first tiles. Two groups split at 2H instead of nw, so group 0 is q|k (and
    one v tile it computes bf16 but leaves to group 1) and group 1 is v(|g), then the bf16 rest. Each group's
    bfp8 run starts its row and ends on a DST block."""
    nb = (4 if gate else 3) * H
    if g == 1:
        return [(0, nb, 4 * H + 1)] if nb % 4 == 0 else None
    if g == 2 and (2 * H) % 4 == 0 and (nb - 2 * H) % 4 == 0 and nw == 2 * H + 1:
        return [(0, 2 * H, 2 * H), (2 * H, nb - 2 * H, 4 * H + 1)]
    if g == 4 and H % 4 == 0 and nw == H + 1:
        return [(0, H, H), (H, H, 2 * H), (2 * H, H, 3 * H), (3 * H, H if gate else 0, 4 * H + 1)]
    if g >= 3 and nb % 4 == 0:
        # Partition the nb bfp8 tiles across g groups in multiples of 4 (<= nw tiles/group).
        n_blocks = nb // 4
        q_rem = n_blocks
        out = []
        n0 = 0
        for gi in range(g):
            left = g - gi
            # Leave at least 1 tile for the bf16 bias/rest on the last group if it fits within nw.
            max_b = (nw - 1) // 4 if (gi == g - 1 and nw > 1) else nw // 4
            if gi == g - 1:
                b = q_rem
                if b <= 0 or b * 4 > nw or (4 * H + 1 - n0) > nw:
                    return None
                out.append((n0, b * 4, 4 * H + 1))
            else:
                b = min(max_b, max(0, (q_rem + left - 1) // left))
                if b <= 0 or b * 4 > nw or b > q_rem:
                    return None
                out.append((n0, b * 4, n0 + b * 4))
                n0 += b * 4
                q_rem -= b
        if out and out[-1][0] + out[-1][1] == nb and all(n0_ + nw >= e_ for n0_, _, e_ in out):
            return out
    return None


def _cb_tiles(cols, nw):
    """Tiles of c_2 (bfp8) and c_4 (bf16 rest) under `cols`: two rows of every group's chunk, since a ring
    whose size is not a multiple of a core's reservation would run that reservation past its end."""
    lcm = lambda v: math.lcm(*v) if v else 0   # noqa: E731
    return OUT_ROWS * lcm([q for _, q, _ in cols]), OUT_ROWS * lcm([nw - q for _, q, _ in cols if nw > q])


def _ln_fast_on(mb, ws):
    """Whether the kernel runs LN_TMP1. Only that form fits a one-tile c_17: every other one packs Kt tiles into it
    and waits for ever, so the define and the buffer size must come from this one test."""
    return bool(LN_FAST and mb == 1 and not ws and not LN_MMRED_FAST)


def _build(x, w, ln_w, ln_b, outs, grid, ckc, eps, H, MT, tr, g, nw, cols=None, hm=0,
           mb=1, mcast=False, r_pace=0, bg_cpu=False, hb8=False, ws=False, ws_bufs=1):
    kt, nwf = int(x.shape[-1]) // TILE, int(w.padded_shape[-1]) // TILE
    m = 1
    for d in list(x.padded_shape)[:-1]:
        m *= int(d)
    m //= TILE
    gx, gy = grid
    core_grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])
    rd, wr, cp = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    # TR and HM walk rows in 16-row units (2 per row-tile pair (bt, jt)) and split them every SPLIT rows, the rest
    # splits row tiles. Core c is in column group c % g, and every group splits the same rows.
    units = tr or hm
    fine = FINE_SPLIT["wormhole" if _tt().is_wormhole() else "blackhole"]
    l1_bias = bool(hm) and not tr and outs[-1].memory_config().buffer_type == ttnn.BufferType.L1
    split = (unit_split(m, gx * gy // g, fine, l1_bias) if units else split_rows(m, gx * gy // g)) + [(0, 0)] * (g - 1)   # idle
    nq = max(q for _, q, _ in cols) if cols else 0
    lns = _share(g, tr, H, bool(nq))
    mb = int(mb) if (mb > 1 and not lns and tr != 1) else 1
    mcast = bool(mcast) and g == 1 and not lns and gx * gy > 1
    mc, mc_sems = _mcast_args(x.device(), gx, gy) if mcast else ([], [])
    phys = lambda c: x.device().worker_core_from_logical_core(ttnn.CoreCoord(c % gx, c // gx))  # noqa: E731
    if ws:
        c2, c4 = OUT_ROWS * H, mb
    else:
        c2, c4 = _cb_tiles(cols, nw) if cols else (OUT_ROWS * nw, 0)
        if c4 and mb > OUT_ROWS:
            c4 = mb * (c4 // OUT_ROWS)
    max_nrows = max(n for _, n in split) if split else 0
    max_batches = (max_nrows + mb - 1) // mb if ws else 0
    for c in range(gx * gy):
        r0, n = split[c // g]
        cx, cy = c % gx, c // gx
        n0, q, end = cols[c % g] if cols else ((c % g) * nw, 0, nwf)
        s = (c // g) % n if STAGGER and not units and n else 0
        bi = 4 * H - n0 if hm and 0 <= 4 * H - n0 < nw else 0xFFFF   # the bias tile's place in this group, if any
        own = 2 + c % g if lns else 0
        part = [phys(c - c % g + j) for j in range(g) if j != c % g] if lns and n else []   # partners, group order
        rd[cx][cy] = [r0, n, int(bool(tr)), MT, n0, s, own, g] + [v for q_ in part for v in (q_.x, q_.y)] \
            + [0, 0] * (g - 1 - len(part)) + ([int(c == 0)] if mcast else []) + ([max_batches] if ws else [])
        wr[cx][cy] = [r0, n, int(bool(tr)), MT, n0, q, end, s, hm if bi != 0xFFFF else 0]
        cp[cx][cy] = [n, q, c % g, bi]
    inv = struct.unpack("<I", struct.pack("<f", 1.0 / int(x.shape[-1])))[0] >> 16
    eps_bits = struct.unpack("<I", struct.pack("<f", float(eps)))[0]
    acc = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())  # noqa: E731
    src = ttnn.KernelDescriptor.SourceType.FILE_PATH
    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "reader.cpp"), source_type=src, core_ranges=core_grid,
        compile_time_args=[kt, nw, RB, (inv << 16) | inv, eps_bits, nwf] + acc(x) + acc(w) + acc(ln_w) + acc(ln_b),
        defines=([("ABL_R", "1")] if ABL & 8 else [])
        + ([("ABL_RW", "1")] if ABL & 16 else [])
        + ([("R_PACE", str(r_pace))] if r_pace else [])
        + ([("W_MCAST", "1")] if mcast else [])
        + ([("W_STREAM", "1"), ("WS_H", str(H)), ("WS_WC", str(H + 1)), ("WS_BUFS", str(ws_bufs)), ("WS_MB", str(mb))] if ws else [])
        + ([("LN_MMRED", "1")] if (LN_MMRED_FAST and mb == 1 and not ws) else [])
        + [("HM", "1")] * bool(hm) + [("TR_B8", "1")] * bool(tr and x.dtype == ttnn.bfloat8_b),
        runtime_args=rd, common_runtime_args=[0] * (4 + len(mc)), config=ttnn.ReaderConfigDescriptor())
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "writer.cpp"), source_type=src, core_ranges=core_grid,
        compile_time_args=[H, MT, nw, nwf] + sum((acc(o) for o in outs), []),
        defines=([("ABL_W", "1")] if ABL & 4 else [])
        + ([("BG_CPU", "1")] if bg_cpu else [])
        + _nq(nq) + [("HP", "1")] * _hp(outs, H, MT) + [("HM", "1")] * bool(hm) + [("HB8", "1")] * bool(hb8)
        + ([("W_STREAM", "1"), ("WS_H", str(H)), ("WS_MB", str(mb))] if ws else []),
        runtime_args=wr, common_runtime_args=[0] * len(outs), config=ttnn.WriterConfigDescriptor())
    fid, approx, _, full = ckc
    if LN_FIDELITY is not None:
        fid = LN_FIDELITY
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "compute.cpp"), source_type=src, core_ranges=core_grid,
        compile_time_args=[kt, nw, 0, ABL & 3], runtime_args=cp,
        defines=_nq(nq) + _lnblk() + [("LNS", str(g))] * lns + [("HM", "1")] * bool(hm) + [("HB8", "1")] * bool(hb8)
        + ([("LN_FAST_MEAN", "1"), ("LN_FAST_VAR", "1"), ("LN_TMP1", "1")] if _ln_fast_on(mb, ws) else [])
        + ([("W_STREAM", "1"), ("WS_H", str(H)), ("WS_WC", str(H + 1))] if ws else [])
        + ([("CMP_BATCH", str(mb)), ("BBLK", str(BBLK))] if mb > 1 else [])
        + ([(k, f"MathFidelity::{LN_OP_FID}") for k in ("LN_RFID", "LN_QFID", "LN_CFID", "LN_GFID")] if LN_OP_FID else [])
        + ([("LN_MMRED", "1"), ("LN_FAST_MEAN", "1"), ("LN_FAST_VAR", "1"), ("LN_FUSE_RSTD", "1"), ("LN_EPS_BITS", f"0x{eps_bits:08x}")] if (LN_MMRED_FAST and mb == 1 and not ws) else []),   # RNE off: pack truncates, as T1 ships
        config=ttnn.ComputeConfigDescriptor(math_fidelity=fid, math_approx_mode=approx,
                                            fp32_dest_acc_en=True, dst_full_sync_en=full))
    _c1_min = 2 if lns else max(1, int(C1_MIN))
    _c0_tiles = (ws_bufs * kt * (H + 1)) if ws else (kt * nw)
    cbs = [_cb(0, core_grid, _c0_tiles, w.dtype), _cb(1, core_grid, max(_c1_min, mb) * kt), _cb(2, core_grid, c2, outs[0].dtype),
           _cb(7, core_grid, tr * 16 * kt if tr else max(2 * RB, mb + RB) * kt, ttnn.bfloat16 if tr else x.dtype), _cb(8, core_grid, kt), _cb(9, core_grid, kt),
           _cb(10, core_grid, 1)]
    if tr:
        cbs.append(_cb(3, core_grid, 16, x.dtype))   # the 32 half tiles of one channel tile
    if c4:
        cbs.append(_cb(4, core_grid, c4, ttnn.bfloat8_b if hb8 else ttnn.bfloat16))   # bias (bfp8 under hb8), and gate unless b8g
    if hm:
        cbs += [_cb(15, core_grid, hm, ttnn.bfloat8_b if hb8 else ttnn.bfloat16), _cb(18, core_grid, mb)]
    if lns:
        cbs += [_cb(5, core_grid, 2 * kt), _cb(6, core_grid, 2)]   # the partner's xn, own-xn tokens
    _c17 = 1 if _ln_fast_on(mb, ws) else mb * kt
    cbs += [_cb(i, core_grid, t, ttnn.float32)
            for i, t in ((11, 1), (12, mb), (13, mb), (14, mb), (16, mb * kt), (17, _c17))]
    sems = mc_sems if mcast else ([ttnn.SemaphoreDescriptor(id=0, core_ranges=core_grid, initial_value=0)] if lns else [])
    return {"kernels": [reader, writer, compute], "cbs": cbs, "sems": sems, "mc": mc}


def ln_qkvgb_heads(x, ln_w, ln_b, w, ckc, n_heads, head_dim, bias_channels, grid, eps=1e-5, transposed=False,
                   pitch=False, bias_heads=False, l1_outs=""):
    """`((q, k, v), gate, bias)` of `layer_norm(x)` (of `x^T` with `transposed`) in one kernel, or None
    (nothing allocated).

    `pitch` says the caller reads head-pitched outputs: where `head_pitch` asks for it q, k, v and g are then
    `[B, H, S + 32, 32]`, rows S.. of each head unwritten (`triatt_sdpa.sdpa(rows=S)`, `gated_out_proj`).
    `bias_heads` says the caller takes the bias head-major: where `BIAS_HEADS` serves it, it is `[1, bias_channels,
    S, S]` (`permute(unsqueeze(bias, 0), (0, 3, 1, 2))` of the plain one), else the plain `[B, S, bias_channels]`.

    `x` is the raw [B, S, K] pair (square and whole tiles with `transposed`), `w` the [K, 4c + 32]
    qkvgb weight of `qkvgb_heads`, `ckc` a (fidelity, approx, fp32_acc, full_sync) tuple as
    `trimul_tail` takes it."""
    tt = _tt()
    if not tt.lever("triatt_ln"):
        return None
    why = _check(x, w, ln_w, ln_b, ckc)
    if why:
        return _reject(why, x)
    shp, pad = [int(d) for d in x.shape], [int(d) for d in x.padded_shape]
    K = shp[-1]
    c = n_heads * head_dim
    if head_dim != TILE or list(w.shape) != [K, 4 * c + TILE] or not 0 < bias_channels <= TILE:
        return _reject("weight_shape", x)
    H, MT = c // TILE, pad[-2] // TILE
    if transposed and (not TR or shp[0] != shp[1] or shp[0] % TILE or (x.dtype != ttnn.bfloat16 and not (TR_B8 and x.dtype == ttnn.bfloat8_b))):
        return _reject("tr_shape", x)
    dev = x.device()
    lcf = _lcf(dev)
    arch = "wormhole" if tt.is_wormhole() else "blackhole"
    plan = _plan(K // TILE, int(w.padded_shape[-1]) // TILE, transposed, dev, grid[0] * grid[1], lcf=lcf, x_dt=x.dtype, w_dt=w.dtype)
    if plan is not None and transposed and plan[0] > TR_GROUPS[arch]:
        # Each group would gather x^T in 1 KB pieces on its own: 13.99 ms against 13.62 for transpose,
        # norm and project (OpenDDE S512, Wormhole HiFi4, 1000 MHz). The caller transposes and comes
        # back without `transposed`, which beats both.
        return _reject("tr_groups", x)
    if plan is None:
        return _reject(f"l1:kt{K // TILE}:nw{int(w.padded_shape[-1]) // TILE}:tr{int(transposed)}", x)
    # bfp8 q, k, v: each group's bfp8 run must start its row and end on a DST block (b8_cols)
    gate = tt.lever("triatt_ln_b8g")   # the gate too: gated_out_proj reads a bfp8 g
    cols = b8_cols(plan[0], plan[1], H, gate) if tt.lever("triatt_ln_b8") else None
    if cols is None and tt.lever("triatt_ln_b8") and plan[0] >= 3 and (4 if gate else 3) * H % 4 == 0:
        # e.g. c_z=448 (H=14, nw=57): g=3 plans nwg=19 (48 < 56); bump to nwg=20 if it fits L1.
        for nwg_try in (plan[1] + 1, plan[1] + 2):
            c_try = b8_cols(plan[0], nwg_try, H, gate)
            if c_try:
                c2_t, c4_t = _cb_tiles(c_try, nwg_try)
                extra_t = (c2_t - OUT_ROWS * nwg_try) * MG.tile_bytes(ttnn.bfloat8_b) + c4_t * MG.tile_bytes(ttnn.bfloat16)
                if _cb_bytes(K // TILE, nwg_try, plan[2], _share(plan[0], transposed, H), x_dt=x.dtype, w_dt=w.dtype) + extra_t <= lcf:
                    plan = (plan[0], nwg_try, plan[2])
                    cols = c_try
                    break
    if cols is None and tt.lever("triatt_ln_b8") and gate and plan[0] == 3 and H % 4 == 0:
        nwg4 = H + 1
        nb4 = (2 if transposed else 0)
        if nb4:
            nb4 = 2 if _cb_bytes(K // TILE, nwg4, 2, _share(4, transposed, H), x_dt=x.dtype, w_dt=w.dtype) <= lcf else 1
        c4_cols = b8_cols(4, nwg4, H, gate)
        c2_, c4_ = _cb_tiles(c4_cols, nwg4)
        extra_ = (c2_ - OUT_ROWS * nwg4) * MG.tile_bytes(ttnn.bfloat8_b) + c4_ * MG.tile_bytes(ttnn.bfloat16)
        if _cb_bytes(K // TILE, nwg4, nb4, _share(4, transposed, H), x_dt=x.dtype, w_dt=w.dtype) + extra_ <= lcf:
            plan = (4, nwg4, nb4)
            cols = c4_cols
    if cols and plan[0] > 1:
        # c_2 and c_4 against the bf16 c_2 that _plan priced
        c2, c4 = _cb_tiles(cols, plan[1])
        extra = (c2 - OUT_ROWS * plan[1]) * MG.tile_bytes(ttnn.bfloat8_b) + c4 * MG.tile_bytes(ttnn.bfloat16)
        if _cb_bytes(K // TILE, plan[1], plan[2], _share(plan[0], transposed, H), x_dt=x.dtype, w_dt=w.dtype) + extra > lcf:
            cols = None
    nq = (4 if gate else 3) * H if cols else 0
    STATS[2] += bool(nq)
    eff_l1 = l1_outs if L1_OUTS is None else L1_OUTS
    l1_set = set()
    hm_cand = bias_channels if (bias_heads and BIAS_HEADS[arch]
                                and shp[0] == shp[1] and shp[0] % TILE == 0) else 0
    if eff_l1 and shp[0] <= 512 and shp[1] <= 512 and nq >= 3 * H:
        if lcf >= 1_300_000:
            cand = set(eff_l1)
            # Plain [S, S, bias_channels] pads the last dim to TILE (8x larger at H=4) and must be permuted
            # by the caller anyway, so only keep head-major bias in L1.
            if not hm_cand:
                cand.discard("b")
            cores = max(1, grid[0] * grid[1])
            mt_pad, hd_t = (shp[1] + TILE - 1) // TILE, (head_dim + TILE - 1) // TILE
            qkvg_tiles = shp[0] * n_heads * mt_pad * hd_t
            est = sum(qkvg_tiles * MG.tile_bytes(ttnn.bfloat8_b if nq > i * H else ttnn.bfloat16)
                      for i, nm in enumerate(("q", "k", "v", "g")) if nm in cand)
            if "b" in cand:
                est += hm_cand * ((shp[0] + TILE - 1) // TILE) * mt_pad * MG.tile_bytes(ttnn.bfloat16)
            # Leave >= 650 KB/core free for sdpa_tail CBs (Boltz-2 H=4 S=512 "qgb" is ~611 KB/core;
            # OpenDDE v2 H=16 S=512 "qgb" is ~2.45 MB/core and would starve sdpa_tail, crashing stock SDPA on L1 mask).
            if (est + cores - 1) // cores <= lcf - MIN_FREE_L1:
                l1_set = cand
    _lk = "".join(c for c in "qkvgb" if c in l1_set)
    L1_STATS[_lk] = L1_STATS.get(_lk, 0) + 1
    hp = 0 if (L1_NO_HP and (l1_set & {"q", "k", "v", "g"})) else (head_pitch(MT) if pitch and shp[1] == MT * TILE else 0)
    STATS[3] += hp
    names = ("q", "k", "v", "g")
    _l1_bt, _dr_bt = ttnn.BufferType.L1, ttnn.BufferType.DRAM
    out_bts = []
    outs = []
    for i in range(4):
        in_l1 = names[i] in l1_set
        out_bts.append(_l1_bt if in_l1 else _dr_bt)
        outs.append(ttnn.allocate_tensor_on_device(
            ttnn.Shape([shp[0], n_heads, shp[1] + TILE * hp, head_dim]),
            ttnn.bfloat8_b if nq > i * H else ttnn.bfloat16, ttnn.TILE_LAYOUT, dev,
            ttnn.L1_MEMORY_CONFIG if in_l1 else ttnn.DRAM_MEMORY_CONFIG))
    hm = hm_cand
    lcf_after = _lcf(dev) if l1_set else lcf
    lns_plan = _share(plan[0], transposed, H, bool(nq))
    if l1_set and plan[2] == 2:
        _c2_delta = 0
        if cols:
            _c2, _c4 = _cb_tiles(cols, plan[1])
            _c2_delta = (_c2 * MG.tile_bytes(ttnn.bfloat8_b)
                         + _c4 * MG.tile_bytes(ttnn.bfloat16)
                         - OUT_ROWS * plan[1] * MG.tile_bytes(ttnn.bfloat16))
        if _cb_bytes(K // TILE, plan[1], 2, lns_plan, x_dt=x.dtype, w_dt=w.dtype) + _c2_delta > lcf_after:
            plan = (plan[0], plan[1], 1)
    if hm and _cb_bytes(K // TILE, plan[1], plan[2], lns_plan, x_dt=x.dtype, w_dt=w.dtype) \
            + (hm + 1) * MG.tile_bytes(ttnn.bfloat16) > lcf_after:
        hm = 0
    STATS[4] += bool(hm)
    b_l1 = ("b" in l1_set) and bool(hm)
    hb8 = False
    if BIAS_B8 and hm and cols and nq == 4 * H and (BIAS_B8_MULTI or (plan[0] == 1 and plan[1] == 4 * H + 1)) and (HB8_ALLOW_L1 or not b_l1):
        _m = (shp[0] * shp[1]) // TILE
        _fine = FINE_SPLIT[arch]
        _split = unit_split(_m, (grid[0] * grid[1]) // plan[0], _fine, False)
        hb8 = all(n == 0 or (r0 % 16 == 0 and n % 16 == 0) for r0, n in _split)
    out_bts.append(_l1_bt if b_l1 else _dr_bt)
    bshape = [1, bias_channels, shp[0], shp[1]] if hm else [shp[0], shp[1], bias_channels]
    outs.append(ttnn.allocate_tensor_on_device(
        ttnn.Shape(bshape), ttnn.bfloat8_b if hb8 else ttnn.bfloat16, ttnn.TILE_LAYOUT, dev,
        ttnn.L1_MEMORY_CONFIG if b_l1 else ttnn.DRAM_MEMORY_CONFIG))
    ws = False
    ws_bufs = 1
    ws_mb = 2
    if (W_STREAM and hm and cols and nq == 4 * H and H > 0 and H % 2 == 0
            and int(w.padded_shape[-1]) // TILE == 4 * H + 1
            and w.dtype == ttnn.bfloat8_b and BIAS_B8 and not b_l1 and grid[0] * grid[1] > 1
            and not (transposed and x.dtype != ttnn.bfloat16 and not TR_B8)):
        _m = (shp[0] * shp[1]) // TILE
        _split1 = unit_split(_m, grid[0] * grid[1], FINE_SPLIT[arch], False)
        _aligned = all(n == 0 or (r0 % 16 == 0 and n % 16 == 0) for r0, n in _split1)
        _req_mb = max(2, int(WS_MB))
        _req_bufs = max(1, min(2, int(WS_BUFS)))
        if _aligned and (not transposed or 16 % _req_mb == 0):
            _tr_nb = (2 if transposed else 0)
            for _wb in ((_req_bufs, 1) if _req_bufs > 1 else (1,)):
                for _mb in ((_req_mb, 2) if _req_mb > 2 else (_req_mb,)):
                    if _ws_cb_bytes(K // TILE, H, bool(transposed), _mb, _wb, x.dtype, w.dtype, hm) <= lcf_after:
                        ws = True
                        ws_bufs = _wb
                        ws_mb = _mb
                        plan = (1, 4 * H + 1, _tr_nb)
                        cols = [(0, 4 * H, 4 * H + 1)]
                        hb8 = True
                        if outs[-1].dtype != ttnn.bfloat8_b:
                            ttnn.deallocate(outs[-1])
                            outs[-1] = ttnn.allocate_tensor_on_device(
                                ttnn.Shape(bshape), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, dev,
                                ttnn.DRAM_MEMORY_CONFIG)
                        break
                if ws:
                    break
    return _launch(x, w, ln_w, ln_b, outs, grid, ckc, eps, H, MT, bias_channels, plan, cols, hm,
                   dev=dev, arch=arch, lcf=lcf_after, out_bts=tuple(out_bts), hb8=hb8,
                   ws=ws, ws_bufs=ws_bufs, ws_mb=ws_mb)


def _hp(outs, H, MT):
    return int(bool(H) and int(outs[0].padded_shape[2]) == (MT + 1) * TILE)


def _launch(x, w, ln_w, ln_b, outs, grid, ckc, eps, H, MT, tag, plan, cols=None, hm=0,
            dev=None, arch=None, lcf=None, out_bts=None, hb8=False, ws=False, ws_bufs=1, ws_mb=2):
    if dev is None:
        dev = x.device()
    if arch is None:
        arch = "wormhole" if _tt().is_wormhole() else "blackhole"
    g, nw, tr = plan
    lns = _share(g, tr, H, bool(cols))
    kt = int(x.shape[-1]) // TILE
    req_mb = ws_mb if ws else (AUTO_CMP_BATCH[arch] if CMP_BATCH is None else int(CMP_BATCH))
    mb = ws_mb if ws else (req_mb if (req_mb > 1 and not lns and tr != 1) else 1)
    if mb > 1 and not ws:
        extra_hm = (hm + mb) * MG.tile_bytes(ttnn.bfloat16) if hm else 0
        if lcf is None:
            try:
                lcf = _lcf(dev)
            except TypeError:
                lcf = None
        if lcf is not None and _cb_bytes(kt, nw, tr, lns, mb, x_dt=x.dtype, w_dt=w.dtype) + extra_hm > lcf:
            mb = 1
    req_mcast = AUTO_W_MCAST[arch] if W_MCAST is None else bool(W_MCAST)
    mcast = req_mcast and g == 1 and not lns and grid[0] * grid[1] > 1
    r_pace = AUTO_R_PACE[arch] if R_PACE is None else int(R_PACE)
    bg_cpu = AUTO_BG_CPU[arch] if BG_CPU is None else bool(BG_CPU)
    # x's buffer type is in the reader's compile-time args (TensorAccessorArgs): an L1 pair (the ending
    # block's transpose) must not reuse a DRAM pair's program. Same for each output's buffer type.
    if out_bts is None:
        out_bts = tuple(o.memory_config().buffer_type for o in outs)
    key = (dev.id(), x.memory_config().buffer_type, out_bts, str(x.dtype), str(w.dtype),
           str(x.padded_shape), str(w.padded_shape), H, tag,
           tuple(grid), ckc, float(eps), plan, ABL, STAGGER, LN_BLK, OUT_ROWS, SPLIT,
           tuple(FINE_SPLIT.values()), RB, LN_SHARE, tuple(LN_SHARE_WIDE.values()), tuple(cols or ()),
           _hp(outs, H, MT), hm, bool(hb8), r_pace, bg_cpu, mb, BBLK if mb > 1 else 0, mcast,
           C1_MIN, bool(LN_FAST), bool(ws), int(ws_bufs) if ws else 0,
           LN_FIDELITY, LN_OP_FID, bool(LN_MMRED_FAST))
    entry = _CACHE.get(key)
    if entry is None:
        entry = _CACHE[key] = _build(x, w, ln_w, ln_b, outs, grid, ckc, eps, H, MT, tr, g, nw,
                                     cols, hm, mb, mcast, r_pace, bg_cpu, hb8=hb8, ws=ws, ws_bufs=ws_bufs)
    addrs = (x.buffer_address(), w.buffer_address(), ln_w.buffer_address(), ln_b.buffer_address(),
             *(o.buffer_address() for o in outs))
    mpd = MG.bound_mpd(entry, dev, addrs)
    if mpd is None:
        pd, pks = MG.descriptor(entry)
        pks[0].common_runtime_args = [addrs[0], addrs[1], addrs[2], addrs[3]] + entry.get("mc", [])
        pks[1].common_runtime_args = list(addrs[4:])
        mpd = MG.remember_bound_mpd(entry, dev, addrs, pd)
    try:
        ttnn.generic_op([x, w, ln_w, ln_b] + outs, mpd)
    except RuntimeError as exc:
        # `_plan` priced the CBs against the largest free L1 block. Where that block is a hole above a live
        # buffer (an L1 pair) rather than the bottom region the CBs take, the launch refuses: decline.
        if "circular buffers" not in str(exc):
            raise
        for o in outs:
            ttnn.deallocate(o)
        return _reject("cb_clash", x)
    STATS[0] += 1
    if H:
        return tuple(outs[:3]), outs[3], outs[4]
    return outs[0]


def ln_proj(x, ln_w, ln_b, w, ckc, grid, eps=1e-5):
    """`layer_norm(x) @ w` in one kernel for a narrow `w` ([K, n], n <= 2 tiles), or None (nothing
    allocated). The pair-bias projections (lever `apb_ln`) read the whole normed pair to write one
    tile of width; here the normed tile never leaves L1. `x` [B, S, K] bf16 TILE DRAM, out [B, S, n]."""
    if not _tt().lever("apb_ln"):
        return None
    why = _check(x, w, ln_w, ln_b, ckc)
    if why:
        return _reject(why, x)
    shp = [int(d) for d in x.shape]
    n = int(w.shape[-1])
    if int(w.shape[0]) != shp[-1] or w.padded_shape[-1] > 2 * TILE:
        return _reject("weight_shape", x)
    plan = _plan(shp[-1] // TILE, int(w.padded_shape[-1]) // TILE, False, x.device(), grid[0] * grid[1], x_dt=x.dtype, w_dt=w.dtype)
    if plan is None:
        return _reject("l1", x)
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([shp[0], shp[1], n]), ttnn.bfloat16, ttnn.TILE_LAYOUT,
                                         x.device(), ttnn.DRAM_MEMORY_CONFIG)
    return _launch(x, w, ln_w, ln_b, [out], grid, ckc, eps, 0, int(x.padded_shape[-2]) // TILE, "proj", plan)
