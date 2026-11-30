"""Print every size-derived kernel plan at every 32-token bucket, without a device, and flag the buckets that stick out.

`bmm_res` took 23 column blocks at 736 tokens (a prime tile count) and the trimul call ran 4.7x slow there. Nothing
read that bucket, so nothing saw it. This walks each planner that derives a block count, a chunk or a fallback from
the token count over the whole ladder on a Wormhole Galaxy chip and a Blackhole p150a, and marks:

  FALLBACK  the plan declines or pads at a bucket below one where it does not (a ceiling at the top is not flagged)
  SPIKE     the plan's cost proxy is >= --bar above BOTH neighbours (a step to a new level is not flagged)
  DIP       same, below (a bucket that is much cheaper than its neighbours is the same finding seen from the side)

The cost proxy is per planner (blocks, re-reads, padded area) and is a count, not a time. A flag names a bucket to
measure per call on a chip, it is not a measurement.

    python perf/spd/plan_walk.py                    # both parts, 64..2048
    python perf/spd/plan_walk.py --part wh --only dit_sdpa,bmm_res --json out.json
"""
from __future__ import annotations

import argparse
import contextlib
import json
import sys
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
import ttnn  # noqa: E402
from tt_bio import bmm_res, opendde, protenix, shsdpa, triatt_bw  # noqa: E402
from tt_bio import sdpa_generic as SG  # noqa: E402
from tt_bio import tenstorrent as T  # noqa: E402
from tt_bio import trimul_tail  # noqa: E402

GIB = 2 ** 30
# What each part reports with a device open (tt_bio/tenstorrent.py::_l1_total_bytes, _l1_bank_bytes).
PARTS = {
    "wh": dict(arch="wormhole_b0", grid=(8, 9), l1_unreserved=1466080, l1_bank=1395424, dram=12 * GIB),
    "bh": dict(arch="blackhole", grid=(13, 10), l1_unreserved=1532416, l1_bank=1461760, dram=32 * GIB),
}
_GRID_GLOBALS = ("_IS_SMALL_GRID", "SEQ_LEN_MORE_CHUNKING", "TRANSITION_BATCH_CHUNKING_THRESHOLD",
                 "TRANSITION_W_CHUNKING_THRESHOLD", "TRIANGLE_ATT_CHUNK_SIZE_FAST", "TRANSITION_W_CHUNK_SIZE",
                 "TRIANGLE_MULT_L1_MAX_SEQ_FAST", "SMALL_GRID_SEQ_TILE", "SMALL_GRID_PAIR_TILE_AREA",
                 "SMALL_GRID_MSA_TILE_AREA", "TRIANGLE_MULT_L1_MAX_SEQ", "TRANSITION_L1_CHUNK_BYTES_PER_CORE",
                 "TRIATT_CHUNK_L1_SPILL_BYTES", "_FP32_SOFTMAX_L1_GRID", "COMPUTE_GRID_MAIN", "CORE_GRID_MAIN")


def _clear_caches():
    for v in vars(T).values():
        if callable(getattr(v, "cache_clear", None)):
            v.cache_clear()


@contextlib.contextmanager
def part(name):
    """The engine's module state as it is with this part open, with no device opened."""
    p = PARTS[name]
    saved = {n: getattr(T, n) for n in _GRID_GLOBALS}
    gx, gy = p["grid"]
    with mock.patch.object(T, "_sysfs_arch", lambda: p["arch"]), \
         mock.patch.object(T.ttnn, "get_max_worker_l1_unreserved_size", lambda: p["l1_unreserved"]), \
         mock.patch.object(T, "_l1_bank_bytes", lambda: p["l1_bank"]), \
         mock.patch.object(T, "_l1_total_bytes", lambda device=None: p["l1_bank"] * gx * gy), \
         mock.patch.object(T, "_dram_total_bytes", lambda device=None: p["dram"]):
        try:
            T.COMPUTE_GRID_MAIN, T.CORE_GRID_MAIN = (gx, gy), ttnn.CoreGrid(y=gy, x=gx)
            _clear_caches()
            T._apply_grid_thresholds((gx, gy))
            _clear_caches()
            yield p
        finally:
            for n, v in saved.items():
                setattr(T, n, v)
            _clear_caches()


# ---- planners: n tokens -> (plan as printed, cost proxy or None, True when the plan is a fallback) ----------------
BF16 = 2 * 1024      # bytes a bf16 tile


def _bmm_res(n, transpose_a=False):
    """Trimul's blocked einsum: column blocks of the [N, N] output, each one more read of a[c]."""
    nt = n // 32
    ns, depth = bmm_res._plan(nt, nt, BF16, BF16, transpose_a=transpose_a)
    return f"{ns}x{bmm_res._nb(nt, ns) if ns else 0} d{depth}", ns or None, ns == 0


def _pad_area(n, q, k):
    return (-(-n // q) * q) * (-(-n // k) * k) / (n * n)


def _dit_sdpa(n):
    """Token DiT's stock fused SDPA under `dit_chunk`: one chunk for q and k. Proxy: padded q x k area over n^2, times
    the k chunks each row reduces over relative to 256-wide ones."""
    c = T._dit_sdpa_chunk(n)
    return f"q=k={c}", _pad_area(n, c, c), n % c != 0


def _sdpa32(n):
    """`_sdpa32`: the token axis padded to 128. Proxy: padded area over n^2."""
    r = T.sdpa32_rows(n)
    c = T.sdpa32_chunk(r)
    return f"rows {r} chunk {c}", (r / n) ** 2, False


def _sdpa_shipped(n):
    """The stock SDPA's (q, k) chunks for a square call. Proxy: padded area over n^2."""
    q, k = T._sdpa_chunks_shipped(n, n)
    return f"q{q} k{k}", _pad_area(n, q, k), n % k != 0


def _triatt(heads, head_dim, dtype):
    def f(n):
        """Triangle attention's SDPA ladder, widest first. The fused kernel declines a padded mask, so it needs a k
        chunk that divides n; a fallback here is a bucket whose only dividing k is the whole row (which stops fitting
        L1 as n grows) while the shipped pick pads. Which rung fits is a device question, so no proxy."""
        qs = T._tri_att_q_chunks(n, n)
        ks = T._tri_att_k_chunks(n, n, heads, head_dim, dtype)
        div = [b for b in ks if n % b == 0 and b < n] or [b for b in (T._sdpa_chunks_shipped(n, n)[1],) if n % b == 0]
        return f"q{'/'.join(map(str, qs))} k{'/'.join(map(str, ks))}", None, not div
    return f


def _trimul_chunk(hidden):
    def f(n):
        """Hidden-channel chunk of the trimul loop. Proxy: chunks per call."""
        c = T._trimul_chunk_size(n, hidden)
        return f"c{c}", hidden / c, False
    return f


def _t1_cap(c_z, sets):
    def f(n):
        """T1's output cap (a, b and g_out, 3 * c_z channels of bf16) under the model's served lever set for this
        part. Over the cap every trimul call declines to the channel loop. Proxy: none, the plan is serve or decline."""
        with T.levers(sets[T._sysfs_arch()]):
            cap = T._trimul_inproj_budget(n, c_z, 1) * (
                3 if T.lever("trimul_t1_3g") else 2 if T.lever("trimul_t1_2g") else 1)
            if T.lever("trimul_t1_part"):
                cap = T._single_shot_budget(cap, T._dram_total_bytes())
        need = 3 * c_z * n * n * 2
        return f"{need / GIB:.2f} of {cap / GIB:.2f} GiB" + ("" if need <= cap else " declines"), None, need > cap
    return f


def _trimul_ibw(n):
    """K block width of the stock trimul matmul: widest divisor of the tile count in the band. Proxy: K blocks."""
    nt = n // 32
    w = T._trimul_in0_block_w(nt)
    return f"ibw {w}", nt / w, False


class _Pair:
    """Stands in for a bf16 device tensor where a planner reads only the shape and the dtype."""
    dtype = ttnn.bfloat16

    def __init__(self, *shape):
        self.shape = self.padded_shape = list(shape)


def _pair_proj(c):
    """A pair projection [1, n, n, c] x [c, c] with a DRAM result. Proxy: K blocks an output tile is built in."""
    def f(n):
        cfg = T._pair_proj_dram_config(_Pair(1, n, n, c), _Pair(c, c))
        if cfg is None:       # below one tile row a core a 1D split has nothing to give; anywhere else it is a finding
            gx, gy = T.COMPUTE_GRID_MAIN
            return "ttnn's plan", None, n * n // 32 >= gx * gy
        return f"{cfg.per_core_M} rows/core, drain {cfg.out_block_h}x{cfg.out_block_w}, K block {cfg.in0_block_w}", \
            (c // 32) / cfg.in0_block_w, False
    return f


def _ttnn_drain(c):
    """What `ttnn.linear(core_grid=...)` plans for the same projection: ceil(m_tiles / cores) rows a core, drained in
    the largest divisor pair that fits. Proxy: column blocks of the output row (each one more pass over the rows)."""
    def f(n):
        gx, gy = T.COMPUTE_GRID_MAIN
        rows, nt = -(-(n * n // 32) // (gx * gy)), c // 32
        h, w = T._ttnn_1d_drain(rows, nt, lambda h, w: 2 * h * BF16 + 2 * w * BF16 + h * w * (BF16 + 2 * BF16),
                                T._matmul_cb_budget())
        return f"{rows} rows/core, drain {h}x{w}", nt / w, False
    return f


def _t2cm16(n):
    """`pair_tail_cm` (RFD4): on only where halving the units lifts the core-round balance."""
    gx, gy = T.COMPUTE_GRID_MAIN
    on = trimul_tail.t2cm_stream16_fits(n, gx * gy)
    return "on" if on else "off", None, not on


def _opm_proj(n):
    """OPM projection row blocks at J = n (rows = n). Proxy: blocks over the fewest that hold OPM_PROJ_BLOCK_ROWS."""
    nb = T.opm_proj_blocks(n, n)
    return f"{nb} blocks", nb / max(1, -(-n * n // T.OPM_PROJ_BLOCK_ROWS)), False


def _pwa_rows(heads):
    def f(n):
        """PWA fused head path: MSA rows per block. Proxy: bytes per block over the budget, inverted."""
        r = T.pwa_fused_row_block(n, heads)
        return f"{r} rows", T.PWA_DEPTH_BUDGET_BYTES / (r * n * heads * 64), False
    return f


def _shsdpa(B, H):
    def f(n):
        """Single-head SDPA split. Proxy: busiest core's cost in q tiles per token tile."""
        gx, gy = T.COMPUTE_GRID_MAIN
        q, (bpf, hpf, qpf) = shsdpa.plan(B, H, n, gx * gy)
        nq = -(-(n // 32) // (q // 32))
        units = -(-B // bpf) * -(-H // hpf) * -(-nq // qpf)
        return f"q{q} pf{bpf}/{hpf}/{qpf}", units * (q // 32 + shsdpa.UNIT_COST_TILES) / (n // 32), False
    return f


def _triatt_bw(H, d):
    def f(n):
        """Triangle attention backward (design models): query chunk tiles. Proxy: query chunks."""
        p = triatt_bw.serving_plan(n, H, n, d, T.COMPUTE_GRID_MAIN)
        if p is None:
            return "none", None, True
        return f"Qt {p['Qt']}/{p['Nt']}" + (" v2" if p["v2"] else ""), p["Nt"] / p["Qt"], False
    return f


def _transition_shard(hidden, c):
    def f(n):
        """Sharded pair transition at one token row per block (mt = n / 32 row tiles)."""
        g = T._transition_shard_grid(n // 32, hidden // 32, c // 32)
        return (f"{g[0]}x{g[1]}" if g else "none"), (n // 32 / g[1] if g else None), g is None
    return f


def _grid_q(work):
    def f(n):
        """Stock SDPA q chunk that fills one pass of the grid at `work` units per chunk. Proxy: padded q rows."""
        q = T._sdpa_q_chunk(n, work)
        return f"q{q}", -(-n // q) * q / n, n % q != 0
    return f


def _msa_rows(M):
    def f(n):
        """MSA row tile at depth M (small grids only). Proxy: row blocks over L."""
        r = T.msa_row_tile(n, M)
        return (f"{r} rows" if r else "single"), (-(-n // r) if r else 1) / (n / 32), False
    return f


PLANNERS = {
    "bmm_res": _bmm_res,
    "bmm_res_ta": lambda n: _bmm_res(n, True),
    "trimul_ibw": _trimul_ibw,
    "trimul_chunk_c128": _trimul_chunk(128),
    "trimul_chunk_c384": _trimul_chunk(384),
    "t2cm16": _t2cm16,
    **{f"pair_proj_c{c}": (_pair_proj(c), 2048) for c in (128, 256, 320, 384, 448)},
    **{f"ttnn_drain_c{c}": _ttnn_drain(c) for c in (128, 256, 320, 384, 448)},
    "triatt_h4_d32_bf16": _triatt(4, 32, ttnn.bfloat16),
    "triatt_h12_d32_bf16": _triatt(12, 32, ttnn.bfloat16),
    "triatt_bw_h4_d32": _triatt_bw(4, 32),
    "sdpa_shipped": _sdpa_shipped,
    "sdpa_grid_q_w16": _grid_q(16),
    "dit_sdpa": _dit_sdpa,
    "sdpa32": _sdpa32,
    "shsdpa_b1_h16": _shsdpa(1, 16),
    "shsdpa_b5_h16": _shsdpa(5, 16),
    "opm_proj": _opm_proj,
    "pwa_rows_h8": _pwa_rows(8),
    "transition_shard_c128": _transition_shard(512, 128),
    "msa_rows_m2048": _msa_rows(2048),
    # Fallbacks the whole ladder is held to: (planner, top served bucket). A decline below the top is flagged.
    "t1_cap_opendde": (_t1_cap(384, {"wormhole_b0": opendde.NORMAL_LEVERS, "blackhole": opendde.BH_NORMAL_LEVERS}), 1536),
    "t1_cap_mol1": (_t1_cap(448, {"wormhole_b0": protenix.MOL1_WH, "blackhole": protenix.MOL1_BH}), 1536),
    "t1_cap_protenix_v2": (_t1_cap(256, {"wormhole_b0": protenix.WH_V2_NORMAL, "blackhole": protenix.BH_V2_NORMAL}), 1536),
}


def _smallest_factor_note(nt):
    f = next((d for d in range(2, int(nt ** 0.5) + 1) if nt % d == 0), nt)
    if f == nt:
        return "prime" if nt > 10 else ""
    big = max(p for p in range(2, nt + 1) if nt % p == 0 and all(p % q for q in range(2, int(p ** 0.5) + 1)))
    return f"{nt // big}x{big}" if big > 10 else ""


def walk(name, fn, lo, hi, bar):
    fn, served_to = fn if isinstance(fn, tuple) else (fn, 0)
    rows = []
    for n in range(lo, hi + 1, 32):
        try:
            plan, cost, fb = fn(n)
        except Exception as e:  # noqa: BLE001  a planner that raises at a bucket is itself the finding
            plan, cost, fb = f"RAISES {type(e).__name__}: {str(e)[:60]}", None, True
        rows.append(dict(tokens=n, tiles=_smallest_factor_note(n // 32), plan=plan, cost=cost, fallback=fb, flag=""))
    top = max((r["tokens"] for r in rows if not r["fallback"]), default=0)
    for r in rows:
        if r["fallback"] and (r["tokens"] < top or r["tokens"] <= served_to):
            r["flag"] = "FALLBACK"
    for a, r, b in zip(rows, rows[1:], rows[2:]):
        if r["flag"]:
            continue
        if None not in (a["cost"], r["cost"], b["cost"]):
            hi, lo = max(a["cost"], b["cost"]), min(a["cost"], b["cost"])
            if r["cost"] >= bar * hi:          # above BOTH neighbours: a step up to a new level is not a spike
                r["flag"] = f"SPIKE {r['cost'] / hi:.2f}x"
            elif r["cost"] * bar <= lo:
                r["flag"] = f"DIP {r['cost'] / lo:.2f}x"
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--part", choices=[*PARTS, "both"], default="both")
    ap.add_argument("--lo", type=int, default=64)
    ap.add_argument("--hi", type=int, default=2048)
    ap.add_argument("--bar", type=float, default=1.3, help="cost proxy over both neighbours that flags a bucket")
    ap.add_argument("--only", default="", help="comma-separated planner names")
    ap.add_argument("--flags-only", action="store_true", help="print only flagged buckets")
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    names = [s for s in a.only.split(",") if s] or list(PLANNERS)
    out = {}
    for pn in PARTS if a.part == "both" else [a.part]:
        with part(pn):
            out[pn] = {k: walk(k, PLANNERS[k], a.lo, a.hi, a.bar) for k in names}
    for pn, tables in out.items():
        for k, rows in tables.items():
            flagged = [r for r in rows if r["flag"]]
            print(f"\n## {pn} {k}: {len(flagged)} flagged of {len(rows)} buckets")
            for r in (flagged if a.flags_only else rows):
                cost = "" if r["cost"] is None else f"{r['cost']:.3g}"
                print(f"  {r['tokens']:5d} {r['tiles']:>6s}  {r['plan']:<34s} {cost:>8s}  {r['flag']}")
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
