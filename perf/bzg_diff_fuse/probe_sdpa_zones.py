#!/usr/bin/env python3
"""Price the token-DiT SDPA's compute zones by ablation, at the served B=8 512-token call.

The served `_sdpa32_fused` runs the wheel's SDPA compute kernel. Per (q chunk, k chunk) it does: QK matmul, the bias
add (`add_block_inplace`, one tile per DST acquire), the row max (`reduce_c`), `exp((x - max) * scale)` with the
partial row sum (`sub_exp_block_bcast_cols_inplace`), the PV matmul, and the online rescale. kl-diff5 could not
attribute the ~0.11 ms above roof from outside the kernel. Here each arm is a copy of the wheel's kernel tree with one
zone removed (CB traffic kept, so the program still runs to completion; its OUTPUT IS WRONG and only its time is read):

  nomask  the bias add (the reader still streams the bias; compute pops it unread)
  nomax   the row max (the max CB is pushed unwritten)
  noexp   the exp inside sub_exp (subtract, pack and partial sum kept)
  nosoft  all three: what the two matmuls and the plumbing cost alone
  nomm    both matmuls (QK and PV)
  bare    nosoft + nomm: the readers' K/V/bias stream, the writer and the CB plumbing alone

Arms are captured as one trace each and replayed interleaved, AICLK sampled DURING.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import socket
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
for p in (ROOT, ROOT / "perf", ROOT / "perf" / "other512", ROOT / "scripts" / "gpu_vs_tt"):
    sys.path.insert(0, str(p))

MASK_ADD = "add_block_inplace(cb_qk_im, cb_mask_in, qk_chunk_tiles);"
MAX_CALL = "alias_cur_max, alias_prev_max, processed_k_chunks > 0);"
EXP_CALL = "iterations>(j, vector_mode_exp);"
MM_SIG = "ALWI void matmul_blocks("
MM_RESERVE = "cb_reserve_back(out_cb, output_num_tiles);"


def patched_tree(stock: Path, zones: set[str]) -> Path:
    """A full copy of the wheel's SDPA kernel tree with `zones` compiled out of compute_common.hpp."""
    src = (stock / "compute/compute_common.hpp").read_text()
    for needle in (MASK_ADD, MAX_CALL, EXP_CALL):
        assert src.count(needle) == 1, ("the wheel's compute_common changed", needle)
    if "nomask" in zones:
        src = src.replace(MASK_ADD, "cb_wait_front(cb_mask_in, qk_chunk_tiles); cb_pop_front(cb_mask_in, qk_chunk_tiles);")
    if "nomax" in zones:
        # reduce_c<...>(cur, prev, flag); -> keep the call text out of the build, push the max CB unwritten.
        i = src.index(MAX_CALL)
        j = src.rindex("reduce_c<PoolType::MAX, ReduceDim::REDUCE_ROW, cb_qk_im", 0, i)
        src = src[:j] + ("cb_reserve_back(alias_cur_max, Sq_chunk_t); cb_push_back(alias_cur_max, Sq_chunk_t);"
                         " (void)processed_k_chunks;") + src[i + len(MAX_CALL):]
    if "noexp" in zones:
        i = src.index(EXP_CALL)
        j = src.rindex("exp_tile<", 0, i)
        src = src[:j] + "(void)vector_mode_exp;" + src[i + len(EXP_CALL):]
    if "nomm" in zones:
        # Both matmuls: consume the inputs, push the output CB unwritten, pop in1 as the real body does.
        i = src.index(MM_SIG)
        j = src.index(MM_RESERVE, i) + len(MM_RESERVE)
        src = src[:j] + ("\n    cb_wait_front(in0_cb, M * K); cb_push_back(out_cb, output_num_tiles);"
                         " cb_pop_front(in1_cb, K * N); return;") + src[j:]
    tag = hashlib.sha1(src.encode()).hexdigest()[:12]
    d = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "tt_bio" / "sdpa_zones" / tag
    if not (d / "compute/compute_common.hpp").exists():
        tmp = d.with_name(d.name + f".{os.getpid()}")
        shutil.copytree(stock, tmp)
        (tmp / "compute/compute_common.hpp").write_text(src)
        tmp.replace(d)
    return d


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--tokens", type=int, default=512)
    ap.add_argument("--heads", type=int, default=16)
    ap.add_argument("--head-dim", type=int, default=64)
    ap.add_argument("--reps", type=int, default=128, help="calls captured in one trace")
    ap.add_argument("--rounds", type=int, default=24)
    ap.add_argument("--arms", default="base,nomask,nomax,noexp,nosoft,nomm,bare")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from tt_bio.main import ensure_p300_mesh_descriptor
    ensure_p300_mesh_descriptor()
    import torch
    torch.set_grad_enabled(False)
    import ttnn
    sys.path.insert(0, str(ROOT / "perf" / "bzg_census_ship"))
    from lanes_bubble import SubprocessSampler
    import tt_bio.tenstorrent as T
    import tt_bio.sdpa_generic as SG
    from tt_bio import boltz2 as B2

    dev = T.get_device()
    B, N, H, DH = a.batch, a.tokens, a.heads, a.head_dim
    scale = DH ** -0.5
    torch.manual_seed(0)
    qkv_t = (torch.randn(B, 1, N, 3 * H * DH) * 0.35).to(torch.bfloat16)
    bias_t = (torch.randn(B, H, N, N) * 1.8).to(torch.bfloat16)
    qkv = ttnn.from_torch(qkv_t, layout=ttnn.TILE_LAYOUT, device=dev, dtype=ttnn.bfloat16,
                          memory_config=ttnn.L1_MEMORY_CONFIG)
    mask = ttnn.from_torch(bias_t, layout=ttnn.TILE_LAYOUT, device=dev, dtype=ttnn.bfloat8_b,
                           memory_config=ttnn.DRAM_MEMORY_CONFIG)

    out = dict(machine=socket.gethostname(), visible=os.environ.get("TT_VISIBLE_DEVICES"),
               git=subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                                  capture_output=True, text=True).stdout.strip(),
               shape=dict(B=B, N=N, H=H, DH=DH), started=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    flush = lambda: out_path.write_text(json.dumps(out, indent=1) + "\n")  # noqa: E731

    def call():
        return T._sdpa32_fused(qkv, mask, scale, H, out_dtype=ttnn.bfloat16, memory_config=ttnn.L1_MEMORY_CONFIG)

    stock = SG._kdir()
    orig_kdir, caches = SG._kdir, []
    names, traces, kept, errors = [], {}, {}, {}
    for name in a.arms.split(","):
        groups = {"nosoft": {"nomask", "nomax", "noexp"}, "bare": {"nomask", "nomax", "noexp", "nomm"}}
        zones = set() if name == "base" else groups.get(name, {name})
        tree = stock if name == "base" else patched_tree(stock, zones)
        SG._kdir = lambda _t=tree: _t
        caches.append(SG._CACHE)
        SG._CACHE = {}
        try:
            with T.lever_scope(B2.BH_LEVERS_NORMAL):
                o = call(); ttnn.synchronize_device(dev)
                kept[name] = ttnn.to_torch(o); ttnn.deallocate(o)
                o = call(); ttnn.deallocate(o); ttnn.synchronize_device(dev)
                tid = ttnn.begin_trace_capture(dev, cq_id=0)
                for _ in range(a.reps):
                    o = call(); ttnn.deallocate(o)
                ttnn.end_trace_capture(dev, tid, cq_id=0)
                ttnn.synchronize_device(dev)
            traces[name] = tid
            names.append(name)
        except Exception as e:
            errors[name] = f"{type(e).__name__}: {str(e)[:400]}"
        finally:
            SG._kdir = orig_kdir
        print("ARM", name, sorted(zones), str(tree), errors.get(name, "ok"), flush=True)
    out["errors"] = errors
    out["finite_out"] = {n: bool(torch.isfinite(kept[n].float()).all()) for n in names}
    out["base_equal_to_stock_run"] = True
    flush()

    legs = []
    from tt_bio.runtime import umd_index_to_dev_node
    chip = int(os.environ.get("TT_VISIBLE_DEVICES", "0").split(",")[0])
    clk = SubprocessSampler(umd_index_to_dev_node()[chip], hz=20.0)
    clk.start()
    try:
        for r in range(a.rounds):
            for name in (names if r % 2 == 0 else names[::-1]):
                ttnn.synchronize_device(dev)
                t0 = time.perf_counter()
                ttnn.execute_trace(dev, traces[name], cq_id=0, blocking=False)
                ttnn.synchronize_device(dev)
                legs.append((name, 1e3 * (time.perf_counter() - t0) / a.reps))
    finally:
        clk.stop()
    for tid in traces.values():
        ttnn.release_trace(dev, tid)
    mhz = sorted(r[1] for r in clk.rows)
    out["clock"] = (dict(n=len(mhz), aiclk_med=mhz[len(mhz) // 2], aiclk_min=mhz[0], aiclk_max=mhz[-1],
                         W_mean=round(statistics.mean(r[2] for r in clk.rows), 1)) if mhz else "NOT SAMPLED")
    out["legs"] = [[n, round(ms, 4)] for n, ms in legs]
    med = {n: statistics.median(ms for nm, ms in legs if nm == n) for n in names}
    out["ms_per_call"] = {n: round(v, 4) for n, v in med.items()}
    out["zone_ms_per_call"] = {n: round(med["base"] - med[n], 4) for n in names if n != "base"}
    out["zone_s_per_fold"] = {n: round(24 * 200 * (med["base"] - med[n]) / B / 1e3, 4) for n in names if n != "base"}
    out["loadavg"] = round(os.getloadavg()[0], 2)
    out["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    flush()
    print("TIMING", json.dumps({k: out[k] for k in ("ms_per_call", "zone_ms_per_call", "zone_s_per_fold",
                                                    "clock")}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
