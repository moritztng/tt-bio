"""In-situ probe of `dit_sparse_a2t`: run perf/spd/bench.py with one half of the lever disabled, or with both
halves checked against float64 on every eager (non-captured) call.

A2T_PROBE=nosparse  sparse_bmm declines (dense matmul runs), the 2D-mcast a2t linear stays
A2T_PROBE=nopc      the a2t linear runs its default config, sparse_bmm stays
A2T_PROBE=check     both stay; each eager call is compared with a float64 torch reference

Usage: A2T_PROBE=<mode> python perf/bzg_a2t_fix/probe.py <bench.py args...>
"""
import os, runpy, sys
from pathlib import Path

import torch
import ttnn
from tt_bio import sparse_bmm as SB, tenstorrent as T

MODE = os.environ.get("A2T_PROBE", "check")  # base: lever as shipped, no checks
LOG = []


def _say(msg):
    print(f"[a2t-probe] {msg}", file=sys.stderr, flush=True)


def _rel(a, b):
    return float((a - b).norm() / (b.norm() + 1e-30)), float((a - b).abs().max())


_sparse = SB.sparse_bmm


def sparse_bmm(w, x, starts, k_span, ckc=None, memory_config=ttnn.DRAM_MEMORY_CONFIG):
    if MODE == "nosparse":
        return None
    out = _sparse(w, x, starts, k_span, ckc, memory_config)
    if MODE.startswith("check") and out is not None and not T.CAPTURING[0] and len(LOG) < 400:
        W = ttnn.to_torch(w).double(); X = ttnn.to_torch(x).double(); O = ttnn.to_torch(out).double()
        ref = torch.matmul(W, X)
        st = ttnn.to_torch(starts).to(torch.int64).flatten()
        B, M, K = W.shape; Mt, Kt = M // 32, K // 32
        nz = (W != 0).view(B, Mt, 32, Kt, 32).any(4).any(2).reshape(B * Mt, Kt)
        miss = 0
        for r in range(B * Mt):
            ks = nz[r].nonzero().flatten()
            if ks.numel() and (int(ks.min()) < int(st[r]) or int(ks.max()) >= int(st[r]) + k_span):
                miss += 1
        rel, mx = _rel(O, ref)
        bad_rows = ((O - ref).abs().amax(-1) > 0.05 * (ref.abs().amax() + 1e-9)).nonzero()
        bt = lambda t: str(t.memory_config().buffer_type).split(".")[-1]  # noqa: E731
        retry = ""
        if not rel < 1e-2:
            xd = ttnn.to_memory_config(x, ttnn.DRAM_MEMORY_CONFIG)
            wd = ttnn.to_memory_config(w, ttnn.DRAM_MEMORY_CONFIG)
            o2 = _sparse(wd, xd, starts, k_span, ckc, memory_config)
            r2, _ = _rel(ttnn.to_torch(o2).double(), ref)
            o3 = _sparse(w, x, starts, k_span, ckc, memory_config)
            r3, _ = _rel(ttnn.to_torch(o3).double(), ref)
            retry = f" retry_dram_operands_rel={r2:.3e} retry_same_operands_rel={r3:.3e}"
        _say(f"buffers w={bt(w)} x={bt(x)} out={bt(out)} starts={bt(starts)}{retry}")
        LOG.append(("sparse", tuple(W.shape), tuple(X.shape), k_span, rel, mx, miss))
        _say(f"sparse W{tuple(W.shape)} X{tuple(X.shape)} k_span={k_span} rel_l2_f64={rel:.3e} max={mx:.3e} "
             f"window_miss_rows={miss} bad_rows={bad_rows.shape[0]} first={bad_rows[:4].tolist()}")
    return out


SB.sparse_bmm = sparse_bmm
_linear = ttnn.linear


def _is_a2t(kw):
    pc = kw.get("program_config")
    return isinstance(pc, ttnn.MatmulMultiCoreReuseMultiCastProgramConfig) and pc.fused_activation is not None


def linear(x, w, *a, **kw):
    if not _is_a2t(kw):
        return _linear(x, w, *a, **kw)
    if MODE == "nopc":
        kw.pop("program_config")
        return _linear(x, w, *a, activation="relu", core_grid=T.CORE_GRID_MAIN, **kw)
    out = _linear(x, w, *a, **kw)
    if MODE.startswith("check") and not T.CAPTURING[0] and len(LOG) < 400:
        pc = kw["program_config"]
        X = ttnn.to_torch(x).double(); Wt = ttnn.to_torch(w).double(); O = ttnn.to_torch(out).double()
        ref = torch.relu(torch.matmul(X, Wt))
        rel, mx = _rel(O, ref)
        rowerr = (O - ref).abs().amax(-1).flatten()
        bad = (rowerr > 0.05 * (ref.abs().amax() + 1e-9)).nonzero().flatten()
        LOG.append(("a2t_lin", tuple(X.shape), rel, mx, int(bad.numel())))
        _say(f"a2t_lin X{tuple(X.shape)} per_core_M={pc.per_core_M} out_block_h={pc.out_block_h} "
             f"Mt={X.shape[-2] // 32} rel_l2_f64={rel:.3e} max={mx:.3e} bad_rows={bad.numel()} "
             f"first_bad_row={int(bad[0]) if bad.numel() else -1} (tile {int(bad[0]) // 32 if bad.numel() else -1})")
    return out


ttnn.linear = linear
_say(f"mode={MODE}")
bench = Path(__file__).resolve().parents[1] / "spd" / "bench.py"
sys.argv = [str(bench)] + sys.argv[1:]
runpy.run_path(str(bench), run_name="__main__")
