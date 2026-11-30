#!/usr/bin/env python3
"""Run a harness with every L1-asking `_pair_proj_linear` call logged by operand signature.

    python perf/spd/pp_trace.py perf/of3_4xpd/xmodel_ab.py --model mol1 --size 544 ...

Mol-1's trimul output projection takes 4.0 ms a call alone at 512 and 4.5 ms at 544, but 11.6 ms inside a 544 fold.
Same plan, same shape, so the difference is what the fold hands the call. Per signature (shape, padded shape, dtype
and memory of x and w) this prints calls, synced seconds and how many program-cache entries the calls added.
"""
import atexit, collections, json, runpy, sys, time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
import ttnn  # noqa: E402
from tt_bio import tenstorrent as tt  # noqa: E402

SIG = collections.OrderedDict()
_inner = tt._pair_proj_linear


def _desc(t):
    mc = t.memory_config()
    return (tuple(int(d) for d in t.shape), tuple(int(d) for d in t.padded_shape), str(t.dtype).split(".")[-1],
            str(mc.buffer_type).split(".")[-1], str(mc.memory_layout).split(".")[-1])


def traced(x, w, ckc, dtype, l1_out=False, **kw):
    if not l1_out:
        return _inner(x, w, ckc, dtype, l1_out=l1_out, **kw)
    dev = x.device()
    key = json.dumps([_desc(x), _desc(w), sorted(k for k, v in kw.items() if v is not None and v is not False)])
    mv = ttnn.get_memory_view(dev, ttnn.BufferType.L1)
    l1_used = int(mv.total_bytes_allocated_per_bank)
    n0 = dev.num_program_cache_entries()
    ttnn.synchronize_device(dev)
    t0 = time.perf_counter()
    out = _inner(x, w, ckc, dtype, l1_out=l1_out, **kw)
    ttnn.synchronize_device(dev)
    s = SIG.setdefault(key, {"calls": 0, "s": 0.0, "new_programs": 0, "ms_first8": [], "l1_used_per_bank": {},
                             "out": None})
    dt = time.perf_counter() - t0
    s["calls"] += 1; s["s"] += dt; s["new_programs"] += dev.num_program_cache_entries() - n0
    s["l1_used_per_bank"][l1_used] = s["l1_used_per_bank"].get(l1_used, 0) + 1
    if len(s["ms_first8"]) < 8:
        s["ms_first8"].append(round(1e3 * dt, 2))
    s["out"] = _desc(out)
    return out


@atexit.register
def _dump():
    for key, s in SIG.items():
        print("PP_TRACE", json.dumps({"sig": json.loads(key), **s, "ms_per_call": round(1e3 * s["s"] / s["calls"], 3)}),
              flush=True)


tt._pair_proj_linear = traced
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
