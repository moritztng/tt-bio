"""One triangle-attention SDPA call per token bucket: the pair the fold serves against the fused kernel's other pairs.

    python perf/spd/triatt_call_sweep.py --sizes 1024,1280,1408,1536 --out sweep.json

Per bucket S the operands are the fold's own shapes (q, k, v [S, H, S, 32] bf16, bias [1, H, S, S]). Arms:
`served` is `_tri_att_sdpa_at`, so the pair it reports is the pair a fold runs; `div:qAkB` and `pad:qAkB` are the
first --top entries of `triatt_sdpa.fused_pairs` without and with a padded tail, plus any pair named in --extra.
`stk:qAkB` is the stock ttnn SDPA (the route a fold serves above 1088 tokens) at every dividing q in the served
ladder against every dividing k of at most --max-kchunks chunks, plus --extra.
Arms run round-robin, the first pass is discarded, every timed region ends on a device sync, and the AICLK is sampled
during each bucket. `err` is the output against an fp32 softmax of the same bf16 operands on the first rows.
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ttnn                                   # noqa: E402
import clocksample                            # noqa: E402
from tt_bio import tenstorrent as T           # noqa: E402
from tt_bio import triatt_sdpa as TS          # noqa: E402
from tt_bio.main import ensure_p300_mesh_descriptor   # noqa: E402


def bucket(dev, S, H, D, top, extra, iters, acc_rows, bias_dtype=None, max_kchunks=6):
    torch.manual_seed(S)
    scale = D ** -0.5

    def mk(shape):
        h = (torch.randn(shape) * 0.5).to(torch.bfloat16)
        # Row-major upload and an on-device tilize: host tilize of a [S, H, S, 32] tensor spun for 50 min.
        t = ttnn.from_torch(h, device=dev, layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.bfloat16)
        return h[:acc_rows].float(), ttnn.to_layout(t, ttnn.TILE_LAYOUT)

    (qh, q), (kh, k), (vh, v) = mk([S, H, S, D]), mk([S, H, S, D]), mk([S, H, S, D])
    bh, bias = mk([1, H, S, S])
    if bias_dtype is not None:                   # Boltz-2 serves a bfp8 bias, which moves the pair order
        b8 = ttnn.typecast(bias, bias_dtype)
        ttnn.deallocate(bias)
        bias = b8
    ref = torch.softmax(qh @ kh.transpose(-1, -2) * scale + bh, dim=-1) @ vh
    cores = T.COMPUTE_GRID_MAIN[0] * T.COMPUTE_GRID_MAIN[1]

    def fused(qc, kc, padded):
        return lambda: TS.sdpa(q, k, v, bias, scale, qc, kc, q_split_cap=0, padded_mask=padded)

    arms = {"served": lambda: T._tri_att_sdpa_at(q, k, v, bias, scale)}
    for tag, padded in (("div", False), ("pad", True)):
        pairs = list(TS.fused_pairs(S, H, D, cores, bias.dtype, padded=padded)[:top])
        pairs += [(a, b) for a, b in extra if a <= S and b <= S and bool(S % a or S % b) == padded and (a, b) not in pairs]
        for qc, kc in pairs:
            arms[f"{tag}:q{qc}k{kc}"] = fused(qc, kc, padded)
    P = T._padded_sdpa_len(S)
    qs = [qc for qc in T._tri_att_q_chunks(S, S) if P % qc == 0]
    ks = [kc for kc in range(P, 31, -32) if P % kc == 0 and P // kc <= max_kchunks]
    stock = {(qc, kc) for qc in qs for kc in ks} | {(a, b) for a, b in extra if a <= P and b <= P}
    for qc, kc in sorted(stock, reverse=True):
        arms[f"stk:q{qc}k{kc}"] = (lambda qc=qc, kc=kc: T.fused_sdpa(
            q, k, v, attn_mask=bias, scale=scale, program_config=T._sdpa_program_config(qc, kc)))
    res = {n: {"ms": []} for n in arms}
    with clocksample.during(period=1.0) as clk:
        for it in range(iters + 1):
            for name, fn in list(arms.items()):
                if not it:
                    print(f"  arm {name}", flush=True)                      # a hang names its pair
                T.SDPA_CHUNK_PICKS.clear()
                TS.REJECTS.clear()
                ttnn.synchronize_device(dev)
                t0 = time.perf_counter()
                try:
                    o = fn()
                except Exception as exc:                                    # noqa: BLE001  a refusal is a result
                    res[name]["note"] = str(exc).splitlines()[0][:160]
                    del arms[name]
                    continue
                if o is None:                                               # name the gate that said no
                    res[name]["note"] = "declined " + ",".join(sorted({r for r, _s in TS.REJECTS})) if TS.REJECTS else "declined"
                    del arms[name]
                    continue
                ttnn.synchronize_device(dev)
                dt = (time.perf_counter() - t0) * 1e3
                if it:
                    res[name]["ms"].append(round(dt, 3))
                elif name == "served":
                    res[name]["pick"] = next(iter(T.SDPA_CHUNK_PICKS.values()), None)
                if "err" not in res[name]:
                    head = ttnn.slice(o, [0, 0, 0, 0], [acc_rows] + [o.shape[i] for i in range(1, 4)])
                    got = ttnn.to_torch(head).float()
                    ttnn.deallocate(head)
                    res[name]["err"] = round(float(((got - ref) ** 2).mean().sqrt() / ref.std()), 6)
                ttnn.deallocate(o)
    for t in (q, k, v, bias):
        ttnn.deallocate(t)
    cs = clk.summary().get(0) or {}
    for r in res.values():
        if r["ms"]:
            r["med_ms"] = round(statistics.median(r["ms"]), 3)
    base = res["served"].get("med_ms")
    for r in res.values():
        if base and r.get("med_ms"):
            r["x"] = round(base / r["med_ms"], 3)
    return {"tokens": S, "heads": H, "arms": res, "aiclk": {x: cs.get(x) for x in ("median", "min", "max", "n")}}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--sizes", required=True, help="comma-separated token buckets")
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--head-dim", type=int, default=32)
    ap.add_argument("--top", type=int, default=3, help="pairs taken from each of the dividing and padded orders")
    ap.add_argument("--extra", default="", help="more pairs, QxK comma-separated, tried at every bucket")
    ap.add_argument("--max-kchunks", type=int, default=6, help="widest k-chunk count the stock arms try")
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--bias-dtype", choices=("bf16", "bfp8"), default="bf16")
    ap.add_argument("--acc-rows", type=int, default=2)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    extra = [tuple(int(x) for x in p.split("x")) for p in a.extra.split(",") if p]
    ensure_p300_mesh_descriptor()
    print("device open", flush=True)
    dev = T.get_device()
    out = {"grid": list(T.COMPUTE_GRID_MAIN), "ttnn": ttnn.__version__ if hasattr(ttnn, "__version__") else None,
           "buckets": []}
    for S in (int(x) for x in a.sizes.split(",")):
        print(f"bucket {S} start {time.strftime('%H:%M:%S')}", flush=True)
        b = bucket(dev, S, a.heads, a.head_dim, a.top, extra, a.iters, a.acc_rows,
                   ttnn.bfloat8_b if a.bias_dtype == "bfp8" else None, a.max_kchunks)
        out["buckets"].append(b)
        a.out.write_text(json.dumps(out, indent=1))
        print(f"## {S} tokens, AICLK {b['aiclk']}", flush=True)
        for n, r in sorted(b["arms"].items(), key=lambda kv: kv[1].get("med_ms") or 1e9):
            print(f"  {n:18s} {str(r.get('med_ms')):>9} ms  x{str(r.get('x')):>6}  err {r.get('err')}  "
                  f"{r.get('pick') or ''} {r.get('note') or ''}", flush=True)
    T.cleanup()


if __name__ == "__main__":
    main()
