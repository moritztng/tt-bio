"""Pair-tensor DRAM passes in one trunk pairformer block, from a device-profiler census (opendde-v2-wc-zpass).

usage: model.py ROWS_JSON TOKENS CYCLES_PROFILED

ROWS_JSON is analyze.py's <prefix>_rows.json. One pass = one read or one write of the whole pair tensor z
([N, N, 512] bf16). The per-call pass counts below are read off the kernels' readers and writers at the c_z 512
Blackhole plan (T1 in three launches with xn stored once, einsum channel-major, head-major q/k/v/g/o):
a count is what the call moves through DRAM, not what the profiler's signature declares.
"""
import collections
import json
import sys

# site -> (module, calls a block, passes read a call, passes written a call, note)
OPS = {
    "trimul_tail.py:_t1_launches": ("trimul", 6, 1.0, 4 / 3, "3 launches: z, then xn twice; writes xn, a, b, g_out"),
    "tenstorrent.py:_multiply": ("trimul", 2, 2, 1, "einsum (ttnn.matmul): a, b -> x channel-major"),
    "bmm_res.py:_matmul": ("trimul", 2, 2, 1, "einsum (bmm_res): a, b -> x channel-major"),
    "permute_back_pk.py:permute_back_pk": ("trimul", 2, 1, 1, "x channel-major -> [N, N, C]"),
    "trimul_tail.py:fused_tail_ln": ("trimul", 2, 3, 1, "x, g_out, z -> z"),
    "triatt_ln.py:_launch": ("triatt", 2, 1, 4.16, "z -> q, k, v, g (head pitch 33/32) + bias"),
    "sdpa_generic.py:sdpa": ("triatt", 2, 3, 1, "q, k, v -> o; k, v re-read per q chunk above 512"),
    "triatt_qkv.py:gated_out_proj": ("triatt", 2, 3, 1.5, "o, g, z -> z; the start tail also writes z^T at >= 512"),
    "pair_swiglu_ws.py:pair_swiglu_hsplit": ("transition", 1, 1, 1, "z -> z"),
}
# What the arithmetic needs if every hand-off that can stay in L1 does: a, b and q, k, v must reach DRAM (both
# contractions run over the whole pair), the einsum's tile is one channel's (i, j) so x crosses DRAM once.
MIN = {"trimul": 11, "triatt": 11, "transition": 2}

rows, n, cyc = json.load(open(sys.argv[1])), int(sys.argv[2]), int(sys.argv[3])
z_gb = n * n * 512 * 2 / 1e9
blocks = 48 * cyc
agg = collections.defaultdict(lambda: [0.0, 0.0])
for r in rows:
    if r["reg"].startswith("trunk/pairformer/pf_layer") and "apb" not in r["reg"]:
        k = r["site"].split(":")[0] + ":" + r["site"].split(":")[-1]
        agg[k][0] += r["s"]
        agg[k][1] += r["calls"]
kv = (n / 192 if n > 512 else 1)   # k and v reads per q chunk (served q192 at 1024)
tot = collections.Counter()
print(f"N {n}: z = {z_gb:.3f} GB a pass, {blocks} blocks profiled")
print(f"{'site':40s} {'calls/blk':>9s} {'ms/call':>8s} {'s/fold':>7s} {'R':>5s} {'W':>5s} {'GB/s':>6s}  note")
for site, (mod, cpb, rd, wr, note) in OPS.items():
    if site not in agg:
        continue
    s, calls = agg[site]
    if site.startswith("sdpa"):
        rd = 1 + 2 * kv
    if site.startswith("triatt_qkv") and n < 512:
        wr = 1
    ms = s / calls * 1e3
    tot[mod] += (rd + wr) * calls / blocks
    print(f"{site:40s} {calls / blocks:9.2f} {ms:8.2f} {s * 10 / cyc:7.2f} {rd:5.2f} {wr:5.2f} "
          f"{(rd + wr) * z_gb / ms * 1e3:6.0f}  {note}")
print("passes a block:", {m: round(v, 1) for m, v in tot.items()}, "total", round(sum(tot.values()), 1),
      "| minimum", {"trimul": 2 * MIN["trimul"], "triatt": 2 * MIN["triatt"], "transition": MIN["transition"]},
      "total", 2 * MIN["trimul"] + 2 * MIN["triatt"] + MIN["transition"])
