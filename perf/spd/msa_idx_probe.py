"""Probe: embed a cycle's MSA rows by residue index instead of projecting the 34-wide one-hot feature.

Today (msa_rows_table / msa_rows_device / msa_embed): a [D + 1, N * 34] bf16 table on the chip, a row gather, a
tilize of [bucket, N, 34] and a 34 -> c_m linear. By index: a [D + 1, N] table of residue classes and a
[D + 1, N * 2] table of the two deletion channels; per cycle one row gather of each, the class rows index the
projection's first 32 weight rows directly, and the deletion channels take a 2 -> c_m linear.
Times both to the projected m at c730 depth buckets and reports the difference against the float64 projection.
    TT_VISIBLE_DEVICES=<chip> python perf/spd/msa_idx_probe.py [c_m]
"""
import json, sys, time
import torch, ttnn
from tt_bio.tenstorrent import get_device, msa_rows_table, msa_rows_device
dev = get_device()
g = torch.Generator().manual_seed(0)
D, N, c = 9947, 736, 34
CM = int(sys.argv[1]) if len(sys.argv) > 1 else 64
tok = torch.randint(0, 32, (D, N), generator=g)
dele = torch.cat([(torch.rand(D, N, 1, generator=g) > 0.8).float(), torch.rand(D, N, 1, generator=g)], -1).to(torch.bfloat16)
ms = torch.cat([torch.nn.functional.one_hot(tok, 32).to(torch.bfloat16), dele], -1).unsqueeze(0).contiguous()
Wh = (torch.randn(34, CM, generator=g) * 0.2).to(torch.bfloat16)
up = lambda t, layout=ttnn.TILE_LAYOUT: ttnn.from_torch(t.contiguous(), layout=layout, device=dev, dtype=ttnn.bfloat16)
W = up(Wh)


def sync():
    ttnn.synchronize_device(dev)
    return time.perf_counter()


t0 = sync()
table = msa_rows_table(ms)
t_table = sync() - t0
t0 = sync()
cls_t = up(torch.cat([tok, torch.full((1, N), 32)]).to(torch.bfloat16), ttnn.ROW_MAJOR_LAYOUT)       # [D + 1, N]
del_t = up(torch.cat([dele.reshape(D, N * 2), dele.new_zeros(1, N * 2)]), ttnn.ROW_MAJOR_LAYOUT)     # [D + 1, 2 N]
W_cls = up(torch.cat([Wh[:32], Wh.new_zeros(1, CM)]), ttnn.ROW_MAJOR_LAYOUT)                         # class 32 = zero row
W_del = up(Wh[32:])
t_idx = sync() - t0
print(json.dumps(dict(table_upload_s=t_table, idx_upload_s=t_idx, c_m=CM)), flush=True)


def stock(rows, bucket):
    x = msa_rows_device(table, rows, bucket, N)
    m = ttnn.linear(x, W)
    ttnn.deallocate(x)
    return m


def by_index(rows, bucket):
    idx = torch.full((1, bucket), D, dtype=torch.int32)
    idx[0, :len(rows)] = rows
    i = ttnn.from_torch(idx, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, dtype=ttnn.uint32)
    gc = ttnn.embedding(i, cls_t, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)   # [1, bucket, N]
    gd = ttnn.embedding(i, del_t, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)   # [1, bucket, 2 N]
    ttnn.deallocate(i)
    gi = ttnn.typecast(ttnn.reshape(gc, (bucket, N)), ttnn.uint32)
    ttnn.deallocate(gc)
    e = ttnn.embedding(gi, W_cls, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)        # [bucket, N, CM]
    ttnn.deallocate(gi)
    d = ttnn.to_layout(ttnn.reshape(gd, (1, bucket, N, 2)), ttnn.TILE_LAYOUT)
    ttnn.deallocate(gd)
    md = ttnn.linear(d, W_del)
    ttnn.deallocate(d)
    m = ttnn.add(ttnn.reshape(e, (1, bucket, N, CM)), md)
    ttnn.deallocate(md)
    return m


for k, bucket in ((2000, 2048), (5000, 5120), (9000, 9216)):
    rows = torch.randperm(D, generator=g)[:k].to(torch.int32)
    out = dict(k=k, bucket=bucket)
    ref = None
    for name, fn in (("stock", stock), ("index", by_index)):
        ts = []
        for r in range(4):
            t0 = sync()
            m = fn(rows, bucket)
            ts.append(sync() - t0)
            if r < 3:
                ttnn.deallocate(m)
        out[f"{name}_s"] = round(sorted(ts[1:])[1], 4)
        got = ttnn.to_torch(m)[0, :k].double()
        ttnn.deallocate(m)
        if ref is None:
            ref = ms[0, rows.long()].double() @ Wh.double()
        err = got - ref
        out[f"{name}_rel_rms"] = float(err.pow(2).mean().sqrt() / ref.pow(2).mean().sqrt())
        out[f"{name}_max_abs"] = float(err.abs().max())
    print(json.dumps(out), flush=True)
