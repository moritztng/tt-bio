"""keep_mul vs `_unpack_keep_dev` + `ttnn.multiply_` on random pairs: bit-for-bit compare + warm timing.

Usage: keep_mul_check.py --n 512 --c 256 --seq 512 [--seq 448 ...]. Prints one JSON line per case."""
import argparse, json, time
import torch
import ttnn
from tt_bio import esmfold2_runtime as ER
from tt_bio.keep_mul import keep_mul, STATS
from tt_bio.tenstorrent import upload, get_device

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=512)
ap.add_argument("--c", type=int, default=256)
ap.add_argument("--seq", type=int, nargs="+", default=[512])
ap.add_argument("--reps", type=int, default=10)
a = ap.parse_args()
dev = get_device()
torch.manual_seed(0)
for seq in a.seq:
    n, c = a.n, a.c
    keep = torch.rand(1, seq, seq, c) >= 0.25
    w = ER._pad_tokens(ER._packed_keep(keep), (2,), n)
    tt = upload(torch.randn(1, n, n, c).to(torch.bfloat16), device=dev)
    rows = n
    W = int(w.shape[1])
    halves = ER._keep_rows(seq) // (ER._KEEP_BITS * W)

    def ref():
        m = ER._unpack_keep_dev(w, dev, rows, seq)
        return ttnn.multiply_(m, tt)

    def new():
        wt = upload(w, dtype=ttnn.int32, device=dev)
        o = keep_mul(tt, wt, halves)
        ttnn.deallocate(wt)
        return o

    r = ttnn.to_torch(ref()).float()
    o = new()
    assert o is not None
    o = ttnn.to_torch(o).float()
    diff = int((r != o).sum())
    real = int((r[:, :seq, :seq] != o[:, :seq, :seq]).sum())
    ts = {}
    for name, fn in (("ref", ref), ("new", new), ("ref2", ref), ("new2", new)):
        x = fn(); ttnn.synchronize_device(dev); ttnn.deallocate(x)
        t0 = time.perf_counter()
        for _ in range(a.reps):
            x = fn(); ttnn.deallocate(x)
        ttnn.synchronize_device(dev)
        ts[name] = (time.perf_counter() - t0) / a.reps * 1e3
    print(json.dumps({"n": n, "c": c, "seq": seq, "W": W, "halves": halves, "diff_all": diff, "diff_real": real,
                      "numel": r.numel(), "ms": ts, "stats": STATS}), flush=True)
