"""ef2_conf_rm: the narrow confidence-head reads, tile read vs device-untilize read, bit-for-bit and timed."""
import json, os, time
import torch, ttnn
from tt_bio.tenstorrent import get_device
from tt_bio import esmfold2_runtime as ER

dev = get_device()
torch.manual_seed(0)
res = []


def tile_read(t):  # the path ef2_conf_rm replaces
    return torch.Tensor(ttnn.to_torch(t))


def rm_read(t):  # ER._read_narrow's ef2_conf_rm branch, verbatim
    rm = ttnn.to_layout(t, ttnn.ROW_MAJOR_LAYOUT)
    out = torch.Tensor(ttnn.to_torch(rm))
    ttnn.deallocate(rm)
    return out


for shape, dt in (((1, 512, 512, 3), ttnn.float32), ((1, 512, 512, 1), ttnn.bfloat16), ((1, 512, 512, 3), ttnn.bfloat16)):
    x = ttnn.from_torch(torch.randn(shape), device=dev, layout=ttnn.TILE_LAYOUT, dtype=dt)
    rec = {"shape": shape, "dtype": str(dt)}
    outs = {}
    for arm in ("tile", "rm", "tile2", "rm2"):
        fn = rm_read if arm.startswith("rm") else tile_read
        fn(x)
        ttnn.synchronize_device(dev)
        t0 = time.perf_counter()
        for _ in range(5):
            o = fn(x)
        rec[arm + "_ms"] = (time.perf_counter() - t0) / 5 * 1e3
        outs[arm[:2]] = o
    a, b = outs["ti"].float(), outs["rm"].float()
    rec["same_shape"] = list(a.shape) == list(b.shape)
    rec["bit_equal"] = bool(rec["same_shape"] and torch.equal(a, b))
    res.append(rec)
    print(json.dumps(rec), flush=True)
