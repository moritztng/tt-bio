import time, subprocess, json
import torch, ttnn
from tt_bio import tenstorrent as T
from tt_bio import pair_trans_pb as PTPB

def read_aiclk():
    out = subprocess.check_output(["/home/ttuser/.local/bin/tt-smi", "-s"], text=True)
    return int(json.loads(out)["device_info"][0]["telemetry"]["aiclk"])

def trace_us(dev, fn, n_loop=6, reps=3):
    o = fn()
    assert o is not None, "declined"
    ttnn.synchronize_device(dev)
    if isinstance(o, tuple) and len(o) > 1 and o[1] is not None:
        ttnn.deallocate(o[1])
    tid = ttnn.begin_trace_capture(dev, cq_id=0)
    try:
        for _ in range(n_loop):
            r = fn()
            if isinstance(r, tuple) and len(r) > 1 and r[1] is not None:
                ttnn.deallocate(r[1])
    finally:
        ttnn.end_trace_capture(dev, tid, cq_id=0)
    ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
    clk = read_aiclk()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
        ts.append((time.perf_counter() - t0) * 1e6 / n_loop)
    ttnn.release_trace(dev, tid)
    ts.sort()
    return ts[len(ts)//2], ts[-1]-ts[0], clk

def main():
    dev = T.get_device()
    up = lambda x, dt=ttnn.bfloat16: ttnn.from_torch(x, dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    z = up(torch.randn(1, 512, 512, 128) * 0.1)
    w12 = up(torch.randn(128, 1024) * 0.05, ttnn.bfloat8_b)
    w3 = up(torch.randn(512, 128) * 0.05, ttnn.bfloat8_b)
    gz = up(torch.ones(1, 128))
    bz = up(torch.zeros(1, 128))
    pb_g = up(torch.ones(1, 128))
    pb_b = up(torch.zeros(1, 128))
    pb_w = up(torch.randn(128, 8) * 0.05, ttnn.bfloat16)

    print("=== L6b: pair_trans_pb S=512, C=128, H=512 (STAGE_MASK ablation) ===")
    for label, mask, with_pb in [
        ("full (w/ pb, mask=0)", 0, True),
        ("no-silu (mask=1)", 1, True),
        ("no-fc3 (mask=2)", 2, True),
        ("no-fc12 (mask=4)", 4, True),
        ("no-ln (mask=8)", 8, True),
        ("no-pb (mask=0, pb=None)", 0, False),
    ]:
        PTPB.STAGE_MASK = mask
        pb_arg = (pb_w, pb_g, pb_b) if with_pb else None
        us, sp, clk = trace_us(dev, lambda pb_arg=pb_arg: PTPB.pair_trans_pb(
            z, w12, w3, gz, bz, (11, 10), fidelity=ttnn.MathFidelity.HiFi2, pb=pb_arg, resid=True))
        print(f"  {label:24s}: {us/1e3:6.3f} ms/call (sp {sp/1e3:.3f}, clk {clk}) -> x64={us*64/1e6:.4f} s")
    PTPB.STAGE_MASK = 0

if __name__ == "__main__":
    main()
