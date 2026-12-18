"""bxf-esmf: throughput of the compute-engine re-tile ops (untilize, tilize, transpose) at T1's output size
([262144 pairs, 512 channels] = a|b at 512 tokens, c_z 256), to price moving T1's face-row gather onto the
unpacker/packer. Median of 10 warm synced calls each."""
import json, statistics, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tt_bio.main import ensure_p300_mesh_descriptor
ensure_p300_mesh_descriptor()
import torch, ttnn
from tt_bio import tenstorrent as T
dev = T.get_device()
x = torch.randn(1, 1, 262144, 512)
t = ttnn.from_torch(x.bfloat16(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
t8 = ttnn.from_torch(x.bfloat16(), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
rm = ttnn.to_layout(t, ttnn.ROW_MAJOR_LAYOUT)
def bench(name, f):
    for _ in range(2):
        o = f(); ttnn.synchronize_device(dev); ttnn.deallocate(o)
    ts = []
    for _ in range(10):
        a = time.perf_counter(); o = f(); ttnn.synchronize_device(dev); ts.append((time.perf_counter() - a) * 1e3); ttnn.deallocate(o)
    print(json.dumps({"op": name, "ms": round(statistics.median(ts), 4)}), flush=True)
bench("copy_tile_bf16", lambda: ttnn.clone(t, memory_config=ttnn.DRAM_MEMORY_CONFIG))
bench("untilize_bf16", lambda: ttnn.untilize(t, use_multicore=True))
bench("tilize_bf16", lambda: ttnn.tilize(rm, use_multicore=True))
bench("tilize_to_bfp8", lambda: ttnn.tilize(rm, dtype=ttnn.bfloat8_b, use_multicore=True))
bench("transpose_hw_bf16", lambda: ttnn.transpose(t, -2, -1))
bench("untilize_bfp8", lambda: ttnn.untilize(t8, use_multicore=True))
