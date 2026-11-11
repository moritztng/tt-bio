"""Per-core L1 a pair layer_norm's static CBs need on this part, by channel width (card-bound).

Fills each L1 bank with a known interleaved filler, runs ttnn.layer_norm(DRAM in, DRAM out) and finds the
largest filler that still lets the program be created. need = bank bytes - that filler share.
"""
import json, sys
import torch, ttnn
from tt_bio import tenstorrent as tt

dev = tt.get_device()
mv = ttnn.get_memory_view(dev, ttnn.BufferType.L1)
banks, bank = int(mv.num_banks), int(mv.total_bytes_per_bank)
base = tt.ln_compute_kernel_config(ttnn.init_device_compute_kernel_config(
    dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi3, fp32_dest_acc_en=False, packer_l1_acc=True))
out = {"arch": str(dev.arch()), "banks": banks, "bank": bank, "need": {}}


def runs(k, x, w, b, ckc):
    filler = ttnn.from_torch(torch.zeros(banks * k * 32, 32), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                             device=dev, memory_config=ttnn.L1_MEMORY_CONFIG) if k else None
    try:
        y = ttnn.layer_norm(x, weight=w, bias=b, epsilon=1e-5, compute_kernel_config=ckc,
                            memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.synchronize_device(dev)
        ttnn.deallocate(y)
        return True
    except Exception:  # noqa: BLE001
        return False
    finally:
        if filler is not None:
            ttnn.deallocate(filler)


for c in [int(a) for a in sys.argv[1:]] or [128, 256, 384, 512]:
    x = ttnn.from_torch(torch.randn(64, 256, c), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    w = ttnn.from_torch(torch.ones(c), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    b = ttnn.from_torch(torch.zeros(c), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    wf = ttnn.from_torch(torch.ones(c), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)
    bf = ttnn.from_torch(torch.zeros(c), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)
    for name, ckc, w, b in (("bf16w", base, w, b), ("fp32w", base, wf, bf),
                            ("fp32acc_hifi4", ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, packer_l1_acc=True), w, b)):
        # Program cache: a success caches the program and skips CB validation, so search from the top
        # down and clear the cache before every probe.
        lo, hi = 0, bank // 2048          # k pages of 2 KiB per bank
        while hi - lo > 1:
            mid = (lo + hi) // 2
            dev.clear_program_cache() if hasattr(dev, "clear_program_cache") else ttnn.ClearProgramCache(dev) if hasattr(ttnn, "ClearProgramCache") else None
            if runs(mid, x, w, b, ckc):
                lo = mid
            else:
                hi = mid
        need = bank - lo * 2048
        out["need"][f"{c}/{name}"] = need
        print(f"c={c} {name}: max filler {lo} pages/bank, layer_norm needs {need} B/core", flush=True)
print(json.dumps(out))
