"""Verify bit-exact parity (max_abs == 0.0) of a best_cfg.json against default bmm_res on 512 b4."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from tt_bio.main import ensure_p300_mesh_descriptor
ensure_p300_mesh_descriptor()
import torch
import ttnn
from tt_bio import bmm_res as BR, tenstorrent as T
from tt_bio.rfd4.trunk import compute_kernel_config


def up(t, dev):
    return ttnn.from_torch(
        t.contiguous(), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT,
        device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg-json", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    data = json.loads(Path(args.cfg_json).read_text())
    dev = T.get_device()
    ckc_b = T.trunk_compute_kernel_config(compute_kernel_config())
    ckc = ttnn.init_device_compute_kernel_config(
        dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=True,
        math_approx_mode=ckc_b.math_approx_mode, packer_l1_acc=ckc_b.packer_l1_acc,
    )
    B, C, n = 4, 256, 512
    gen = torch.Generator().manual_seed(n * 31 + B)
    a = up(torch.randn(B, C, n, n, generator=gen) * 0.2, dev)
    b = up(torch.randn(B, C, n, n, generator=gen) * 0.2, dev)
    report = {}
    ok = True
    for label, ta, tb in (("tri_out", False, True), ("tri_in", True, False)):
        kw = dict(data[label]["cfg"])
        ref_t = BR.matmul(a, b, compute_kernel_config=ckc, transpose_a=ta, transpose_b=tb,
                          rot=True, out_dtype=ttnn.bfloat8_b, tail_split=1, a_depth=2, read_rot=True)
        cand_t = BR.matmul(a, b, compute_kernel_config=ckc, transpose_a=ta, transpose_b=tb,
                           rot=True, out_dtype=ttnn.bfloat8_b, **kw)
        ttnn.synchronize_device(dev)
        ref = ttnn.to_torch(ref_t).float()
        cand = ttnn.to_torch(cand_t).float()
        ttnn.deallocate(ref_t)
        ttnn.deallocate(cand_t)
        beq = bool(torch.equal(ref, cand))
        mabs = float((ref - cand).abs().max().item())
        report[label] = {"name": data[label]["name"], "kw": kw, "bit_equal": beq, "max_abs": mabs}
        ok = ok and beq
    ttnn.deallocate(a)
    ttnn.deallocate(b)
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)
    if not ok:
        sys.exit(2)


if __name__ == "__main__":
    main()
