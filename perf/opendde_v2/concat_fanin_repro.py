"""Which ttnn.concat hangs Wormhole: N row-major [r, 512] bf16 pieces on dim 0, r cycling through the row counts the
structural-token expander's pair_block_proj groups produce (perf/opendde_v2, card-bound).
usage: TT_METAL_OPERATION_TIMEOUT_SECONDS=60 python perf/opendde_v2/concat_fanin_repro.py N {rm|tile} [rows,...]
One N per process: a hung concat leaves the device unrecoverable. Prints the result's rel error vs torch.cat."""
import sys
import time

import torch

ROWS = (20, 25, 30, 96, 120, 140, 530, 672)


def main():
    n, layout = int(sys.argv[1]), sys.argv[2]
    rows = tuple(int(r) for r in sys.argv[3].split(",")) if len(sys.argv) > 3 else ROWS
    from tt_bio.main import ensure_p300_mesh_descriptor
    ensure_p300_mesh_descriptor()
    import ttnn
    from tt_bio.tenstorrent import get_device
    dev = get_device()
    lay = ttnn.ROW_MAJOR_LAYOUT if layout == "rm" else ttnn.TILE_LAYOUT
    torch.manual_seed(0)
    host = [torch.randn(rows[i % len(rows)], 512).bfloat16() for i in range(n)]
    pieces = [ttnn.from_torch(h, layout=lay, device=dev, dtype=ttnn.bfloat16) for h in host]
    t0 = time.time()
    out = ttnn.concat(pieces, dim=0)
    got = ttnn.to_torch(out).float()
    ref = torch.cat(host).float()
    err = float((got - ref).norm() / ref.norm()) if got.shape == ref.shape else float("nan")
    print(f"arch {dev.arch()} n {n} layout {layout} rows_total {ref.shape[0]} ok {time.time() - t0:.2f} s rel_err {err:.3g}",
          flush=True)


if __name__ == "__main__":
    main()
