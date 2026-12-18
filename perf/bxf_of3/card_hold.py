#!/usr/bin/env python3
"""bxf-of3: hold one card open with a tiny op every few seconds and log how long it lives.

qb2 card 2 SIGBUSed four grade arms at 15-16.5 min of process life ("Non-existent physical address" in
write_program_cmds_to_subgrid), whatever the work. This tells a card/IOMMU timer apart from something
the fold does: if an idle hold also dies near 15 min, it is the card, not the model.
Usage: TT_VISIBLE_DEVICES=<c> ... card_hold.py --minutes 22 --out hold.jsonl
"""
import argparse, json, sys, time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--minutes", type=float, default=22.0)
ap.add_argument("--every", type=float, default=5.0)
ap.add_argument("--out", type=Path, required=True)
a = ap.parse_args()
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tt_bio.main import ensure_p300_mesh_descriptor
ensure_p300_mesh_descriptor()
import torch, ttnn
from tt_bio.tenstorrent import get_device

dev = get_device()
t0 = time.time()
x = ttnn.from_torch(torch.ones(1, 32, 32), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
with a.out.open("a") as f:
    f.write(json.dumps({"ev": "open", "t": t0}) + "\n"); f.flush()
    n = 0
    while time.time() - t0 < a.minutes * 60:
        y = ttnn.add(x, x)                                  # one program dispatch per tick
        v = float(ttnn.to_torch(y).float().sum())
        ttnn.deallocate(y); n += 1
        if n % 12 == 0:
            f.write(json.dumps({"ev": "tick", "n": n, "alive_s": round(time.time() - t0, 1), "sum": v}) + "\n"); f.flush()
        time.sleep(a.every)
    f.write(json.dumps({"ev": "done", "n": n, "alive_s": round(time.time() - t0, 1)}) + "\n")
