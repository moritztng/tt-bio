"""Capture goldens for one OpenDDE v2 feature at one seed (row opendde-v2-ref). CONFIDENTIAL.

    cd ~/conf/opendde-v2/ref && venv/bin/python -I harness/capture.py --feature msa --seed 0 [--f64] [--no-modules]
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402

import goldcap  # noqa: E402
import kref  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--feature", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ckpt", default="rc", choices=sorted(kref.CKPT))
    ap.add_argument("--out", default=str(kref.HOME / "ref/goldens"))
    ap.add_argument("--per-module", type=int, default=1)
    ap.add_argument("--per-class", type=int, default=3)
    ap.add_argument("--f64", action="store_true")
    ap.add_argument("--no-modules", action="store_true", help="end-to-end output only")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--dtype", default="fp32", choices=["fp32", "bf16"],
                    help="bf16 = upstream's opt-in CUDA autocast; the golden is named e2e_seed<S>_bf16")
    ap.add_argument("--cycle", type=int, default=10)
    ap.add_argument("--step", type=int, default=200)
    ap.add_argument("--sample", type=int, default=5)
    a = ap.parse_args()

    torch.set_num_threads(a.threads)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    tag = a.feature if a.ckpt == "rc" else f"{a.feature}@{a.ckpt}"
    out = Path(a.out)
    assert a.dtype == "fp32" or (a.device == "cuda" and a.no_modules), "bf16 is a CUDA end-to-end golden only"
    slug = f"e2e_seed{a.seed}" + ("" if a.dtype == "fp32" else f"_{a.dtype}")
    e2e_dir = out / tag / slug
    e2e_dir.mkdir(parents=True, exist_ok=True)
    rnr, job = kref.build(a.feature, a.ckpt, e2e_dir, device=a.device, dtype=a.dtype, cycle=a.cycle, step=a.step, sample=a.sample)
    cap = goldcap.Capturer(out, tag, a.seed, kref.UPSTREAM_SHA, kref.DEFAULT_CLASSES, a.per_module,
                           out / "records.jsonl", f64=a.f64, device=a.device)
    n = 0 if a.no_modules else cap.attach(rnr.model, per_class=a.per_class)
    print(f"[capture] {tag} seed {a.seed}: hooked {n} modules, threads {a.threads}", flush=True)
    t0 = time.time()
    held = kref.run(rnr, job, a.seed)
    wall = time.time() - t0
    cap.detach_all()
    cap.save_blob(slug, {"output": held["pred"], "batch": held["features"]}, "EndToEnd",
                  "e2e", 0, extra={"e2e_dir": str(e2e_dir), "wall_s": round(wall, 1), "ckpt": a.ckpt,
                                   "sampler": {"N_cycle": a.cycle, "N_step": a.step, "N_sample": a.sample},
                                   "threads": a.threads, "modules_hooked": n, "dtype": {"fp32": "float32", "bf16": "bfloat16"}[a.dtype],
                                   "gpu": torch.cuda.get_device_name() if a.device == "cuda" else None})
    print(f"[capture] {tag} seed {a.seed}: {len(cap.counts)} modules fired, {wall:.0f} s, e2e -> {e2e_dir}",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
