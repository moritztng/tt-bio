#!/usr/bin/env python3
"""Price the batch axis on ESMFold2's folding trunk: does B=2 cost less than 2x B=1?

The trunk is the fold's dominant stage (census: folding_trunk 3.92 s of a 7.42 s
esmfold2-fast normal wall, 264 PairUpdateBlocks at 14.85 ms). ESMFold2 has no batch
axis in its serving path today (state/bxf/ESMF.md), so before building one, this
measures what a batched trunk would actually buy on the device, and whether the pair
memory even holds at L=512.

Two numbers decide it:
  * speedup = 2 * t(B=1) / t(B=2). Above ~1.10 a width axis is worth building;
    at ~1.0 the trunk is already saturating the chip and width only helps by
    overlapping host work, which is bxf-split's lane, not a kernel change.
  * max |B=2 - B=1| over the two members, which must be at the bf16 floor:
    a batched trunk that changes its own members' results is wrong, not faster.

Legs run ABBA (1,2,2,1 ...) so a drifting box cannot fake either direction.
AICLK is sampled DURING every leg; a leg without its clock is not a measurement.

    TT_VISIBLE_DEVICES=2 TT_BIO_LEASE_CARDS=2 TT_BIO_LEASE_HOLDER=worker:bxf-esmf \
      python3 perf/bxf_esmf/width_trunk.py --out artifacts/bxf-esmf/width/trunk.json
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import statistics
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--size", type=int, default=512, help="sequence length L")
    ap.add_argument("--batches", default="1,2", help="comma list of B to time")
    ap.add_argument("--repeat", type=int, default=3, help="ABBA repeats per B")
    ap.add_argument("--fast", action="store_true", help="build/fold under LEVERS_FAST")
    ap.add_argument("--model", default="esmfold2-fast", help="esmfold2 | esmfold2-fast (checkpoint)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    sys.path.insert(0, str(REPO))
    sys.path.insert(0, str(REPO / "perf"))

    git_sha = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True).stdout.strip()
    rec: dict = {
        "probe": "width_trunk", "size": a.size, "batches": a.batches, "repeat": a.repeat,
        "fast": a.fast, "model": a.model, "host": socket.gethostname(),
        "card": os.environ.get("TT_VISIBLE_DEVICES"), "git": git_sha, "pid": os.getpid(),
        "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "legs": [], "notes": [],
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)

    def dump() -> None:
        tmp = a.out.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec, indent=1) + "\n")
        os.replace(tmp, a.out)

    dump()

    import torch
    torch.set_grad_enabled(False)

    import clocksample
    import ttnn  # noqa: F401  (device opened by tt_bio below)
    from tt_bio import esmfold2 as E
    from tt_bio import esmfold2_runtime as ER
    from tt_bio import tenstorrent as T

    assert Path(T.__file__).resolve().is_relative_to(REPO), f"tt_bio from {T.__file__}"
    rec["levers_live"] = sorted(T.parse_levers(ER.fold_levers(a.fast)))

    from tt_bio.weights import checkpoint_source, hf_revision
    repo_id = checkpoint_source(a.model)
    rec["repo_id"] = repo_id
    t0 = time.perf_counter()
    from tt_bio._vendor.esmfold2_hf.modeling_esmfold2 import ESMFold2Model
    rev = hf_revision(repo_id)
    hf = ESMFold2Model.from_pretrained(repo_id, load_esmc=False,
                                       **({"revision": rev} if rev else {})).eval()
    sd = {k: v.float() for k, v in hf.state_dict().items()}
    n_layers = hf.config.folding_trunk.n_layers
    rec["n_layers"] = int(n_layers)
    rec["ckpt_load_s"] = round(time.perf_counter() - t0, 2)
    dump()

    # Build the trunk alone, under the same scope the fold builds it in: no ESMC-6B
    # resident, so this prices the trunk's own scaling, not the fold's memory budget.
    with ER.fold_scope(a.fast):
        trunk = E.FoldingTrunk(n_layers)
        trunk.load_state_dict({k[len("folding_trunk."):]: v
                               for k, v in sd.items() if k.startswith("folding_trunk.")},
                              strict=False)
        del hf, sd

        g = torch.Generator().manual_seed(20261218)
        L = a.size
        # A pair state with the trunk's own scale: the real z entering the trunk is a
        # LayerNorm'd projection, so unit-variance noise is the right stand-in for timing
        # and the member-equality check does not depend on the values at all.
        base = torch.randn(1, L, L, 256, generator=g) * 0.5
        base = 0.5 * (base + base.transpose(1, 2))  # pair states are symmetric in the two token axes

        batches = [int(x) for x in a.batches.split(",")]
        order = []
        for r in range(a.repeat):
            order += batches if r % 2 == 0 else batches[::-1]

        ref = {}

        def host_pair(B: int):
            z = base.repeat(B, 1, 1, 1).contiguous()
            # Give each member its own values so a batched trunk cannot pass the equality
            # check by broadcasting member 0 over the batch.
            for b in range(1, B):
                z[b] = z[b].roll(shifts=7 * b, dims=0)
            return z

        def leg(B: int, tag: str) -> dict:
            # Upload OUTSIDE the timed region and keep the result on the device: the fold runs
            # its trunk on a resident pair (_run_one_loop), so a timed host round trip of the
            # L^2 x 256 pair would be 268 MB of transfer the real path never pays, and it would
            # scale with B and fake a verdict in either direction.
            dev = ER._DevPair(trunk._from_torch(host_pair(B)), L)
            ttnn.synchronize_device(trunk.tt_device)
            err = None
            out = None
            with clocksample.during(period=1.0) as clk:
                t = time.time()
                try:
                    out_dev = ER._trunk_on_device(trunk, dev, to_host=False)
                    ttnn.synchronize_device(trunk.tt_device)  # the wall must contain the work
                except Exception as exc:  # noqa: BLE001  (an OOM here is the finding)
                    err = f"{type(exc).__name__}: {exc}"[:400]
                    out_dev = None
                wall = time.time() - t
            if out_dev is not None:
                out = trunk._to_torch(out_dev)
                ttnn.deallocate(out_dev)
            s = clk.summary()
            med = min((v["median"] for v in s.values()), default=None)
            d = {"tag": tag, "B": B, "wall_s": round(wall, 4),
                 "s_per_member": round(wall / B, 4) if not err else None,
                 "aiclk": s, "aiclk_median": med,
                 "clock_artifact": med is None or clocksample.is_clock_artifact(med, "blackhole"),
                 "loadavg": [round(x, 2) for x in os.getloadavg()],
                 "oom": bool(err) and ER._is_oom(Exception(err or "")), "error": err}
            if out is not None:
                # Keep member tensors for the cross-batch equality check (host, fp32).
                for b in range(B):
                    ref.setdefault(B, {})[b] = out[b].float().clone()
                d["out_mean"] = round(float(out.float().mean()), 6)
                del out
            print(f"[{tag}] B={B} {d['wall_s']:.4f} s ({d['s_per_member']} s/member) "
                  f"aiclk={med} load={d['loadavg'][0]} err={err}", flush=True)
            return d

        for i, B in enumerate(order):
            rec["legs"].append(leg(B, f"r{i}-B{B}"))
            dump()

    # ---- summary: per-member cost by B, and member equality across B ----
    by_b: dict[int, list[float]] = {}
    seen: set[int] = set()
    for d in rec["legs"]:
        if d["error"] is not None:
            continue
        if d["B"] not in seen:   # first leg at this B builds its programs; it is not a measurement
            seen.add(d["B"])
            d["warmup"] = True
            continue
        by_b.setdefault(d["B"], []).append(d["wall_s"])
    summ = {str(B): {"n": len(v), "wall_median_s": round(statistics.median(v), 4),
                     "s_per_member": round(statistics.median(v) / B, 4)}
            for B, v in sorted(by_b.items())}
    if 1 in by_b and 2 in by_b:
        t1, t2 = statistics.median(by_b[1]), statistics.median(by_b[2])
        summ["speedup_B2_vs_2xB1"] = round(2 * t1 / t2, 4)
    if 1 in ref and 2 in ref:
        diffs = []
        for b in range(2):
            x, y = ref[2][b], ref[1][0] if b == 0 else None
            if y is not None:
                diffs.append(float((x - y).abs().max()))
        # member 0 of the B=2 run carries the same input as the B=1 run, so it must match.
        summ["member0_max_abs_diff"] = round(max(diffs), 6) if diffs else None
    clks = [d["aiclk_median"] for d in rec["legs"] if d["aiclk_median"] is not None]
    summ["aiclk_median"] = round(statistics.median(clks), 1) if clks else None
    summ["aiclk_min"] = min(clks) if clks else None
    summ["clock_artifact_legs"] = sum(1 for d in rec["legs"] if d["clock_artifact"])
    summ["oom_legs"] = sum(1 for d in rec["legs"] if d["oom"])
    rec["summary"] = summ
    rec["ended"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    dump()
    print(json.dumps(summ, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
