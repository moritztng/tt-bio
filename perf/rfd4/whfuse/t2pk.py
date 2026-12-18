"""T2PK against the sequence it replaces (permute_back_pk + plain T2), standalone at RFD4's shapes: hidden 256 -> c_z
384, bf16 pair stream, g bfp8, x bf16 at batch 1 and bfp8 at a batch (pair_x8 / pair_x8t). Per batch: one call of each
from the same z, the output bits compared, then interleaved warm timing (rounds x reps, wall between two syncs,
median), AICLK sampled during the timing. `--stats` also writes the forwarded row statistics, as the trunk does.

usage: TT_VISIBLE_DEVICES=<chip> timeout 900 python perf/rfd4/whfuse/t2pk.py --n 352 --batches 4,1 --out f.jsonl
"""
import argparse, json, statistics, sys, time
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[3]))
sys.path.append(str(Path(__file__).resolve().parents[2]))  # perf/ for clocksample
ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=352)
ap.add_argument("--batches", default="4,1")
ap.add_argument("--reps", type=int, default=20)
ap.add_argument("--rounds", type=int, default=3)
ap.add_argument("--stats", action="store_true")
ap.add_argument("--pk-in", type=int, default=2)
ap.add_argument("--sbws", default="1,4")
ap.add_argument("--out")
A = ap.parse_args()

from tt_bio.main import ensure_p300_mesh_descriptor
ensure_p300_mesh_descriptor()
import torch, ttnn
from tt_bio import tenstorrent as T, trimul_tail as TT, permute_back_pk as PK, mm_generic as MG
from tt_bio.rfd4.trunk import compute_kernel_config
import clocksample

dev = T.get_device()
ckc = MG.ckc_args(T.trunk_compute_kernel_config(compute_kernel_config()))
grid = tuple(T.COMPUTE_GRID_MAIN)
K, N = 256, 384
TT.T2PK_IN = A.pk_in


def up(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT):
    return ttnn.from_torch(t.contiguous(), dtype=dtype, layout=layout, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)


def emit(rec):
    line = json.dumps(rec)
    print(line, flush=True)
    if A.out:
        with open(A.out, "a") as f:
            f.write(line + "\n")


def timed(f):
    f(); ttnn.synchronize_device(dev)
    ms = []
    for _ in range(A.reps):
        t0 = time.perf_counter()
        f(); ttnn.synchronize_device(dev)
        ms.append((time.perf_counter() - t0) * 1e3)
    return round(statistics.median(ms), 4)


l1_view = ttnn.get_memory_view(dev, ttnn.BufferType.L1)
emit({"start": True, "n": A.n, "grid": grid, "ckc": [str(c) for c in ckc], "arch": T.arch_name(), "pk_in": A.pk_in,
      "l1_total": int(l1_view.total_bytes_per_bank), "l1_free": int(l1_view.largest_contiguous_bytes_free_per_bank),
      "l1_bank": int(T._l1_bank_bytes())})
levers = frozenset({"pair_bf16z", "pair_tail", "pair_batch", "trimul_t2_psig", "trimul_tail_hifi2"})
sbws = [int(v) for v in A.sbws.split(",") if v]
for B in [int(v) for v in A.batches.split(",") if v]:
    n = A.n
    rec = {"n": n, "batch": B, "stats": A.stats}
    try:
        gen = torch.Generator().manual_seed(n * 7 + B)
        x = (torch.randn(B, n, n, K, generator=gen) * 2 + torch.randn(B, n, n, 1, generator=gen)).to(torch.bfloat16)
        zh = torch.randn(B, n, n, N, generator=gen).to(torch.bfloat16)
        xdt = ttnn.bfloat16 if B == 1 else ttnn.bfloat8_b
        d = {"xcm": up(x.permute(0, 3, 1, 2), xdt), "g": up(torch.randn(B, n, n, N, generator=gen), ttnn.bfloat8_b),
             "w": up(torch.randn(K, N, generator=gen) / K ** 0.5),
             "gamma": up(1 + 0.1 * torch.randn(1, K, generator=gen)), "beta": up(0.1 * torch.randn(1, K, generator=gen))}
        xo = ttnn.allocate_tensor_on_device(ttnn.Shape([B, n, n, K]), xdt, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
        st = lambda: (up(torch.zeros(B, n, n // 32, 64), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT) if A.stats else None)  # noqa: E731
        sts = {"seq": st(), "pk": st()}

        def t2(z, s, xcm=None, sbw=None):
            TT.T2_SBW = sbw
            try:
                return TT.fused_tail_ln(xo, d["gamma"], d["beta"], d["w"], d["g"], z, ckc, grid, stream16=True, stats=s,
                                        xcm=xcm)
            finally:
                TT.T2_SBW = None

        def seq(z, sbw=None):
            PK.permute_back_pk(d["xcm"], xo, grid)
            if t2(z, sts["seq"], sbw=sbw) is None:
                raise RuntimeError(f"T2 declined: {dict(TT.REJECTS)}")

        def pk(z, sbw=None):
            if t2(z, sts["pk"], d["xcm"], sbw=sbw) is None:
                raise RuntimeError(f"T2PK declined: {dict(TT.T2PK_WHY)} {dict(TT.REJECTS)}")

        with T.lever_scope(levers | {"trimul_t2pk"}):
            za = up(zh)
            seq(za, sbw=1); ttnn.synchronize_device(dev)
            a = ttnn.to_torch(za).float()
            sa = ttnn.to_torch(sts["seq"]) if A.stats else None
            ttnn.deallocate(xo)   # T2PK never writes the moved x: a fresh destination shows it is not read either
            xo = ttnn.allocate_tensor_on_device(ttnn.Shape([B, n, n, K]), xdt, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
            zb = up(zh)
            pk(zb, sbw=1); ttnn.synchronize_device(dev)
            b = ttnn.to_torch(zb).float()
            rec.update(bit_equal=bool(torch.equal(a, b)), n_diff=int((a != b).sum()), max_abs_diff=float((a - b).abs().max()),
                       finite=bool(torch.isfinite(b).all()), upd_rms=float((a - zh.float()).pow(2).mean().sqrt()))
            if A.stats:
                sb = ttnn.to_torch(sts["pk"])
                rec["stats_bit_equal"] = bool(torch.equal(sa, sb))
            # Also check bit-equality for extra sbws (e.g. sbw=4) on both plain T2 and T2PK
            extra_bits = {}
            for s in sbws:
                if s == 1:
                    continue
                zc = up(zh)
                seq(zc, sbw=s); ttnn.synchronize_device(dev)
                c = ttnn.to_torch(zc).float()
                extra_bits[f"seq_sbw{s}_bit_equal"] = bool(torch.equal(a, c))
                extra_bits[f"seq_sbw{s}_max_diff"] = float((a - c).abs().max())
                ttnn.deallocate(zc)
                zd = up(zh)
                pk(zd, sbw=s); ttnn.synchronize_device(dev)
                e = ttnn.to_torch(zd).float()
                extra_bits[f"pk_sbw{s}_bit_equal"] = bool(torch.equal(a, e))
                extra_bits[f"pk_sbw{s}_max_diff"] = float((a - e).abs().max())
                ttnn.deallocate(zd)
            if extra_bits:
                rec["extra_bits"] = extra_bits
            rec["T2PK_STATS"] = list(TT.T2PK_STATS)
            arms = [(f"seq_sbw{s}", lambda s=s: seq(za, sbw=s)) for s in sbws] + [
                (f"pk_sbw{s}", lambda s=s: pk(zb, sbw=s)) for s in sbws]
            res = {k: [] for k, _ in arms}
            with clocksample.during(period=0.5) as clk:
                for _ in range(A.rounds):
                    for k, fn in arms:
                        res[k].append(timed(fn))
            med = {k: round(statistics.median(v), 4) for k, v in res.items()}
            rec.update(arms_ms=res, arms_med=med,
                       seq_ms=res["seq_sbw1"], pk_ms=res["pk_sbw1"],
                       seq_med=med["seq_sbw1"], pk_med=med["pk_sbw1"],
                       saved_ms=round(med["seq_sbw1"] - med["pk_sbw1"], 4),
                       s_design_saved=round((med["seq_sbw1"] - med["pk_sbw1"]) * 14 * 180 / 1e3 / B, 3),
                       aiclk=clk.summary())
            for s in sbws:
                if s != 1:
                    rec[f"seq_sbw{s}_saved_s"] = round((med["seq_sbw1"] - med[f"seq_sbw{s}"]) * 14 * 180 / 1e3 / B, 3)
                    rec[f"pk_sbw{s}_saved_s"] = round((med["seq_sbw1"] - med[f"pk_sbw{s}"]) * 14 * 180 / 1e3 / B, 3)
            for t in (za, zb):
                ttnn.deallocate(t)
        for t in list(d.values()) + [xo] + [s for s in sts.values() if s is not None]:
            ttnn.deallocate(t)
    except Exception as e:                                                    # noqa: BLE001
        import traceback
        traceback.print_exc()
        rec["err"] = str(e).splitlines()[0][:400]
    emit(rec)
