"""RFD4's triangle tail per stage, standalone, at a batch: the move back (permute_back_pk) and plain T2 as the trunk
runs them where `pair_tail_cm` declines, each timed whole and with one stage ablated to its I/O-only form, then the
two in sequence under one sync (what a channel-major reader has to beat), and at batch 1 T2CM with the Wormhole
one-part limit lifted (the two-part reader, bit-compared with the sequence).

Shapes are RFD4's: hidden 256 -> c_z 384, bf16 pair stream, g_out bfp8 (trimul_t1g8), p GEMM HiFi2. The contraction's
output is bf16 at batch 1 and bfp8 at a batch (pair_x8), and the moved x stays bfp8 there (pair_x8t), so each leg
reads what the trunk gives it.

Ablation masks. T2 (trimul_tail.T2_ABL): 1 LayerNorm, 2 p GEMM, 8 epilogue, 16 sigmoid, 32 no writes, 64 no reads.
Move (permute_back_pk.ABL): 1 no read, 2 no tilize / transpose, 4 no write. T2CM data movement (T2_DMABL): 1 no
gather, 2 no stage reads, 4 no g / z reads, 8 no writes.

usage: TT_VISIBLE_DEVICES=<chip> timeout 600 python perf/rfd4/whtail/stages.py --n 352 --batches 1,4 --out f.jsonl
"""
import argparse, hashlib, json, statistics, sys, time
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[3]))
sys.path.append(str(Path(__file__).resolve().parents[2]))  # perf/ for clocksample
ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=352)
ap.add_argument("--batches", default="1,4")
ap.add_argument("--reps", type=int, default=20)
ap.add_argument("--t2abl", default="1,2,8,16,32,64,96,27,123")
ap.add_argument("--pkabl", default="1,2,4,5,7")
ap.add_argument("--dmabl", default="1,2,3,4,8,12,15")
ap.add_argument("--legs", default="t2,pk,seq,cm")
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
ints = lambda s: [int(v) for v in s.split(",") if v]  # noqa: E731


def up(t, dtype=ttnn.bfloat16):
    return ttnn.from_torch(t.contiguous(), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=dev,
                           memory_config=ttnn.DRAM_MEMORY_CONFIG)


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


def sha(t):
    return hashlib.sha256(ttnn.to_torch(t).to(torch.bfloat16).view(torch.int16).numpy().tobytes()).hexdigest()[:16]


def sweep(rec, f, mod, knob, masks):
    """f timed at knob 0, then under each mask (a different program, compiled on its first call)."""
    rec["ms"] = timed(f)
    for m in masks:
        setattr(mod, knob, m)
        try:
            rec[f"ms_abl{m}"] = timed(f)
        except Exception as e:                                                # noqa: BLE001
            rec[f"err_abl{m}"] = str(e).splitlines()[0][:200]
        finally:
            setattr(mod, knob, 0)


TT.T2 = TT.T2CM = TT.T2_HIFI2 = True
emit({"start": True, "n": A.n, "grid": grid, "ckc": [str(c) for c in ckc], "arch": T.arch_name()})
legs = A.legs.split(",")
for B in ints(A.batches):
    n = A.n
    gen = torch.Generator().manual_seed(n * 7 + B)
    x = (torch.randn(B, n, n, K, generator=gen) * 2 + torch.randn(B, n, n, 1, generator=gen)).to(torch.bfloat16)
    zh = torch.randn(B, n, n, N, generator=gen).to(torch.bfloat16)
    xdt = ttnn.bfloat16 if B == 1 else ttnn.bfloat8_b
    d = {"x": up(x, xdt), "xcm": up(x.permute(0, 3, 1, 2), xdt),
         "g": up(torch.randn(B, n, n, N, generator=gen), ttnn.bfloat8_b),
         "w": up(torch.randn(K, N, generator=gen) / K ** 0.5),
         "gamma": up(1 + 0.1 * torch.randn(1, K, generator=gen)), "beta": up(0.1 * torch.randn(1, K, generator=gen))}
    xo = ttnn.allocate_tensor_on_device(ttnn.Shape([B, n, n, K]), xdt, ttnn.TILE_LAYOUT, dev,
                                        ttnn.DRAM_MEMORY_CONFIG)
    t2 = lambda z, xin=None: TT.fused_tail_ln(d["x"] if xin is None else xin, d["gamma"], d["beta"], d["w"],  # noqa: E731
                                              d["g"], z, ckc, grid, stream16=True)
    pk = lambda: PK.permute_back_pk(d["xcm"], xo, grid)  # noqa: E731
    cm = lambda z: TT.fused_tail_ln_cm(d["xcm"], d["gamma"], d["beta"], d["w"], d["g"], z, ckc, grid,  # noqa: E731
                                       stream16=True)
    shas = {}
    with T.lever_scope(frozenset({"pair_tail_cm", "pair_bf16z", "pair_tail", "pair_batch"})):
        for leg in legs:
            rec = {"leg": leg, "n": n, "batch": B}
            z = up(zh)
            try:
                with clocksample.during(period=0.5) as clk:
                    if leg == "t2":
                        if t2(z) is None:
                            raise RuntimeError(f"T2 declined: {dict(TT.REJECTS)}")
                        sweep(rec, lambda: t2(z), TT, "T2_ABL", ints(A.t2abl))
                    elif leg == "pk":
                        pk(); ttnn.synchronize_device(dev)
                        if B == 1:
                            rec["exact"] = bool(torch.equal(ttnn.to_torch(xo), x))
                        sweep(rec, pk, PK, "ABL", ints(A.pkabl))
                    elif leg == "seq":
                        pk(); t2(z, xo); ttnn.synchronize_device(dev)
                        shas["seq"] = rec["sha"] = sha(z)
                        rec["ms"] = timed(lambda: (pk(), t2(z, xo)))
                    elif leg == "psig":
                        # T2 with the sigmoid on the packer thread (trimul_tail.T2_PSIG 1: sigmoid(g) handed over
                        # float32, 2: bf16) against plain T2: one call from the same z against a float64 reference
                        # built from the operands as the device holds them, the bits, then interleaved warm timing.
                        f = lambda t: ttnn.to_torch(t).double()  # noqa: E731
                        x64 = f(d["x"])
                        mu = x64.mean(-1, keepdim=True)
                        xn = (x64 - mu) / torch.sqrt((x64 - mu).pow(2).mean(-1, keepdim=True) + 1e-5)
                        upd = ((xn * f(d["gamma"]).reshape(-1)[:K] + f(d["beta"]).reshape(-1)[:K])
                               @ f(d["w"]).reshape(K, N)) * torch.sigmoid(f(d["g"]))
                        del x64, xn, mu
                        err = lambda o: float(((o.double() - zh.double() - upd).pow(2).mean()  # noqa: E731
                                               / upd.pow(2).mean()).sqrt())
                        t2(z); ttnn.synchronize_device(dev)
                        a = ttnn.to_torch(z).float()
                        rec["base_upd_rel_rms_f64"] = err(a)
                        for v in (1, 2):
                            z2 = up(zh)
                            TT.T2_PSIG = v
                            try:
                                t2(z2); ttnn.synchronize_device(dev)
                                b = ttnn.to_torch(z2).float()
                                r = {"bit_equal": bool(torch.equal(a, b)), "max_abs_diff": float((a - b).abs().max()),
                                     "n_diff": int((a != b).sum()), "upd_rel_rms_f64": err(b),
                                     "finite": bool(torch.isfinite(b).all())}
                                base, lev = [], []
                                for _ in range(3):
                                    TT.T2_PSIG = 0
                                    base.append(timed(lambda: t2(z)))
                                    TT.T2_PSIG = v
                                    lev.append(timed(lambda: t2(z2)))
                                r["base_ms"], r["psig_ms"] = base, lev
                            except Exception as e:                            # noqa: BLE001
                                r = {"err": str(e).splitlines()[0][:200]}
                            finally:
                                TT.T2_PSIG = 0
                                ttnn.deallocate(z2)
                            rec[f"psig{v}"] = r
                        del upd
                    elif leg == "cm":
                        if B > 1:
                            rec["skipped"] = "T2CM takes one design (cm_shape); the batched reader is lever L3"
                        else:
                            rec["parts_needed"] = TT._t2cm_parts(d["w"])
                            prev = dict(TT.T2CM_MAX_P)
                            TT.T2CM_MAX_P[T.arch_name()] = 8
                            try:
                                if cm(z) is None:
                                    raise RuntimeError(f"T2CM declined: {dict(TT.REJECTS)}")
                                ttnn.synchronize_device(dev)
                                rec["sha"] = sha(z)
                                rec["bit_equal_seq"] = rec["sha"] == shas.get("seq")
                                sweep(rec, lambda: cm(z), TT, "T2_DMABL", ints(A.dmabl))
                            finally:
                                TT.T2CM_MAX_P.clear(); TT.T2CM_MAX_P.update(prev)
                rec["aiclk"] = clk.summary()
            except Exception as e:                                            # noqa: BLE001
                import traceback
                traceback.print_exc()
                rec["err"] = str(e).splitlines()[0][:300]
            emit(rec)
            ttnn.deallocate(z)
    for t in list(d.values()) + [xo]:
        ttnn.deallocate(t)
