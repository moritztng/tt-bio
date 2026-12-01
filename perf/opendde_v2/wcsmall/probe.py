"""OpenDDE v2 small-family op probe (row opendde-v2-wc-small): the shipped call against alternative programs, per shape.

Cases (shapes from the BH Tracy census, state/opendde-v2/WC/SMALL.md):
  atom   the atom transformer's k1_linear calls, [5, M, K] x [K, N] bf16, out bf16 or fp32, DiT ckc
  bias   AttentionPairBias.compute_bias's narrow projection, LN'd fp32 z [1, S, S, c] x [c, 16], out fp32
  opmo   the OPM output linear [rows*J, 1024] x [1024, 512] + bias, trunk ckc
  ctr    the confidence head's token-axis transpose [1, N, N, c] (0, 2, 1, 3): ttnn.permute vs pair_transpose
  p201   PWA's value-head permute (2, 0, 1): ttnn.permute vs tenstorrent.permute_201
  opmc   the OPM contraction [M, K] x [N, K]^T, trunk ckc (shipped plan vs out-block variants at the same K block)
Every arm is checked torch.equal against the shipped call on the same inputs; only equal arms can be a
bit-identical lever. Timing: 2 warm calls per arm, then --reps rounds, arms interleaved inside each round,
ttnn.synchronize_device around every call; AICLK sampled every 0.2 s during the timed rounds. One JSON line per case.

usage: TT_VISIBLE_DEVICES=<chip> timeout 2400 python perf/opendde_v2/wcsmall/probe.py --cases atom,bias,opmo,opmc --out x.jsonl
"""
import argparse, glob, itertools, json, statistics, sys, threading, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
ap = argparse.ArgumentParser()
ap.add_argument("--cases", default="ctr,p201,atom,bias,opmo,opmc")  # p2 adds opmo2 (the served 2D / blocked view)
ap.add_argument("--reps", type=int, default=7)
ap.add_argument("--maxarms", type=int, default=24)
ap.add_argument("--out", required=True)
A = ap.parse_args()

from tt_bio.main import ensure_p300_mesh_descriptor
ensure_p300_mesh_descriptor()
import torch, ttnn
from tt_bio import tenstorrent as T, opendde

dev = T.get_device()
cases = A.cases.split(",")
T._LEVERS = frozenset(opendde.BH_NORMAL_LEVERS) | ({"small_mm"} if "smm" in cases else set())
GRID = dev.compute_with_storage_grid_size()
DIT_CKC = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4,
                                                 fp32_dest_acc_en=True, packer_l1_acc=True)
TRUNK_CKC = T.trunk_compute_kernel_config(DIT_CKC)
g = torch.Generator().manual_seed(0)


def up(t, dt):
    return ttnn.from_torch(t, dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev)


def aiclk():
    out = []
    for f in sorted(glob.glob("/sys/class/tenstorrent/*/tt_aiclk")):
        try:
            out.append(int(open(f).read().split()[0]))
        except (OSError, ValueError, IndexError):
            pass
    return out


class Sampler:
    def __enter__(self):
        self.s, self.stop = [], threading.Event()
        def loop():
            while not self.stop.wait(0.2):
                self.s.append(aiclk())
        self.t = threading.Thread(target=loop, daemon=True); self.t.start()
        return self

    def __exit__(self, *a):
        self.stop.set(); self.t.join()

    def summary(self):
        v = [max(x) for x in self.s if x]
        return {"median": statistics.median(v), "min": min(v), "n": len(v)} if v else None


def mm_arms(mt, kt, nt, mmax=8):
    """minimal_matmul blocks: K block a divisor of K tiles, subblock h*w <= 4 (fp32 dest)."""
    out = []
    for m in (1, 2, 4, 8):
        if m > mmax:
            continue
        for k in [d for d in (1, 2, 4, 8) if kt % d == 0] or [1]:
            for n in sorted({min(nt, x) for x in (1, 2, 4, 8, 16)}):
                # the largest fp32-dest subblock (h*w <= 4) each way round
                subs = [(sh, sw) for sh, sw in ((1, 4), (2, 2), (4, 1), (1, 2), (2, 1), (1, 1)) if not (m % sh or n % sw)]
                best = max(sh * sw for sh, sw in subs)
                out += [("mm", m, k, n, sh, sw) for sh, sw in subs if sh * sw == best][:2]
    return out


def mm_call(blk, x, w, bias, ckc, dtype):
    _, m, k, n, sh, sw = blk
    cfg = ttnn.MinimalMatmulConfig(M_block_size=m, K_block_size=k, N_block_size=n, subblock_h=sh, subblock_w=sw,
                                   compute_with_storage_grid_size=ttnn.CoreCoord(GRID.x, GRID.y))
    return ttnn.experimental.minimal_matmul(x, w, bias_tensor=bias, compute_kernel_config=ckc, dtype=dtype, config=cfg)


def run_case(name, shape, base, arms, ref64=None):
    """arms: list of (label, fn). Equality against base first, then interleaved timing of base + equal arms + the
    two fastest-looking unequal ones are timed too (for the GATED column). ref64: the float64 product of the
    device operands; every arm and the base then also carry rel64, their error against it."""
    ref = ttnn.to_torch(base()).float()
    rec = {"case": name, "shape": shape, "arms": {}}
    def r64(o):
        return float((o.double().reshape(ref64.shape) - ref64).norm() / ref64.norm().clamp_min(1e-300))
    if ref64 is not None:
        rec["base_rel64"] = r64(ref)
    live = [("base", base)]
    for lab, fn in arms:
        try:
            o = ttnn.to_torch(fn()).float()
            eq = bool(torch.equal(o, ref))
            d = (o - ref)
            rel = float(d.norm() / ref.norm().clamp_min(1e-30))
            rec["arms"][lab] = {"eq": eq, "rel": rel}
            if ref64 is not None:
                rec["arms"][lab]["rel64"] = r64(o)
            live.append((lab, fn))
        except Exception as exc:  # noqa: BLE001  a refused program is a data point
            rec["arms"][lab] = {"err": str(exc).splitlines()[0][:160]}
    # warm + quick single timing to prune to maxarms
    def t1(fn):
        ttnn.synchronize_device(dev); t = time.perf_counter(); o = fn(); ttnn.synchronize_device(dev)
        dt = time.perf_counter() - t; ttnn.deallocate(o); return dt
    quick = {}
    for lab, fn in live:
        t1(fn); quick[lab] = min(t1(fn), t1(fn))
    keep = ["base"] + sorted([l for l in quick if l != "base"], key=quick.get)[:A.maxarms]
    fns = dict(live)
    ts = {l: [] for l in keep}
    with Sampler() as s:
        for _ in range(A.reps):
            for l in keep:
                ts[l].append(t1(fns[l]))
    for l in keep:
        rec["arms"].setdefault(l, {})["ms"] = round(1e3 * statistics.median(ts[l]), 4)
    rec["aiclk"] = s.summary()
    b = rec["arms"]["base"]["ms"]
    eqs = [(v["ms"], l) for l, v in rec["arms"].items() if l != "base" and v.get("eq") and "ms" in v]
    neq = [(v["ms"], l) for l, v in rec["arms"].items() if l != "base" and v.get("eq") is False and "ms" in v]
    rec["best_eq"] = min(eqs) if eqs else None
    rec["best_any"] = min(eqs + neq) if eqs + neq else None
    rec["base_ms"] = b
    print(json.dumps({k: rec[k] for k in ("case", "shape", "base_ms", "best_eq", "best_any", "aiclk")}), flush=True)
    with open(A.out, "a") as f:
        f.write(json.dumps(rec) + "\n")


def linear_case(name, M, K, N, xdt, odt, ckc, bias=False, batch=5, base_fn=None, mmax=8, view=None, f64=True, site=None):
    """view: the shape the model hands ttnn (e.g. OPM's 2D (rows*J, K)); default [batch, M, K]."""
    x = up(torch.randn(*(view or (batch, M, K)), generator=g), xdt)
    w = up(torch.randn(K, N, generator=g) / K ** 0.5, ttnn.bfloat16)
    bb = up(0.1 * torch.randn(1, N, generator=g), ttnn.bfloat16) if bias else None
    base = base_fn(x, w, bb) if base_fn else (lambda: T.k1_linear(x, w, bb, compute_kernel_config=ckc, dtype=odt))
    arms = [("auto", lambda: ttnn.linear(x, w, bias=bb, dtype=odt, compute_kernel_config=ckc))]
    mt, kt, nt = -(-batch * M // 32), -(-K // 32), -(-N // 32)
    arms += [(":".join(map(str, blk)), (lambda blk=blk: mm_call(blk, x, w, bb, ckc, odt))) for blk in mm_arms(mt, kt, nt, mmax)]
    if site and "smm" in cases:  # the served path: T.small_mm with the lever on, must equal its table's arm
        arms.append(("small_mm", lambda: T.small_mm(site, x, w, bb, ckc, odt)))
    ref64 = None
    if f64 and batch * M * K <= 2.5e8:  # the float64 operand copy stays under ~2 GB host
        ref64 = ttnn.to_torch(x).double() @ ttnn.to_torch(w).double()
        if bb is not None:
            ref64 = ref64 + ttnn.to_torch(bb).double().reshape(-1)
    run_case(name, [batch, M, K, N, str(xdt), str(odt)] + ([list(view)] if view else []), base, arms, ref64)
    for t in (x, w, bb):
        if t is not None:
            ttnn.deallocate(t)


if "ctr" in cases:
    from tt_bio import pair_transpose as PT
    for N, C in ((256, 512), (512, 512), (1024, 512)):
        for dt in (ttnn.bfloat16, ttnn.float32):
            x = up(torch.randn(1, N, N, C, generator=g), dt)
            run_case("ctr", [N, C, str(dt), PT.eligible(x)], lambda: ttnn.permute(x, (0, 2, 1, 3)),
                     [("pair_transpose", lambda: PT.pair_transpose(x))])
            ttnn.deallocate(x)
if "p201" in cases:
    for A_, B_, C_ in ((512, 1024, 64), (1280, 512, 64), (1280, 256, 64), (512, 1024, 128)):
        for dt in (ttnn.bfloat16, ttnn.float32):
            x = up(torch.randn(A_, B_, C_, generator=g), dt)
            def pbase(x=x):  # the clone both arms pay, freed like permute_201 frees its input
                c = ttnn.clone(x); y = ttnn.permute(c, (2, 0, 1)); ttnn.deallocate(c); return y
            run_case("p201", [A_, B_, C_, str(dt)], pbase,
                     [("permute_201", lambda: T.permute_201(ttnn.clone(x)))])
            ttnn.deallocate(x)
if "atom" in cases:
    for M in (3404, 7668, 1737):
        for K, N in ((256, 128), (128, 256), (128, 128)):
            for odt in (ttnn.bfloat16, ttnn.float32):
                linear_case("atom", M, K, N, ttnn.bfloat16, odt, DIT_CKC, site="atom")
if "bias" in cases:
    for S, C in ((462, 256), (926, 256), (1924, 256), (1024, 512)):
        def bfn(x, w, bb):
            return lambda: ttnn.linear(x, w, compute_kernel_config=DIT_CKC, core_grid=T.CORE_GRID_MAIN, dtype=ttnn.float32)
        linear_case("bias", S * S, C, 16, ttnn.float32, ttnn.float32, DIT_CKC, batch=1, base_fn=bfn, site="bias")
if "opmo" in cases:
    for rows, J in ((256, 256), (256, 512), (256, 1024)):
        def ofn(x, w, bb):
            return lambda: ttnn.linear(x, w, bias=bb, compute_kernel_config=TRUNK_CKC)
        linear_case("opmo", rows * J, 1024, 512, ttnn.bfloat16, ttnn.bfloat16, TRUNK_CKC, bias=True, batch=1, base_fn=ofn)
if "opmo2" in cases:
    # The served view: OuterProductMean flattens to one 2D call, or opm_proj_blocks row blocks, unpinned grid.
    for rows, J in ((256, 256), (512, 512), (256, 1024)):
        nb = T.opm_proj_blocks(rows, J)
        view = (rows * J, 1024) if nb == 1 else (nb, rows * J // nb, 1024)
        def ofn2(x, w, bb):
            return lambda: ttnn.linear(x, w, bias=bb, compute_kernel_config=TRUNK_CKC)
        linear_case("opmo2", rows * J, 1024, 512, ttnn.bfloat16, ttnn.bfloat16, TRUNK_CKC, bias=True, batch=1,
                    base_fn=ofn2, view=view, site="opmo")
if "opmc" in cases:
    for M, N, K in ((2048, 8192, 1280), (4096, 16384, 1280), (8192, 32768, 1280)):
        x = up(torch.randn(M, K, generator=g) / 30, ttnn.bfloat16)
        y = up(torch.randn(N, K, generator=g) / 30, ttnn.bfloat16)
        mt, nt, kt = M // 32, N // 32, K // 32
        pc = T.opm_contract_config(mt, nt, kt, GRID)
        if dev.arch() != ttnn.Arch.WORMHOLE_B0 and (-(-mt // GRID.y) % 4 == 0 or kt % GRID.x == 0):
            pc = None
        base = lambda pc=pc: ttnn.matmul(x, y, transpose_b=True, program_config=pc, compute_kernel_config=TRUNK_CKC)
        arms = [("auto", lambda: ttnn.matmul(x, y, transpose_b=True, compute_kernel_config=TRUNK_CKC))]
        if pc is not None:
            pcm, pcn, ibw = pc.per_core_M, pc.per_core_N, pc.in0_block_w
            for obh, obw in itertools.product((1, 2, 4, 8), (1, 2, 4, 8, 16)):
                if pcm % obh or pcn % obw:
                    continue
                for sh, sw in ((1, 4), (2, 2), (4, 1), (1, 2), (2, 1)):
                    if obh % sh or obw % sw:
                        continue
                    def f(obh=obh, obw=obw, sh=sh, sw=sw):
                        p = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
                            compute_with_storage_grid_size=(GRID.x, GRID.y), in0_block_w=ibw, out_subblock_h=sh,
                            out_subblock_w=sw, out_block_h=obh, out_block_w=obw, per_core_M=pcm, per_core_N=pcn,
                            transpose_mcast=False, fused_activation=None, fuse_batch=False)
                        return ttnn.matmul(x, y, transpose_b=True, program_config=p, compute_kernel_config=TRUNK_CKC)
                    arms.append((f"2d:{ibw}:{obh}:{obw}:{sh}:{sw}", f))
        run_case("opmc", [M, N, K, None if pc is None else [pc.per_core_M, pc.per_core_N, pc.in0_block_w]], base, arms)
        ttnn.deallocate(x); ttnn.deallocate(y)
print("probe done", flush=True)
