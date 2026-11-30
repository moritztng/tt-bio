"""Boltz-2 PWA (8 heads x 32, c_m 64) at served MSA depth: the shipped fused head path step by step,
against a channel-major formulation with no in-tile transpose of the 256-wide v, g or o.

* fused: `PairWeightedAveraging._heads_fused` as it runs for Boltz-2 (head_dim 32 takes it, see
  `_PWA_FULL_HEADS_FUSED`). Two WH transposes and two outer permutes of a [rows, T, 256] tensor per block.
* cmajor: m^T [rows, 64, T] by one WH transpose of the 64-wide input. v^T and g^T come out of a batched
  W^T @ m^T (ttnn cannot broadcast in0 over the batch, so the [256, 64] weight is repeated over rows:
  21 MB at 320 rows). [rows, 256, T] splits into [rows, 8, 32, T] on tile rows, so heads reach the batch
  axis by one outer tile permute and back by another. The gate multiplies in that layout, Wo^T @ (o*g)^T
  sums the heads in K, and one WH transpose of the 64-wide result returns [rows, T, 64].
  Same products and sums; graded against the same float64 reference.

usage: TT_VISIBLE_DEVICES=<chip> python pwa32_split.py OUT [ROWS=320] [TOKENS=768] [REPS=5] [ARMS=fused,cmajor] [HEAD_DIM=32]
       HEAD_DIM=8 is Protenix-v2 / OpenFold3 (8 heads x 8): only the `unpadded` arm applies there, the shipped
       `_heads_unpadded` step by step, with the row layer norm timed in front of it (its output is dropped).
       (more arms: cmajor_hifi3, cmajor_hifi2 = cmajor with the head contraction at that fidelity;
        cmajor_pret = token weights pre-transposed, no transpose_b; cmajor_nof32 = head contraction without
        fp32 dest accumulation (twice the dest tiles per subblock); cmajor_hifi2_nof32 = both;
        cmajor_w8 = token weights in bfloat8_b;
        phead = per-head channel-major: each head's v^T [rows, 32, T] is already [rows*32, T] on tile rows, so the
        head contraction is 8 batch-1 matmuls on ttnn's planner with no outer permute either side; o*g per
        head, one concat back to [rows, 256, T]; phead_cg = the same with core_grid on the head matmuls;
        flat = channel-major over the whole block: m as one [64, rows*T] matrix (a view and one 2D transpose of
        the 64-wide input), v and g as plain [256, 64] @ [64, rows*T] matmuls with no repeated weights. A
        [256, rows*T] tile tensor has head h's tiles in (row, token tile) order, which is the tile order of
        [8, rows*32, T], so heads reach the batch axis by `ttnn.experimental.view` instead of a permute, the
        gate multiplies in that layout, and Wo^T [64, 256] @ (o*g) sums the heads. No 256-wide data movement.)
"""
import functools, json, statistics, sys, time
from pathlib import Path

OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
ROWS = int(sys.argv[2]) if len(sys.argv) > 2 else 320
T_ = int(sys.argv[3]) if len(sys.argv) > 3 else 768
REPS = int(sys.argv[4]) if len(sys.argv) > 4 else 5
ARMS = sys.argv[5].split(",") if len(sys.argv) > 5 else ["fused", "cmajor"]
HD_ARG = int(sys.argv[6]) if len(sys.argv) > 6 else 32
LOG = open(OUT / "split.jsonl", "a")


def log(**kw):
    kw["t_unix"] = time.time(); line = json.dumps(kw, default=str)
    LOG.write(line + "\n"); LOG.flush(); print(line, flush=True)


def aiclk():
    out = {}
    for p in Path("/sys/class/tenstorrent").glob("tenstorrent!*"):
        try:
            out[p.name.split("!")[1]] = int((p / "tt_aiclk").read_text().split()[0])
        except Exception:
            pass
    return out


from tt_bio.main import ensure_p300_mesh_descriptor
ensure_p300_mesh_descriptor()
import torch, ttnn
import tt_bio.tenstorrent as T
T_mod = T

torch.manual_seed(0)
dev = T.get_device()
ckc = ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                                       fp32_dest_acc_en=True, packer_l1_acc=True)
C_M, H, HD = 64, 8, HD_ARG
TL = ttnn.TILE_LAYOUT
bf = lambda t: t.to(torch.bfloat16)
up = lambda t: ttnn.from_torch(bf(t), layout=TL, device=dev, dtype=ttnn.bfloat16)
lin = dict(compute_kernel_config=ckc, core_grid=T.CORE_GRID_MAIN)
log(ev="start", rows=ROWS, tokens=T_, reps=REPS, arch=str(dev.arch()), aiclk=aiclk())

mn = bf(torch.randn(ROWS, T_, C_M))
wv, wg = bf(torch.randn(C_M, H * HD) / C_M ** 0.5), bf(torch.randn(C_M, H * HD) / C_M ** 0.5)
wo = bf(torch.randn(H * HD, C_M) / (H * HD) ** 0.5)
w = bf(torch.softmax(torch.randn(H, T_, T_), -1))
# data=<file>: one kernel row block of a real fold (perf/spd/pwa_fold_check.py dumps it where the kernel and the stock
# path disagree) in place of the random operands; hifi3: the fidelity the models serve this op at.
DATA = next((a[5:] for a in sys.argv if a.startswith("data=")), None)
if DATA:
    _d = torch.load(DATA)
    mn, wv, wg, wo, w = (bf(_d[k]) for k in ("m", "wv", "wg", "wo", "w"))
    ROWS, T_ = int(mn.shape[0]), int(mn.shape[1])
    log(ev="data", file=DATA, rows=ROWS, tokens=T_, far=_d.get("far"))
if "acc0" in sys.argv:           # the kernel with all of K in the fp32 dest (the form with the Wormhole fault)
    from tt_bio import pwa_heads as _PH
    _PH.ACC = 0
if "hifi3" in sys.argv:
    ckc = ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi3, math_approx_mode=False,
                                           fp32_dest_acc_en=True, packer_l1_acc=True)
    lin = dict(lin, compute_kernel_config=ckc)
v = mn.double() @ wv.double(); g = torch.sigmoid(mn.double() @ wg.double())
o = torch.einsum("hij,rjhc->rihc", w.double(), v.reshape(ROWS, T_, H, HD)) * g.reshape(ROWS, T_, H, HD)
ref = o.reshape(ROWS, T_, H * HD) @ wo.double()
del v, g, o

mc = up(mn); W = up(w); Wv, Wg, Wo = up(wv), up(wg), up(wo)
padded = HD == 32          # the fused / cmajor / phead / flat arms are written for full 32-wide heads
rep = lambda x: up(x.t().contiguous().unsqueeze(0).expand(ROWS, -1, -1).contiguous())
WvT, WgT, WoT = (rep(wv), rep(wg), rep(wo)) if padded else (None,) * 3                     # [rows, 256, 64] x2, [rows, 64, 256]


def proj(x, wt):
    o = T._narrow_proj_linear(x, wt, ckc, x.dtype) if T._PWA_PROJ else None
    return ttnn.linear(x, wt, **lin) if o is None else o


def err(x):
    x = x.double(); d = x - ref
    i = int(d.abs().argmax())
    at = [int(v) for v in torch.unravel_index(torch.tensor(i), d.shape)]
    # the worst element (index, reference, result) and how many sit far outside the rounding noise
    return dict(rel_rms=float(d.pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()), max_abs=float(d.abs().max()),
                finite=bool(torch.isfinite(x).all()), worst=dict(at=at, ref=float(ref.flatten()[i]),
                got=float(x.flatten()[i])), n_far=int((d.abs() > 8 * d.pow(2).mean().sqrt()).sum()),
                ref_rms=float(ref.pow(2).mean().sqrt()), ref_max=float(ref.abs().max()))


def fused(s):
    rows, T = ROWS, T_
    s("v", lambda: proj(mc, Wv))                                                   # [rows, T, 256]
    s("v_tWH", lambda x: ttnn.permute(x, (0, 2, 1)))                              # [rows, 256, T]
    s("v_outer", lambda x: ttnn.reshape(ttnn.permute(ttnn.reshape(x, (rows, H, HD, T)), (1, 0, 2, 3)),
                                        (H, rows * HD, T)))
    s("head_mm", lambda x: ttnn.matmul(x, W, transpose_b=True, **lin))
    s("o_outer", lambda x: ttnn.reshape(ttnn.permute(ttnn.reshape(x, (H, rows, HD, T)), (1, 0, 2, 3)),
                                        (rows, H * HD, T)))
    s("o_tWH", lambda x: ttnn.permute(x, (0, 2, 1)))                              # [rows, T, 256]
    s("g", lambda x: (x, proj(mc, Wg)), keep=True)
    s("gate_mul", lambda xg: ttnn.multiply_(xg[0], xg[1], input_tensor_b_activations=[ttnn.UnaryOpType.SIGMOID]))
    s("o_proj", lambda x: proj(x, Wo))


def cmajor(s, head_lin=lin, Wh=None):
    rows, T = ROWS, T_
    s("mT", lambda: ttnn.transpose(mc, -2, -1))                                    # [rows, 64, T]
    s("vT", lambda m: (m, ttnn.matmul(WvT, m, **lin)), keep=True)                  # [rows, 256, T]
    s("v_outer", lambda mv: (mv[0], ttnn.reshape(ttnn.permute(ttnn.reshape(mv[1], (rows, H, HD, T)),
                                                              (1, 0, 2, 3)), (H, rows * HD, T))), keep=True)
    s("head_mm", lambda mv: (mv[0], ttnn.matmul(mv[1], W, transpose_b=True, **head_lin) if Wh is None
                             else ttnn.matmul(mv[1], Wh, **head_lin)), keep=True)
    s("o_outer", lambda mo: (mo[0], ttnn.reshape(ttnn.permute(ttnn.reshape(mo[1], (H, rows, HD, T)),
                                                              (1, 0, 2, 3)), (rows, H * HD, T))), keep=True)
    s("gT", lambda mo: (mo[1], ttnn.matmul(WgT, mo[0], **lin)), keep=True)
    s("gate_mul", lambda og: ttnn.multiply_(og[0], og[1], input_tensor_b_activations=[ttnn.UnaryOpType.SIGMOID]))
    s("outT", lambda x: ttnn.matmul(WoT, x, **lin))                                # [rows, 64, T]
    s("out_tWH", lambda x: ttnn.transpose(x, -2, -1))                              # [rows, T, 64]


def unpadded(s):
    rows, T = ROWS, T_
    s("ln", lambda: (ttnn.deallocate(ttnn.layer_norm(mc, epsilon=1e-5, compute_kernel_config=ckc)), mc)[1])
    s("v", lambda m: proj(m, Wv))                                                  # [rows, T, H*hd]
    s("v_perm", lambda x: ttnn.reshape(ttnn.permute(x, (2, 0, 1)), (H, HD * rows, T)))
    s("head_mm", lambda x: ttnn.matmul(x, W, transpose_b=True, **HEAD_LIN[0]))
    s("o_perm", lambda x: T_mod.permute_120(ttnn.reshape(x, (H * HD, rows, T))))   # [rows, T, H*hd]
    s("g", lambda x: (x, proj(mc, Wg)), keep=True)
    s("gate_mul", lambda xg: ttnn.multiply_(xg[0], xg[1], input_tensor_b_activations=[ttnn.UnaryOpType.SIGMOID]))
    s("o_proj", lambda x: proj(x, Wo))
    s("resid", lambda x: (ttnn.deallocate(ttnn.add(mc, x)), x)[1])                 # timed, dropped


if not padded:
    ARMS = [a for a in ARMS if a.startswith("unpadded") or (a.startswith("kern") and a not in ("kern_tail", "kern_head"))]
WvTh = [up(wv[:, h * HD:(h + 1) * HD].t().contiguous().unsqueeze(0).expand(ROWS, -1, -1).contiguous())
        for h in range(H)] if padded else None
WgTh = [up(wg[:, h * HD:(h + 1) * HD].t().contiguous().unsqueeze(0).expand(ROWS, -1, -1).contiguous())
        for h in range(H)] if padded else None
Wh1 = [up(w[h].unsqueeze(0)) for h in range(H)]                 # [1, T, T] per head, as head_weights returns


def phead(s, head_lin=dict(compute_kernel_config=ckc)):
    rows, T = ROWS, T_
    s("mT", lambda: ttnn.transpose(mc, -2, -1))
    s("vT", lambda m: (m, [ttnn.reshape(ttnn.matmul(WvTh[h], m, **lin), (1, rows * HD, T)) for h in range(H)]),
      keep=True)
    s("head_mm", lambda mv: (mv[0], [ttnn.matmul(v, Wh1[h], transpose_b=True, **head_lin)
                                     for h, v in enumerate(mv[1])]), keep=True)
    s("gT", lambda mo: (mo[1], [ttnn.matmul(WgTh[h], mo[0], **lin) for h in range(H)]), keep=True)
    s("gate_mul", lambda og: [ttnn.multiply_(ttnn.reshape(o, (rows, HD, T)), g,
                                             input_tensor_b_activations=[ttnn.UnaryOpType.SIGMOID])
                              for o, g in zip(*og)])
    s("concat", lambda os: ttnn.concat(os, dim=1))                                 # [rows, 256, T]
    s("outT", lambda x: ttnn.matmul(WoT, x, **lin))
    s("out_tWH", lambda x: ttnn.transpose(x, -2, -1))


def kern(s, sig=1, head=True, rne=0):
    """The head path on tt_bio.pwa_heads: `head` (value projection into the contraction's layout), the stock head
    contraction, `tail` (gate, head sum, output projection). kern_tail keeps cmajor's value steps (32-wide heads)."""
    from tt_bio import pwa_heads as PH
    rows, T = ROWS, T_
    if "x" not in KW:
        KW["x"] = [up(t) for t in PH.expand(wv, wg, wo, H, HD)]
    Xv, Xg, Xo = KW["x"]
    if head:
        s("head", lambda: PH.head(mc, Xv, ckc, rne=rne))
    else:
        s("mT", lambda: ttnn.transpose(mc, -2, -1))
        s("vT", lambda m: ttnn.matmul(WvT, m, **lin))
        s("v_outer", lambda v: ttnn.reshape(ttnn.permute(ttnn.reshape(v, (rows, H, HD, T)), (1, 0, 2, 3)),
                                            (H, rows * HD, T)))
    s("head_mm", lambda v: ttnn.matmul(v, W, transpose_b=True, **HEAD_LIN[0]))
    s("tail", lambda o: PH.tail(mc, o, Xg, Xo, ckc, sig=sig, rne=rne))
    s("out_tWH", lambda x: ttnn.transpose(x, -2, -1))


def kern_head(s):
    """`head` in front of cmajor's stock tail (32-wide heads): isolates the value kernel."""
    from tt_bio import pwa_heads as PH
    rows, T = ROWS, T_
    if "x" not in KW:
        KW["x"] = [up(t) for t in PH.expand(wv, wg, wo, H, HD)]
    s("head", lambda: PH.head(mc, KW["x"][0], ckc))
    s("head_mm", lambda v: ttnn.matmul(v, W, transpose_b=True, **HEAD_LIN[0]))
    s("o_outer", lambda o: ttnn.reshape(ttnn.permute(ttnn.reshape(o, (H, rows, HD, T)), (1, 0, 2, 3)),
                                        (rows, H * HD, T)))
    s("gT", lambda o: (o, ttnn.matmul(WgT, ttnn.transpose(mc, -2, -1), **lin)), keep=True)
    s("gate_mul", lambda og: ttnn.multiply_(og[0], og[1], input_tensor_b_activations=[ttnn.UnaryOpType.SIGMOID]))
    s("outT", lambda x: ttnn.matmul(WoT, x, **lin))
    s("out_tWH", lambda x: ttnn.transpose(x, -2, -1))


KW = {}
# The head contraction's config, swapped by the *_h3 arms: HiFi4 with fp32 accumulation drops rare elements by 2^-k
# (mmdefect arm), HiFi3 does not.
ckc3 = ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi3, math_approx_mode=False,
                                        fp32_dest_acc_en=True, packer_l1_acc=True)
HEAD_LIN = [lin]


def h3(arm):
    def run(s):
        HEAD_LIN[0] = dict(lin, compute_kernel_config=ckc3)
        try:
            return arm(s)
        finally:
            HEAD_LIN[0] = lin
    return run


kern_s0, kern_p6, kern_f32, kern_nosig = (functools.partial(kern, sig=i) for i in (0, 2, 3, 4))
kern_r1, kern_r2, kern_r3 = (functools.partial(kern, rne=i) for i in (1, 2, 3))
kern_f32r3 = functools.partial(kern, sig=3, rne=3)
kern_r4, kern_r7 = (functools.partial(kern, rne=i) for i in (4, 7))
kern_f32r4 = functools.partial(kern, sig=3, rne=4)
kern_tail = functools.partial(kern, head=False)
kern_r4h3, unpadded_h3 = h3(kern_r4), h3(unpadded)
phead_cg = lambda s: phead(s, lin)
up2 = lambda x: up(x.t().contiguous())
WvF, WgF, WoF = (up2(wv), up2(wg), up2(wo)) if padded else (None,) * 3                    # [256, 64] x2, [64, 256]
view = ttnn.experimental.view


def flat(s):
    rows, T = ROWS, T_
    N = rows * T
    s("mT", lambda: ttnn.transpose(ttnn.reshape(mc, (N, C_M)), -2, -1))          # [64, rows*T]
    s("vT", lambda m: (m, ttnn.matmul(WvF, m, **lin)), keep=True)                  # [256, rows*T]
    s("head_mm", lambda mv: (mv[0], ttnn.matmul(view(mv[1], [H, rows * HD, T]), W, transpose_b=True, **lin)),
      keep=True)
    s("gT", lambda mo: (view(mo[1], [H * HD, N]), ttnn.matmul(WgF, mo[0], **lin)), keep=True)
    s("gate_mul", lambda og: ttnn.multiply_(og[0], og[1], input_tensor_b_activations=[ttnn.UnaryOpType.SIGMOID]))
    s("outT", lambda x: ttnn.matmul(WoF, x, **lin))                                # [64, rows*T]
    s("out_tWH", lambda x: ttnn.reshape(ttnn.transpose(x, -2, -1), (rows, T, C_M)))


def run(name, body):
    """Each rep runs the chain once with a sync after every step; per-step ms is the median over reps."""
    steps, total, out = {}, [], None
    for r in range(REPS + 1):
        state = {"x": None}
        t_all = 0.0

        def s(step, fn, keep=False):
            nonlocal t_all
            ttnn.synchronize_device(dev)
            t0 = time.perf_counter()
            x = fn() if state["x"] is None else fn(state["x"])
            ttnn.synchronize_device(dev)
            dt = (time.perf_counter() - t0) * 1e3
            t_all += dt
            if r:
                steps.setdefault(step, []).append(dt)
            state["x"] = x

        body(s)
        if r:
            total.append(t_all)
        out = state["x"]
    o = ttnn.to_torch(out).reshape(ROWS, T_, C_M)
    log(ev="arm", arm=name, total_ms=statistics.median(total), steps={k: round(statistics.median(v), 3)
        for k, v in steps.items()}, err=err(o), aiclk=aiclk())
    return o


def _fid(f, f32=True):
    k = ttnn.WormholeComputeKernelConfig(math_fidelity=f, math_approx_mode=False, fp32_dest_acc_en=f32,
                                         packer_l1_acc=True)
    return lambda s: cmajor(s, dict(lin, compute_kernel_config=k))


# cmajor with only the head contraction changed: its time and its error against the same float64 reference.
# pwa3 read HiFi2 at the HiFi4 time (WH 4.81 vs 4.93 ms per 320 block), so math is not what bounds it.
cmajor_hifi3, cmajor_hifi2 = _fid(ttnn.MathFidelity.HiFi3), _fid(ttnn.MathFidelity.HiFi2)
cmajor_nof32 = _fid(ttnn.MathFidelity.HiFi4, f32=False)
cmajor_hifi2_nof32 = _fid(ttnn.MathFidelity.HiFi2, f32=False)
Wt = up(w.transpose(-2, -1).contiguous())
cmajor_pret = lambda s: cmajor(s, Wh=Wt)
W8 = ttnn.from_torch(bf(w.transpose(-2, -1).contiguous()), layout=TL, device=dev, dtype=ttnn.bfloat8_b)
cmajor_w8 = lambda s: cmajor(s, Wh=W8)

def probe():
    """The tail's gated product x = o * sigmoid(g) read out directly: the output weight selects 64 of x's
    heads*head_dim channels at a time, so the kernel's output IS x (one exact product by 1.0 per element). Logs the
    worst elements against float64 with the o and g that produced them. 32-wide heads only."""
    from tt_bio import pwa_heads as PH
    Xv, Xg, _ = [up(t) for t in PH.expand(wv, wg, wo, H, HD)]
    g64 = mn.double() @ wg.double()
    o64 = torch.einsum("hij,rjhc->rihc", w.double(), (mn.double() @ wv.double()).reshape(ROWS, T_, H, HD)).reshape(
        ROWS, T_, H * HD)
    x64 = o64 * torch.sigmoid(g64)
    v64 = mn.double() @ wv.double()
    lay = lambda t: t.reshape(ROWS, T_, H, HD).permute(2, 0, 3, 1).reshape(H, ROWS * HD, T_)
    vd = PH.head(mc, Xv, ckc)
    od = ttnn.matmul(vd, W, transpose_b=True, **lin)
    for nm, dev, ref in (("v", vd, lay(v64)), ("o", od, lay(o64))):
        got = ttnn.to_torch(dev).double()[:, :ROWS * HD]
        d = (got - ref).abs()
        worst = []
        for i in torch.topk(d.flatten(), 6).indices:
            h, rc, t = (int(v) for v in torch.unravel_index(i, d.shape))
            worst.append(dict(h=h, row=rc // HD, c=rc % HD, t=t, got=float(got[h, rc, t]), ref=float(ref[h, rc, t])))
        log(ev="probe_" + nm, rms=float(d.pow(2).mean().sqrt()), n_far=int((d > 0.03).sum()), worst=worst)
        if nm == "v":
            h, rc, t = (int(v) for v in torch.unravel_index(d.argmax(), d.shape))
            r = rc // HD
            terms = (mn[r, t].double() * wv.double()[:, h * HD + rc % HD])
            log(ev="probe_terms", h=h, row=r, c=rc % HD, t=t, m=[float(v) for v in mn[r, t]],
                wv=[float(v) for v in wv[:, h * HD + rc % HD]], partial=[float(terms[:32].sum()), float(terms[32:].sum())])
    vh = ttnn.to_torch(vd)
    oh = ttnn.to_torch(od).double()
    ref = lay(o64)
    h, rc, t = (int(v) for v in torch.unravel_index((oh[:, :ROWS * HD] - ref).abs().argmax(), ref.shape))
    line = vh[h, rc].float()
    bits = line.float().view(torch.int32)
    emu = float((w.double()[h, t] * line.double()).sum())
    log(ev="probe_line", h=h, rc=rc, t=t, got=float(oh[h, rc, t]), ref=float(ref[h, rc, t]), emu_from_dev_v=emu,
        n_zero=int((line == 0).sum()), n_negzero=int(((line == 0) & torch.signbit(line)).sum()),
        n_tiny=int((line.abs() < 1e-30).sum()), n_nonfinite=int((~torch.isfinite(line)).sum()),
        abs_min=float(line.abs().min()), abs_max=float(line.abs().max()),
        low_bits=int((bits & 0xFFFF).ne(0).sum()), w_max=float(w[h, t].max()), w_argmax=int(w[h, t].argmax()),
        v_at_wmax=float(line[int(w[h, t].argmax())]))
    for nm, vv in (("reupload", up(vh)), ("reupload_clean", up(bf(vh.float() + 0.0)))):
        o2 = ttnn.to_torch(ttnn.matmul(vv, W, transpose_b=True, **lin)).double()
        d = (o2[:, :ROWS * HD] - ref).abs()
        log(ev="probe_" + nm, n_far=int((d > 0.03).sum()), max=float(d.max()), same_el=float(o2[h, rc, t]))
    vs = up(bf(lay(v64).float()))
    o3 = ttnn.to_torch(ttnn.matmul(vs, W, transpose_b=True, **lin)).double()
    d = (o3[:, :ROWS * HD] - ref).abs()
    log(ev="probe_hostv", n_far=int((d > 0.03).sum()), max=float(d.max()), same_el=float(o3[h, rc, t]))
    if "probe_only_o" in sys.argv:
        return
    for sig, rne in ((1, 0), (1, 4), (3, 0), (0, 0)):
        for sel in range(H * HD // C_M):
            ws = torch.zeros(H * HD, C_M)
            ws[sel * C_M + torch.arange(C_M), torch.arange(C_M)] = 1.0
            Xs = up(PH.expand(wv, wg, bf(ws), H, HD)[2])
            o = ttnn.matmul(PH.head(mc, Xv, ckc), W, transpose_b=True, **lin)
            got = ttnn.to_torch(ttnn.transpose(PH.tail(mc, o, Xg, Xs, ckc, sig=sig, rne=rne), -2, -1)).double()
            sl = slice(sel * C_M, (sel + 1) * C_M)
            d = (got - x64[..., sl]).abs()
            top = torch.topk(d.flatten(), 4).indices
            worst = []
            for i in top:
                r, t, c = (int(v) for v in torch.unravel_index(i, d.shape))
                worst.append(dict(at=[r, t, sel * C_M + c], got=float(got[r, t, c]), x=float(x64[r, t, sl][c]),
                                  o=float(o64[r, t, sl][c]), g=float(g64[r, t, sl][c])))
            log(ev="probe", sig=sig, rne=rne, sel=sel, rms=float(d.pow(2).mean().sqrt()), worst=worst)


def mmdefect():
    """The head contraction alone, stock ttnn.matmul on host-made bf16 v [H, ROWS*HD, T] by W^T, against float64 of
    the same bf16 operands: counts elements off by more than 0.03 (bf16 rounding of |o| < 1 is under 0.004) per seed and
    per compute config, to price the rare power-of-two outlier seen in the PWA head matmul."""
    F = ttnn.MathFidelity
    cfgs = dict(hifi4_fp32_l1=(F.HiFi4, True, True), hifi4_fp32=(F.HiFi4, True, False),
                hifi4_l1=(F.HiFi4, False, True), hifi4=(F.HiFi4, False, False), hifi3_fp32_l1=(F.HiFi3, True, True))
    for seed in range(4):
        gen = torch.Generator().manual_seed(1000 + seed)
        vs = bf(torch.randn(H, ROWS * HD, T_, generator=gen) * 1.2)
        ws = bf(torch.softmax(torch.randn(H, T_, T_, generator=gen), -1))
        r = vs.double() @ ws.double().transpose(-1, -2)
        vd, wd, wtd = up(vs), up(ws), up(ws.transpose(-1, -2).contiguous())
        for nm, (fid, fp32, l1) in cfgs.items():
            c = ttnn.WormholeComputeKernelConfig(math_fidelity=fid, math_approx_mode=False, fp32_dest_acc_en=fp32,
                                                 packer_l1_acc=l1)
            for form, kw, b in (("tb", dict(transpose_b=True), wd), ("plain", {}, wtd)):
                try:
                    got = ttnn.to_torch(ttnn.matmul(vd, b, compute_kernel_config=c, core_grid=T.CORE_GRID_MAIN,
                                                    **kw)).double()
                except Exception as e:
                    log(ev="mmdefect_fail", seed=seed, cfg=nm, form=form, err=str(e)[-300:]); continue
                d = (got - r).abs()
                far = (d > 0.03).nonzero()[:6]
                log(ev="mmdefect", seed=seed, cfg=nm, form=form, n=d.numel(), n_far=int((d > 0.03).sum()),
                    max=float(d.max()), rms=float(d.pow(2).mean().sqrt()),
                    far=[dict(at=[int(x) for x in i], got=float(got[tuple(i)]), ref=float(r[tuple(i)])) for i in far])


if "mmdefect" in ARMS:
    ARMS.remove("mmdefect")
    mmdefect()
if "probe" in ARMS:
    ARMS.remove("probe")
    try:
        probe()
    except Exception as e:
        log(ev="fail", arm="probe", err=str(e)[:300] + " ... " + str(e)[-1500:])
res = {}
for name in ARMS:
    try:
        res[name] = run(name, globals()[name])
    except Exception as e:
        log(ev="fail", arm=name, err=str(e)[:300] + " ... " + str(e)[-1500:])
if "fused" in res and "cmajor" in res:
    d = (res["cmajor"].double() - res["fused"].double()).abs()
    log(ev="ab", max_abs=float(d.max()), bitident=bool(torch.equal(res["cmajor"], res["fused"])))
log(ev="end")
