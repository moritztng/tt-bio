"""In-fold check of the `pwa_heads` kernel: on real MSA rows, real token weights and the checkpoint's projections,
run the kernel path and the stock path on the same operands and grade both against a float64 reference.

The block bench (perf/spd_b2deep/pwa32_split.py) grades one exact shape on random data. A fold calls the module
with the depth the MSA has (ragged last row block), layer-normed rows and softmaxed pair weights, so this wraps
`PairWeightedAveraging._heads_fused` inside a normal bench.py fold. For the first CAP calls it logs, per call:
kernel and stock rel_rms / signed bias / max_abs against float64 on a row subset (first, last and spread rows; the
op is independent per row), the kernel-vs-stock difference over every row with the worst row, and the range of the
gate pre-activation.

    TT_VISIBLE_DEVICES=<chip> python perf/spd/pwa_fold_check.py <bench.py args, arm must name L=+pwa_heads>
Writes <out>/pwa_check.jsonl.
"""
import builtins, json, runpy, sys
from pathlib import Path

CAP, SUB = 16, 48
OUT = Path(sys.argv[sys.argv.index("--out") + 1]); OUT.mkdir(parents=True, exist_ok=True)
LOG = open(OUT / "pwa_check.jsonl", "a")
state = dict(n=0, inside=False)
T = torch = ttnn = orig = None


def grade(x, ref):
    d = x - ref
    s = float(ref.pow(2).mean().sqrt())
    return dict(rel_rms=float(d.pow(2).mean().sqrt()) / s, bias=float(d.mean()) / s, max_abs=float(d.abs().max()))


def checked(self, mc, ws, packed):
    if state["inside"] or state["n"] >= CAP or not T.lever("pwa_heads"):
        return orig(self, mc, ws, packed)
    state["inside"] = True
    try:
        served = T.PWA_KERNEL_STATS[0]
        out = orig(self, mc, ws, packed)
        served = T.PWA_KERNEL_STATS[0] - served
        prev, T._LEVERS = T._LEVERS, T._LEVERS - {"pwa_heads"}
        try:
            stock = orig(self, mc, ws, packed)
        finally:
            T._LEVERS = prev
        k, s = ttnn.to_torch(out).double(), ttnn.to_torch(stock).double()
        ttnn.deallocate(stock)
        m = ttnn.to_torch(mc).double()
        w = (ws if isinstance(ws, ttnn.Tensor) else ttnn.concat(list(ws), dim=0))
        wh = ttnn.to_torch(w).double().reshape(self.n_heads, m.shape[1], m.shape[1])
        if w is not ws:
            ttnn.deallocate(w)
        rows, Tn, _ = m.shape
        H, hd = self.n_heads, self.head_dim
        wm, wg, wo = (self.weights[n].t().to(torch.bfloat16).double() for n in ("proj_m.weight", "proj_g.weight", "proj_o.weight"))
        idx = sorted(set(list(range(min(SUB // 3, rows))) + list(range(max(0, rows - SUB // 3), rows))
                         + torch.linspace(0, rows - 1, SUB // 3).long().tolist()))
        ms = m[idx]
        g = ms @ wg
        o = torch.einsum("hij,rjhc->rihc", wh, (ms @ wm).reshape(len(idx), Tn, H, hd)) * torch.sigmoid(g).reshape(len(idx), Tn, H, hd)
        ref = o.reshape(len(idx), Tn, H * hd) @ wo
        per_row = (k - s).pow(2).mean((1, 2)).sqrt() / s.pow(2).mean().sqrt()
        # The element where kernel and stock differ most, against float64 of its own row: which side is wrong.
        r, t, c = (int(x) for x in torch.unravel_index((k - s).abs().argmax(), k.shape))
        mr = m[r:r + 1]
        rr = (torch.einsum("hij,rjhc->rihc", wh, (mr @ wm).reshape(1, Tn, H, hd)) * torch.sigmoid(mr @ wg).reshape(1, Tn, H, hd)
              ).reshape(1, Tn, H * hd) @ wo
        far = dict(row=r, token=t, ch=c, kernel=float(k[r, t, c]), stock=float(s[r, t, c]), ref=float(rr[0, t, c]),
                   row_kernel=grade(k[r:r + 1], rr), row_stock=grade(s[r:r + 1], rr), ref_abs_max=float(rr.abs().max()),
                   n_far=int(((k - s).abs() > 0.25 * (k - s).abs().max()).sum()))
        if not state.get("dumped") and abs(far["kernel"] - far["ref"]) > 8 * abs(far["stock"] - far["ref"]) + 0.1:
            # The kernel's row block around its worst element, for perf/spd_b2deep/pwa32_split.py data=<file>.
            blk = max(32, T.PWA_DEPTH_BUDGET_BYTES // (Tn * H * hd * 2) // 32 * 32)
            b0 = r // blk * blk
            bf = torch.bfloat16
            torch.save(dict(m=m[b0:b0 + blk].to(bf), w=wh.to(bf), wv=wm.to(bf), wg=wg.to(bf), wo=wo.to(bf),
                            far=dict(far, row_in_block=r - b0, call=state["n"])), OUT / "pwa_block.pt")
            state["dumped"] = True
        rec = dict(call=state["n"], fidelity=str(self.compute_kernel_config.math_fidelity), fp32_acc=bool(self.compute_kernel_config.fp32_dest_acc_en),
                   mm_hifi3=T.lever("pwa_mm_hifi3"), mm_bf16=T.lever("pwa_mm_bf16"), rows=rows, tokens=Tn, heads=H, head_dim=hd, kernel_served=served,
                   kernel=grade(k[idx], ref), stock=grade(s[idx], ref),
                   kernel_tail=grade(k[idx[-SUB // 3:]], ref[-SUB // 3:]), stock_tail=grade(s[idx[-SUB // 3:]], ref[-SUB // 3:]),
                   kern_vs_stock=dict(rel_rms=float((k - s).pow(2).mean().sqrt() / s.pow(2).mean().sqrt()),
                                      bias=float((k - s).mean() / s.pow(2).mean().sqrt()), max_abs=float((k - s).abs().max()),
                                      worst_row=int(per_row.argmax()), worst_row_rel=float(per_row.max()),
                                      median_row_rel=float(per_row.median())),
                   far=far, ref_rms=float(ref.pow(2).mean().sqrt()), gate_abs_max=float(g.abs().max()), gate_abs_p999=float(g.abs().flatten()[::7].quantile(0.999)),
                   m_abs_max=float(m.abs().max()), finite=bool(torch.isfinite(k).all()))
        LOG.write(json.dumps(rec) + "\n"); LOG.flush(); print("PWA_CHECK " + json.dumps(rec), flush=True)
        state["n"] += 1
        return out
    finally:
        state["inside"] = False


# bench.py puts the arm's environment in place before it imports tt_bio, so the wrap goes on when bench has
# imported tt_bio.tenstorrent, not before.
_import = builtins.__import__


def hooked(name, *a, **kw):
    global T, torch, ttnn, orig
    mod = _import(name, *a, **kw)
    t = sys.modules.get("tt_bio.tenstorrent")
    if orig is None and hasattr(t, "PairWeightedAveraging") and hasattr(t, "under_levers"):
        T, torch, ttnn = t, sys.modules["torch"], sys.modules["ttnn"]
        orig = T.PairWeightedAveraging._heads_fused
        T.PairWeightedAveraging._heads_fused = checked
        builtins.__import__ = _import
    return mod


builtins.__import__ = hooked
sys.argv = [str(Path(__file__).with_name("bench.py"))] + sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
