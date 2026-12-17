"""trimul_t2_gin vs main: full TriangleMultiplication output byte-equality and module time, Blackhole.

Usage: probe_gin.py [--sizes 256,384,512,768,1024] [--batch 1,2] [--time] [--reps 50]
Each case folds the same z through the module twice (main lever set, then + trimul_t2_gin) and prints torch.equal,
the served count, and the max abs difference. --time adds an interleaved ABBA module timing at S=512 with the AICLK
sampled before and after each leg."""
import argparse
import time

import torch
import ttnn
from tt_bio import boltz2, tenstorrent as TT, trimul_tail as T


def aiclk():
    try:
        from perf.bzg_kl_trimul.roofline_probe import clk
        return clk()
    except Exception:
        return None


def module(dev, C, seed=17):
    torch.manual_seed(seed)
    r = lambda *s, sc=0.08: (torch.randn(*s) * sc).to(torch.bfloat16)  # noqa: E731
    w = {"norm_in.weight": (1 + r(C, sc=0.2)).to(torch.bfloat16), "norm_in.bias": r(C, sc=0.15),
         "p_in.weight": r(2 * C, C), "g_in.weight": r(2 * C, C),
         "norm_out.weight": (1 + r(C, sc=0.2)).to(torch.bfloat16), "norm_out.bias": r(C, sc=0.15),
         "p_out.weight": r(C, C), "g_out.weight": r(C, C)}
    ckc = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi3,
                                                 math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=False)
    return TT.TriangleMultiplication(False, w, ckc, gated_move=True)


def counters():
    return (list(T.T1_STATS), list(T.T2_STATS), dict(T.T1_WHY), {k: v for k, v in T.REJECTS.items()},
            list(TT.TRIMUL_GOUT_STATS))


def run(mod, dev, z_t, m_d, levers, verbose=False):
    c0 = counters()
    with TT.lever_scope(levers):
        z = ttnn.from_torch(z_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        out = mod(z, m_d, add_to_input=True)
        h = ttnn.to_torch(out)
        ttnn.deallocate(out)
    if verbose:
        c1 = counters()
        print("   T1", [b - a for a, b in zip(c0[0], c1[0])], "T2", [b - a for a, b in zip(c0[1], c1[1])],
              "gout", [b - a for a, b in zip(c0[4], c1[4])],
              "why", {k: v - c0[2].get(k, 0) for k, v in c1[2].items() if v != c0[2].get(k, 0)},
              "rej", {k: v - c0[3].get(k, 0) for k, v in c1[3].items() if v != c0[3].get(k, 0)}, flush=True)
    return h


PHASE = {}


def wrap_phases(dev):
    """Synchronised wall time of every T1 and T2 call (attribution only, never the A/B number)."""
    for name in ("fused_in_ln", "fused_tail_ln"):
        fn = getattr(T, name)

        def timed(*args, _fn=fn, _name=name, **kw):
            ttnn.synchronize_device(dev)
            t0 = time.perf_counter()
            out = _fn(*args, **kw)
            ttnn.synchronize_device(dev)
            PHASE.setdefault(_name, []).append((time.perf_counter() - t0) * 1e3)
            return out
        setattr(T, name, timed)


def phase_legs(mod, dev, z, m_d, base, gin, reps):
    for arm in "ABBA":
        with TT.lever_scope(base if arm == "A" else gin):
            for _ in range(3):
                mod(z, m_d, add_to_input=True)
            PHASE.clear()
            for _ in range(reps):
                mod(z, m_d, add_to_input=True)
            med = {k: sorted(v)[len(v) // 2] for k, v in PHASE.items()}
            print(f"  phase {arm} " + " ".join(f"{k}={v:.4f}ms(n={len(PHASE[k])})" for k, v in med.items())
                  + f" aiclk {aiclk()}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", default="256,384,512,768,1024")
    ap.add_argument("--batch", default="1,2")
    ap.add_argument("--time", action="store_true")
    ap.add_argument("--reps", type=int, default=50)
    ap.add_argument("--form", type=int, default=1)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--phase", action="store_true")
    a = ap.parse_args()
    T.T2_GIN_FORM = a.form
    dev = TT.get_device()
    C = 128
    base = set(boltz2.BH_LEVERS_NORMAL)
    gin = base | {"trimul_t2_gin"}
    mod = module(dev, C)
    ok = True
    for B in (int(b) for b in a.batch.split(",")):
        for S in (int(s) for s in a.sizes.split(",")):
            torch.manual_seed(1000 + S + B)
            z_t = (torch.randn(B, S, S, C) * 1.5 - 0.3).to(torch.bfloat16)
            m_t = (torch.rand(B, S, S) > 0.05).to(torch.bfloat16)
            m_d = ttnn.from_torch(m_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
            h0 = run(mod, dev, z_t, m_d, base, a.verbose)
            s0 = T.T2_GIN_STATS[0]
            h1 = run(mod, dev, z_t, m_d, gin, a.verbose)
            served = T.T2_GIN_STATS[0] - s0
            eq = torch.equal(h0, h1)
            d = (h0.double() - h1.double()).abs()
            nd = int((h0 != h1).sum())
            print(f"B={B} S={S:4d} served={served} equal={eq} ndiff={nd} maxabs={float(d.max()):.3e} "
                  f"finite={bool(torch.isfinite(h1).all())} rejects={ {k: v for k, v in T.REJECTS.items() if 'gin' in k[0]} }",
                  flush=True)
            ok &= eq and served >= (1 if S >= T.MIN_N else 0)
            ttnn.deallocate(m_d)
    print("BITEXACT_ALL", ok, flush=True)
    if a.time:
        S, B = 512, 1
        z_t = (torch.randn(B, S, S, C) * 1.5 - 0.3).to(torch.bfloat16)
        m_d = ttnn.from_torch(torch.ones(B, S, S, dtype=torch.bfloat16), dtype=ttnn.bfloat16,
                              layout=ttnn.TILE_LAYOUT, device=dev)
        z = ttnn.from_torch(z_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)

        def leg(levers):
            with TT.lever_scope(levers):
                for _ in range(5):
                    mod(z, m_d, add_to_input=True)
                ttnn.synchronize_device(dev)
                c0 = aiclk()
                t0 = time.perf_counter()
                for _ in range(a.reps):
                    mod(z, m_d, add_to_input=True)
                ttnn.synchronize_device(dev)
                return (time.perf_counter() - t0) * 1e3 / a.reps, c0, aiclk()

        if a.phase:
            wrap_phases(dev)
            phase_legs(mod, dev, z, m_d, base, gin, 20)
            return
        res = {"A": [], "B": []}
        for arm in "ABBAABBA":
            dt, c0, c1 = leg(base if arm == "A" else gin)
            res[arm].append(dt)
            print(f"  time {arm} {dt:.4f} ms/call  aiclk {c0}->{c1}", flush=True)
        ma, mb = sorted(res["A"])[2], sorted(res["B"])[2]
        print(f"TIME S=512 main {ma:.4f} gin {mb:.4f} delta {mb - ma:+.4f} ms/call (median of 4)", flush=True)


if __name__ == "__main__":
    main()
