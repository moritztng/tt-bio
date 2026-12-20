"""Device parity probe for `rms_adaln_bcast_sep(post_rms=True)` (lever `tok_adaln_node_norm`).

The fused program must equal `rms_norm(rms_adaln_bcast_sep(x))` (unweighted), which is what the attention's
`node_norm` computes once its weight is folded into `qkvg_w`. Checked against a float64 host reference and
against the unfused two-program path, at a row count that splits rows across cores (P > 1) and one that does
not (P = 1). Prints one PROBE line per shape and exits non-zero on a miss.

Usage: python probe_post_rms.py   (TT_VISIBLE_DEVICES pinned to the leased card)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from tt_bio.main import ensure_p300_mesh_descriptor  # noqa: E402

ensure_p300_mesh_descriptor()

import torch  # noqa: E402
import ttnn  # noqa: E402

from tt_bio import rms_adaln as RA  # noqa: E402
from tt_bio import tenstorrent as T  # noqa: E402

EPS = 1e-5


def rms64(t):
    t = t.double()
    return t * torch.rsqrt(t.pow(2).mean(-1, keepdim=True) + EPS)


def rel(a, b):
    a, b = a.double(), b.double()
    return float((a - b).norm() / b.norm())


def one(dev, b, n, c, seed):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(b, n, c, generator=g) * 3.0
    gv = 1.0 + 0.5 * torch.randn(b, 1, c, generator=g)
    bv = 0.3 * torch.randn(b, 1, c, generator=g)
    xb = x.bfloat16()
    all_g = gv.expand(b, 32, c).reshape(b * 32, c).contiguous()
    all_b = bv.expand(b, 32, c).reshape(b * 32, c).contiguous()
    tt = lambda t: ttnn.from_torch(t.bfloat16(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)  # noqa: E731
    tx, tg, tb = tt(xb), tt(all_g), tt(all_b)
    if not RA.eligible_fwd_bcast_sep(tx, tg, tb):
        print(f"PROBE b={b} n={n} c={c} INELIGIBLE")
        return False
    plain = RA.rms_adaln_bcast_sep(tx, tg, tb, EPS, pre_sigmoid=True)
    two = ttnn.rms_norm(plain, epsilon=EPS)
    post = RA.rms_adaln_bcast_sep(tx, tg, tb, EPS, pre_sigmoid=True, post_rms=True)
    plain_h, two_h, post_h = (ttnn.to_torch(t).float() for t in (plain, two, post))
    # float64 reference with the bf16 rounding the real path has between the two norms
    a_ref = (rms64(xb) * gv.bfloat16().double() + bv.bfloat16().double()).bfloat16()
    ref = rms64(a_ref)
    e_post, e_two = rel(post_h, ref), rel(two_h, ref)
    e_pt = rel(post_h, two_h)
    finite = bool(torch.isfinite(post_h).all())
    e_plain = rel(plain_h, a_ref)  # the lever-off program, after the compute kernel's refactor
    ok = finite and e_plain < 1e-2 and e_post < 1e-2 and e_post <= 1.5 * e_two + 1e-3
    print(f"PROBE b={b} n={n} c={c} rows={b * n // 32} rel_post_vs_f64={e_post:.3e} rel_twoprog_vs_f64={e_two:.3e} "
          f"rel_post_vs_twoprog={e_pt:.3e} plain_vs_f64a={e_plain:.3e} finite={finite} "
          f"{'PASS' if ok else 'FAIL'}")
    for t in (tx, tg, tb, plain, two, post):
        ttnn.deallocate(t)
    return ok


def main():
    dev = T.get_device()
    oks = [one(dev, 4, 128, 768, 0), one(dev, 64, 128, 768, 1), one(dev, 128, 128, 768, 2)]
    print("PROBE_ALL", "PASS" if all(oks) else "FAIL")
    sys.exit(0 if all(oks) else 1)


if __name__ == "__main__":
    main()
