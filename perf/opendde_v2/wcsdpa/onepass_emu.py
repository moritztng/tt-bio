#!/usr/bin/env python3
"""Card-free numerics preview of a one-pass softmax against the kernel's own exponential, float64 as the reference.

The fused SDPA's exponential is Schraudolph's (ckernel_sfpu_exp.h, FAST_APPROX): i = A x + (B - C) as an int16,
shifted into the float's exponent and top mantissa bits, a negative i packed as 0 by the packer's ReLU. Its error
is periodic in x with period ln 2, so exp(x - shift) for any shift is the same approximant at another phase. This
emulates it and compares, on scores with the census's statistics, a softmax taken against the row max (today) and
against an upper bound s of it (one pass), each to the float64 softmax. Rounding of the int16 conversion is taken
as nearest; that moves a term by under one mantissa step (0.27 %) either way.

    python3 perf/opendde_v2/wcsdpa/onepass_emu.py
"""
import numpy as np

A, BC = 256.0 / np.log(2.0), 32500.818359375


def exp_k(x):
    i = np.minimum(np.rint(A * x + BC), 32767.0)
    return np.where(i < 0, 0.0, np.ldexp(1.0 + np.mod(i, 256.0) / 256.0, (np.floor(i / 256.0) - 127).astype(int)))


def main():
    rng = np.random.default_rng(0)
    x = np.linspace(-80, 0.7, 200001)
    rel = exp_k(x) / np.exp(x) - 1
    print(f"exp alone on [-80, 0.7]: rel error {rel.min():+.4f} .. {rel.max():+.4f}, rms {np.sqrt((rel ** 2).mean()):.4f}; "
          f"exp_k(0.72) {exp_k(np.array(0.72)):.4f}, exp_k(5) {exp_k(np.array(5.0)):.4f} (saturated)")
    for K, spread, s_hi in ((256, 4.0, 26.0), (1024, 4.0, 26.0), (1024, 8.0, 31.9)):
        a = rng.normal(0.0, spread, (4096, K)) + rng.uniform(-10, 25, (4096, 1))        # rows with maxima all over
        m = a.max(-1, keepdims=True)
        ref = np.exp(a - m); ref /= ref.sum(-1, keepdims=True)
        out = {}
        for name, shift in (("row max", m), ("bound s", m + rng.uniform(0.0, 2 * s_hi, m.shape))):
            p = exp_k(a - shift)
            assert (a - shift).max() <= 0 and p.sum(-1).min() > 0
            p /= p.sum(-1, keepdims=True)
            out[name] = np.sqrt(((p - ref) ** 2).sum() / (ref ** 2).sum())
        print(f"K {K} score sd {spread} overshoot up to {2 * s_hi:.0f}: rel_rms vs float64 softmax, row max "
              f"{out['row max']:.3e}, bound {out['bound s']:.3e} ({out['bound s'] / out['row max']:.2f}x)")


if __name__ == "__main__":
    main()
