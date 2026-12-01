"""Test arm only (perf/opendde_v2): route every bf16-output ttnn.add / ttnn.add_ through an fp32 add and an SFPU typecast,
which round to nearest-even, instead of the packer's ties-away-from-zero. Pair with TT_BIO_PAIR_INPLACE=0 and
TT_BIO_TRANSITION_ADD_ROWS=0 so the pair residuals reach ttnn.add_ instead of the row-block pack kernels."""
import ttnn

STATS = [0]


def install():
    add, add_, copy = ttnn.add, ttnn.add_, ttnn.copy

    def bf16_out(a, kw):
        dt = kw.get("dtype")
        return (dt in (None, ttnn.bfloat16) and getattr(a, "dtype", None) == ttnn.bfloat16
                and "output_tensor" not in kw and isinstance(a, ttnn.Tensor))

    def rne_add(a, b, *args, **kw):
        if args or not bf16_out(a, kw) or not isinstance(b, ttnn.Tensor):
            return add(a, b, *args, **kw)
        STATS[0] += 1
        kw.pop("dtype", None)
        s = add(a, b, dtype=ttnn.float32, **kw)
        out = ttnn.typecast(s, ttnn.bfloat16)
        ttnn.deallocate(s)
        return out

    def rne_add_(a, b, *args, **kw):
        if args or kw or not bf16_out(a, {}) or not isinstance(b, ttnn.Tensor):
            return add_(a, b, *args, **kw)
        out = rne_add(a, b)
        copy(out, a)
        ttnn.deallocate(out)
        return a

    ttnn.add, ttnn.add_ = rne_add, rne_add_
