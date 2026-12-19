#!/usr/bin/env python3
"""THE one copy of the lever-spec ablation check. Exits non-zero unless the spec is a pure removal.

`fast-dit_b8` reads as a NAMED SET, not as "the fast set minus dit_b8": for openfold3 it drops 29
levers and adds 38 against a 54-lever base. On 2026-12-19 three bisect lanes launched with that
spelling came back bit-identical to 16 digits -- one run wearing three names -- and the whole pass
had to be thrown out. Removal is `-dit_b8`, and `-a,-b` removes both.

Two scripts needed this check, so it lives in one file rather than in each (law 1219z: when a safe
configuration is known, make it the only configuration). A caller that cannot run this cannot run
an ablation.

Prints `RESOLVED base=N armed=M removed=[...] added=[...]` and exits 0 only when the spec removes
exactly the levers it names and adds nothing. A lever that is not in this mode's set at all is
reported as such: that is not a bug, it is a different experiment (dit_mask8 does not exist in the
normal set, base=42).

Usage: lever_resolve.py <model> <fast|normal> <spec>
"""
import os
import sys

os.environ.pop("TT_BIO_LEVERS", None)


def main():
    if len(sys.argv) != 4:
        sys.exit("usage: lever_resolve.py <model> <fast|normal> <spec>")
    model, mode, spec = sys.argv[1], sys.argv[2], sys.argv[3]
    import tt_bio.openfold3_fold as O
    import tt_bio.tenstorrent as T
    normal, fast = O.BH_MODEL_LEVERS[model]
    T._FAST_MODE = (mode == "fast")
    base = set(T.model_levers(normal, fast, spec=None))
    armed = set(T.model_levers(normal, fast, spec=spec))
    gone, added = sorted(base - armed), sorted(armed - base)
    want = sorted(p.lstrip("-") for p in spec.split(",") if p.startswith("-"))
    print("RESOLVED mode=%s base=%d armed=%d removed=%s added=%s"
          % (mode, len(base), len(armed), gone, added))
    if not want:
        sys.exit("STOP: %r removes nothing; an ablation spec is -lever (or -a,-b)" % spec)
    if added:
        sys.exit("STOP: %r ADDS %s -- that is a different set, not an ablation" % (spec, added))
    if want != gone:
        absent = [w for w in want if w not in base]
        why = (" (%s not in the %s set at all)" % (absent, mode)) if absent else ""
        sys.exit("STOP: %r asked to drop %s but dropped %s%s" % (spec, want, gone, why))


if __name__ == "__main__":
    main()
