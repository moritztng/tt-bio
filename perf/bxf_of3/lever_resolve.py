#!/usr/bin/env python3
"""THE one copy of the lever-spec ablation check. Exits non-zero unless the spec is a pure removal.

LAW 1219C (bxf-orchestrator, 2026-12-19): a single-lever ablation is spelled with a LEADING SIGN
(`-x`, `+x`), never `fast-x`. `parse_levers` really does implement the subtraction -- the minus is
an operation -- but the BASE term is the problem: a bare `fast` expands to the SHARED
`_T.FAST_LEVERS`, while every model defines its own set (`openfold3_fold.py:111`,
`opendde.py:746`, `protenix.py:89`, plus the WH_*/BH_* variants). So `fast-edm_device` means "the
shared fast set minus edm_device", not "OpenFold3's fast set minus edm_device" -- on OpenFold3
that is 29 levers out and 38 in. Only a sign-leading spec edits the model's OWN set.

On 2026-12-19 three bisect lanes launched with that spelling came back bit-identical to 16 digits
-- one run wearing three names -- and the whole pass was thrown out. The blast radius is wider
than this row: any `fast-<x>` or `normal-<x>` arm on any model with its own lever set measured a
stack swap rather than an ablation.

So this refuses TWO things, not one: a spec whose first term is a bare set name (the 1219C check,
which catches the mistake at its source and names it), and a spec whose resolved effect is not
exactly the removal it claims (the backstop, which catches anything the first check misses).

Two scripts needed this, so it lives in one file rather than one copy each -- a second copy is how
the wrong spelling comes back (law 1219z: when a safe configuration is known, make it the only
configuration).

Prints `RESOLVED mode=.. base=N armed=M removed=[...] added=[...]` and exits 0 only when the spec
removes exactly the levers it names and adds nothing. A lever that is not in this mode's set at
all is reported as such: that is not a bug, it is a different experiment (`dit_mask8` does not
exist in the normal set, base=42).

Usage: lever_resolve.py <model> <fast|normal> <spec>
"""
import os
import re
import sys

os.environ.pop("TT_BIO_LEVERS", None)

# A spec's FIRST term decides which set it edits. These name a set; anything else is a lever.
SET_TERMS = {"fast", "normal", "wh", "bh", "wh_fast", "bh_fast", "wh_normal", "bh_normal"}


def main():
    if len(sys.argv) != 4:
        sys.exit("usage: lever_resolve.py <model> <fast|normal> <spec>")
    model, mode, spec = sys.argv[1], sys.argv[2], sys.argv[3]

    # LAW 1219C, checked BEFORE the model is even imported: the mistake is in the spelling, and a
    # message that names the rule is worth more than one that reports a mismatched set downstream.
    head = spec.split(",")[0].strip()
    if head and head[0] not in "+-":
        # The BASE TERM is what precedes the first sign, not the whole first comma field:
        # in `fast-dit_b8` the base is `fast`. Splitting on commas alone misses that and hands
        # back a generic "must start with a sign" where the useful message is "that is the
        # shared set".
        base_term = re.split(r"[-+]", head)[0].strip()
        rest = head[len(base_term):].lstrip("-+").strip() or "<lever>"
        if base_term.lower() in SET_TERMS:
            sys.exit(
                "STOP (law 1219C): %r starts with the set name %r, so it edits the SHARED %s set, "
                "not %s's own -- a stack swap, not an ablation. Spell it '-%s'."
                % (spec, base_term, base_term, model, rest))
        sys.exit("STOP (law 1219C): %r must start with a sign: '-%s' removes, '+%s' adds."
                 % (spec, head, head))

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
