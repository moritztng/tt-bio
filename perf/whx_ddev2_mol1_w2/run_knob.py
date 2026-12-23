#!/usr/bin/env python3
"""Run perf/spd/bench.py with optional module attribute overrides from TT_BIO_MOD_ATTRS.

Syntax:
  TT_BIO_MOD_ATTRS="tt_bio.trimul_tail:T2_XPACE=4,T2_GPACE=4;tt_bio.triatt_sdpa:KV_CHAIN[wormhole]=True"
"""
import ast
import importlib
import os
import runpy
import sys


def _parse_val(s: str):
    try:
        return ast.literal_eval(s)
    except Exception:
        return s


def _apply_mod_attrs(spec: str) -> None:
    for entry in spec.split(";"):
        entry = entry.strip()
        if not entry:
            continue
        mod_name, rest = entry.split(":", 1)
        mod = importlib.import_module(mod_name.strip())
        for assign in rest.split(","):
            assign = assign.strip()
            if not assign:
                continue
            lhs, rhs = assign.split("=", 1)
            lhs = lhs.strip()
            val = _parse_val(rhs.strip())
            if "[" in lhs and lhs.endswith("]"):
                attr, key_s = lhs[:-1].split("[", 1)
                d = getattr(mod, attr.strip())
                key = _parse_val(key_s.strip())
                d[key] = val
                print(f"[mod_attrs] {mod_name}.{attr}[{key!r}] = {val!r}", flush=True)
            else:
                setattr(mod, lhs, val)
                print(f"[mod_attrs] {mod_name}.{lhs} = {val!r}", flush=True)


def _dump_stats() -> None:
    try:
        import tt_bio.tenstorrent as _tt
        st = getattr(_tt, "BRES_T2_FUSE_STATS", None)
        if st and (st[0] or st[1]):
            print(f"[stats] BRES_T2_FUSE_STATS hits={st[0]} declines={st[1]}", flush=True)
    except Exception:
        pass


def main() -> None:
    import atexit
    atexit.register(_dump_stats)
    spec = os.environ.get("TT_BIO_MOD_ATTRS", "")
    if spec:
        _apply_mod_attrs(spec)
    bench_py = os.path.join(os.path.dirname(__file__), "..", "spd", "bench.py")
    sys.argv = [bench_py] + sys.argv[1:]
    runpy.run_path(bench_py, run_name="__main__")


if __name__ == "__main__":
    main()
