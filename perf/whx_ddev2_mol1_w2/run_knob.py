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


def _split_top_level(s: str, sep: str = ",") -> list[str]:
    parts, buf, depth = [], [], 0
    for ch in s:
        if ch in "([{":
            depth += 1
        elif ch in ")]}" and depth > 0:
            depth -= 1
        if ch == sep and depth == 0:
            parts.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
    if buf:
        parts.append("".join(buf))
    return parts


def _apply_mod_attrs(spec: str) -> None:
    for entry in spec.split(";"):
        entry = entry.strip()
        if not entry:
            continue
        mod_name, rest = entry.split(":", 1)
        mod = importlib.import_module(mod_name.strip())
        for assign in _split_top_level(rest, ","):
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
            elif "." in lhs:
                obj_name, attr_name = lhs.rsplit(".", 1)
                obj = mod
                for part in obj_name.split("."):
                    obj = getattr(obj, part.strip())
                setattr(obj, attr_name.strip(), val)
                print(f"[mod_attrs] {mod_name}.{lhs} = {val!r}", flush=True)
            else:
                setattr(mod, lhs, val)
                print(f"[mod_attrs] {mod_name}.{lhs} = {val!r}", flush=True)


_STATS_DUMPED = False


def _dump_stats() -> None:
    global _STATS_DUMPED
    if _STATS_DUMPED:
        return
    _STATS_DUMPED = True
    for mod_name, attr in (
        ("tt_bio.tenstorrent", "BRES_T2_FUSE_STATS"),
        ("tt_bio.tenstorrent", "BRES_T2_FUSE_SKIP"),
        ("tt_bio.bres_t2_fuse", "DECLINE_WHY"),
        ("tt_bio.triatt_ln", "STATS"),
        ("tt_bio.triatt_sdpa_tail", "STATS"),
        ("tt_bio.triatt_sdpa_tail", "DECLINE_WHY"),
        ("tt_bio.dit_mcast", "STATS_QKVG"),
        ("tt_bio.dit_mcast", "STATS_QKVG_WHY"),
        ("tt_bio.dit_mcast", "STATS_FUSED"),
        ("tt_bio.pair_swiglu_ws", "STATS"),
        ("tt_bio.opm_fused", "STATS"),
        ("tt_bio.opm_fused", "CHUNKED_STATS"),
        ("tt_bio.pwa_heads", "STATS"),
        ("tt_bio.tenstorrent", "PWA_KERNEL_STATS"),
        ("tt_bio.tenstorrent", "OPM_JOIN_PARTS_STATS"),
        ("tt_bio.trimul_tail", "T1_STATS"),
        ("tt_bio.trimul_tail", "T1_WHY"),
        ("tt_bio.trimul_tail", "T2_STATS"),
        ("tt_bio.trimul_tail", "T2PK_STATS"),
        ("tt_bio.trimul_tail", "T2PK_WHY"),
        ("tt_bio.bmm_res", "STATS"),
    ):
        try:
            mod = importlib.import_module(mod_name)
            st = getattr(mod, attr, None)
            if st is not None:
                print(f"[stats] {mod_name}.{attr} = {st}", flush=True)
        except Exception:
            pass


def main() -> None:
    import atexit
    atexit.register(_dump_stats)
    _orig_exit = os._exit

    def _exit_with_stats(code: int = 0) -> None:
        _dump_stats()
        sys.stdout.flush()
        sys.stderr.flush()
        _orig_exit(code)

    os._exit = _exit_with_stats  # type: ignore[assignment]
    spec = os.environ.get("TT_BIO_MOD_ATTRS", "")
    if spec:
        _apply_mod_attrs(spec)
    bench_py = os.path.join(os.path.dirname(__file__), "..", "spd", "bench.py")
    sys.argv = [bench_py] + sys.argv[1:]
    runpy.run_path(bench_py, run_name="__main__")


if __name__ == "__main__":
    main()
