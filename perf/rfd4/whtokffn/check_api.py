#!/usr/bin/env python3
"""check_api.py FILE...: do the tt_bio symbols these harnesses call actually exist?

A card-free host cannot import `ttnn`, so a perf harness written against a remembered API only
fails once it holds a chip: `rfn-wh-tokffn`'s first cell burned a booking on
`tt_bio.rfd4.weights.load_state_dict`, `T.init()` and `T.device()`, none of which exist. This reads
the module an alias refers to and checks every `alias.name` against its top-level definitions.

Deliberately shallow: it only knows the module aliases listed below and only sees top-level names,
so it warns, it does not gate. A name it misses is a name it cannot see, never a name it invented.
"""
from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
ALIASES = {
    "TR": "tt_bio/rfd4/trunk.py",
    "T": "tt_bio/tenstorrent.py",
    "N": "tt_bio/rfd4/network.py",
    "E": "tt_bio/rfd4/engine.py",
    "_AF": "tt_bio/rfd4/attn_fused.py",
    "attn_fused": "tt_bio/rfd4/attn_fused.py",
    "rope_qkv_fused": "tt_bio/rfd4/rope_qkv_fused.py",
    "swiglu_fused": "tt_bio/rfd4/swiglu_fused.py",
    "gate_res_fused": "tt_bio/rfd4/gate_res_fused.py",
    "_RA": "tt_bio/rms_adaln.py",
    "rms_adaln": "tt_bio/rms_adaln.py",
    "mm_gate": "tt_bio/mm_gate.py",
    "mm_gres": "tt_bio/mm_gres.py",
}


def top_level(path: Path) -> set[str]:
    names: set[str] = set()
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            names.update(t.id for t in node.targets if isinstance(t, ast.Name))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names.update(a.asname or a.name.split(".")[0] for a in node.names)
    return names


def ttnn_missing(files: list[str]) -> list[str]:
    """`--ttnn`: resolve every `ttnn.a.b` chain the harnesses name against the installed ttnn.
    Run on the box (importing ttnn opens no device); a grep of tt_bio cannot do this, because
    `ttnn.ARCH` appears there once, inside a fallback branch that never runs."""
    import ttnn  # noqa: PLC0415

    bad = []
    for f in files:
        if Path(f).resolve() == Path(__file__).resolve():
            continue  # its own docstring names ttnn.ARCH on purpose
        for chain in sorted(set(re.findall(r"\bttnn((?:\.[A-Za-z_]\w*)+)", Path(f).read_text()))):
            obj = ttnn
            for part in chain.lstrip(".").split("."):
                if not hasattr(obj, part):
                    bad.append(f"{f}: ttnn{chain} does not resolve (no .{part})")
                    break
                obj = getattr(obj, part)
    return bad


def main() -> int:
    if sys.argv[1:2] == ["--ttnn"]:
        bad = ttnn_missing(sys.argv[2:])
        print("\n".join(bad) if bad else f"check_api --ttnn: {len(sys.argv) - 2} file(s) clean")
        return 1 if bad else 0
    bad = []
    for f in sys.argv[1:]:
        src = Path(f).read_text()
        for mod in sorted(set(re.findall(r"from (tt_bio[\w.]*) import", src))):
            p = ROOT / (mod.replace(".", "/") + ".py")
            if not p.exists() and not (ROOT / mod.replace(".", "/")).is_dir():
                bad.append(f"{f}: no module {mod}")
        for alias, rel in ALIASES.items():
            used = set(re.findall(rf"\b{re.escape(alias)}\.([A-Za-z_]\w*)", src))
            if not used or not re.search(rf"\b(import|as) {re.escape(alias)}\b", src):
                continue
            defined = top_level(ROOT / rel)
            bad += [f"{f}: {alias}.{n} is not top-level in {rel}" for n in sorted(used - defined)]
    print("\n".join(bad) if bad else f"check_api: {len(sys.argv) - 1} file(s) clean")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
