#!/usr/bin/env python3
"""Why does a changed same-shape input recapture the persistent diffusion trace? Logs each fold's pkey, the
fields that differ from the held trace's key, and the stack of every _release_persistent_trace call.
Sequence: cdk2x2_512 full MSA, then the 16-row MSA, then full again (levers on)."""
import sys, traceback
from pathlib import Path
HERE = Path(__file__).resolve().parent
exec((HERE / "smoke_verify.py").read_text().split("# Load normal Boltz-2 once")[0])
DM = T.DiffusionModule
_key0, _rel0 = DM._persistent_trace_key, DM._release_persistent_trace
def _key(self, *a, **k):
    key = _key0(self, *a, **k)
    pt = getattr(self, "_persistent_trace", None)
    if pt is None:
        print(f"[diag] pkey: no held trace", flush=True)
    else:
        diff = [i for i, (x, y) in enumerate(zip(pt["key"], key)) if x != y]
        print(f"[diag] pkey diff idx={diff} " + "; ".join(f"{i}: {pt['key'][i]!r} -> {key[i]!r}" for i in diff), flush=True)
    return key
def _rel(self, *a, **k):
    if getattr(self, "_persistent_trace", None) is not None:
        print("[diag] release from:\n" + "".join(traceback.format_stack(limit=8)[:-1]), flush=True)
    return _rel0(self, *a, **k)
DM._persistent_trace_key, DM._release_persistent_trace = _key, _rel
msa_root = TREE / ".msa_smoke_shared"
tgt, full, shallow = fixdir / "cdk2x2_512.yaml", fixdir / "cdk2x2_512.a3m", HERE / "cdk2x2_512_shallow.a3m"
_, meta, state = B.build_fold("boltz2", msa_root, tgt, full, fast=False, trace=True)[:3]
base_cfg, sdir = meta["job_cfg"], Path(meta["struct_dir"])
T._B2_PERSISTENT_DIFF_TRACE = True; B2._B2_FAST_DIFF_HOST = True
for name, a3m in (("full", full), ("full", full), ("shallow", shallow), ("full", full)):
    print(f"[diag] === fold {name} pcgen={T._PROGRAM_CACHE_GEN[0]}", flush=True)
    print(f"[diag] {name} cif={run_on_state(state, base_cfg, tgt, a3m, msa_root, sdir)}", flush=True)
