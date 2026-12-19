#!/usr/bin/env python3
"""Same-shape cross-protein refresh of the persistent diffusion trace: cdk2x2_512 -> cdk2x2_512_rev -> cdk2x2_512.

Unlike smoke_verify's cfcb case (different atom count, so a fresh capture each fold), the reversed sequence keeps
every shape, so the second fold replays the SAME trace with refreshed slots. A stale conditioning slot shows up
here as a digest mismatch against the levers-off baseline."""
import json, sys
from pathlib import Path

sys.argv = sys.argv[:1]
HERE = Path(__file__).resolve().parent
src = (HERE / "smoke_verify.py").read_text()
exec(src.split("# Load normal Boltz-2 once")[0])   # imports + helpers only

msa_root = TREE / ".msa_smoke_shared"
fx = {"fwd": (fixdir / "cdk2x2_512.yaml", fixdir / "cdk2x2_512.a3m"),
      "rev": (HERE / "cdk2x2_512_rev.yaml", HERE / "cdk2x2_512_rev.a3m")}
_, meta, state = B.build_fold("boltz2", msa_root, *fx["fwd"], fast=False, trace=True)[:3]
dm = state.model.structure_module.score_model
base_cfg, sdir = meta["job_cfg"], Path(meta["struct_dir"])
run = lambda k: run_on_state(state, base_cfg, *fx[k], msa_root, sdir)

T._B2_PERSISTENT_DIFF_TRACE = False; B2._B2_FAST_DIFF_HOST = False
base = {"fwd": run("fwd"), "rev": run("rev")}
T._B2_PERSISTENT_DIFF_TRACE = True; B2._B2_FAST_DIFF_HOST = True
seq, tids = [], []
for k in ("fwd", "rev", "fwd", "rev"):
    seq.append((k, run(k)))
    pt = dm._persistent_trace
    tids.append(str(pt["tr"]["tid"]) if pt is not None else None)
ok = all(c == base[k] for k, c in seq)
same = len(set(tids)) == 1 and tids[0] is not None
rec = {"base": base, "seq": seq, "tids": tids, "exact": ok, "same_tid": same}
(HERE / "smoke_rev.json").write_text(json.dumps(rec, indent=1, default=str))
print(f"[SMOKE rev_512] exact={ok} same_tid={same} tids={tids} base={base}", flush=True)
assert ok and same
