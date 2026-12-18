"""Which trimul route does ESMFold2's fold actually take? The T1 ablation (GIN_MOVE_ABL) left the fold's
digest at the base value on every arm INCLUDING "skip the matmul blocks", which means the bits never reached
a kernel the fold runs. Print the route counters after one fold instead of guessing."""
import os, sys, time
from pathlib import Path

tree = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(tree)); sys.path.insert(0, str(tree / "scripts" / "gpu_vs_tt")); sys.path.insert(0, str(tree / "perf"))

import torch
torch.set_grad_enabled(False)
import tt_baseline as B
from tt_bio.main import _resolve_sampling_steps, _detect_p300_devices, _find_ttnn_mesh_graph_descriptor
from tt_bio import trimul_tail as TT

if _detect_p300_devices() and not os.environ.get("TT_MESH_GRAPH_DESC_PATH"):
    mgd = _find_ttnn_mesh_graph_descriptor("p150_mesh_graph_descriptor.textproto")
    if mgd:
        os.environ["TT_MESH_GRAPH_DESC_PATH"] = mgd

B.SAMPLING_STEPS = _resolve_sampling_steps(None, "esmfold2-fast")
fix = tree / "perf" / "size512" / "fixtures"
one_fold = B.build_fold("esmfold2-fast", tree / ".msa_route_esmfold2-fast_512",
                        fix / "cdk2x2_512.yaml", fix / "cdk2x2_512.a3m", fast=True)[0]
one_fold()
names = [n for n in dir(TT) if n.endswith("_STATS")]
for n in sorted(names):
    print(f"{n:24s} {getattr(TT, n)}", flush=True)
for n in ("GIN_MOVE", "T2", "T2_GROW", "T2_S1K"):
    print(f"{n:24s} {getattr(TT, n, '?')}", flush=True)
try:
    import tt_bio.bmm_res as BR
    print("bmm_res stats", [f"{n}={getattr(BR, n)}" for n in dir(BR) if n.endswith("_STATS")], flush=True)
except Exception as e:
    print("bmm_res:", e, flush=True)
