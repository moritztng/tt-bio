#!/usr/bin/env python3
"""Which of the unwired Blackhole levers OpenFold3 actually reaches.

One UNTIMED fold per mode with `tenstorrent.lever` wrapped in a counter: `calls` is how often the
guarded site was evaluated (0 = that code path never runs in this model, so a null A/B says nothing
about the lever) and `true` how often it returned True. The wrapper sits on a function a fold calls
~1e5 times, so this fold is host-bound by design. Never read its wall as a cell.

usage: reach.py <out.json> <normal|fast>
"""
import collections, json, os, sys
from pathlib import Path

TREE = Path("/home/ttuser/.coworker/wt/bxf-of3")
sys.path.insert(0, str(TREE))
sys.path.insert(0, str(TREE / "scripts" / "gpu_vs_tt"))
import tt_bio.tenstorrent as T
import tt_baseline as B
from tt_bio.main import _resolve_sampling_steps, _detect_p300_devices, _find_ttnn_mesh_graph_descriptor

CANDS = ("trimul_t1_psig ws_psilu ws_ln_resid triatt_tail_zt pair_ln_hm pair_ln dit_q128 dit_qbox "
         "dit_sdpa_rd dit_mask_chain dit_mask_mcast dit_kv_res").split()
out_path, mode = Path(sys.argv[1]), sys.argv[2]
fast = mode == "fast"

if _detect_p300_devices() and not os.environ.get("TT_MESH_GRAPH_DESC_PATH"):
    mgd = _find_ttnn_mesh_graph_descriptor("p150_mesh_graph_descriptor.textproto")
    if mgd:
        os.environ["TT_MESH_GRAPH_DESC_PATH"] = mgd
B.SAMPLING_STEPS = _resolve_sampling_steps(None, "openfold3")
# `+name` edits the mode's graded set (tenstorrent.model_levers), so the armed fold differs from the
# served one by these names only. OpenFold3 reads TT_BIO_LEVERS when its caller names no spec.
os.environ["TT_BIO_LEVERS"] = ",".join("+" + c for c in CANDS)

calls, trues = collections.Counter(), collections.Counter()
_lever = T.lever


def probe(name, *a, **k):
    r = _lever(name, *a, **k)
    if name in CANDS:
        calls[name] += 1
        trues[name] += bool(r)
    return r


T.lever = probe
fix = TREE / "perf" / "size512" / "fixtures"
one_fold, meta, state = B.build_fold("openfold3", TREE / f".msa_reach_{mode}",
                                     fix / "cdk2x2_512.yaml", fix / "cdk2x2_512.a3m",
                                     fast=fast, recycling_steps=None, write_pae=False)[:3]
armed = sorted(getattr(state.model, "_levers", ()))
fold_s, _ = one_fold()
res = {"mode": mode, "fast": fast, "instrumented_fold_s": round(fold_s, 3),
       "spec": os.environ["TT_BIO_LEVERS"], "model_levers": armed,
       "cand_in_model_levers": {c: (c in armed) for c in CANDS},
       "calls": {k: calls[k] for k in CANDS}, "true": {k: trues[k] for k in CANDS}}
print(json.dumps(res, indent=1), flush=True)
out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text(json.dumps(res, indent=1))
