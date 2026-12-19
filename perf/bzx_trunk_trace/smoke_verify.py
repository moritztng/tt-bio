#!/usr/bin/env python3
"""Bit-exactness, cross-protein & cross-size persistent trace refresh, DRAM headroom, and account_state.drop_all."""
import hashlib, json, shutil, sys
from pathlib import Path

TREE = Path("/home/ttuser/.coworker/wt/bzx-trunk-trace")
sys.path.insert(0, str(TREE))
sys.path.insert(0, str(TREE / "scripts" / "gpu_vs_tt"))
sys.path.insert(0, str(TREE / "perf" / "other512"))

import ttnn
import tt_bio.tenstorrent as T
import tt_bio.boltz2 as B2
from tt_bio import account_state
import tt_baseline as B
from tt_bio.main import _resolve_sampling_steps, _resolve_recycling_steps
from fold_ab_multi import patch_boltz2_cfg

B.SAMPLING_STEPS = _resolve_sampling_steps(None, "boltz2")
B.RECYCLING_STEPS = _resolve_recycling_steps(None, "boltz2")
patch_boltz2_cfg(diffusion_trace=True)

fixdir = TREE / "perf" / "size512" / "fixtures"
results = []

def dram_mb(dev):
    mv = ttnn.get_memory_view(dev, ttnn.BufferType.DRAM)
    return {
        "alloc_mb": round(mv.total_bytes_allocated_per_bank * mv.num_banks / (1 << 20), 1),
        "largest_free_per_bank_mb": round(mv.largest_contiguous_bytes_free_per_bank / (1 << 20), 1),
    }

def cif_sha(struct_dir):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()[:16]
            for p in sorted(Path(struct_dir).glob("*.cif"))}

def run_on_state(state, base_cfg, target, a3m, msa_dir, struct_dir, samples=1):
    B.seed_msa_cache(target, a3m, msa_dir)
    struct_dir.mkdir(parents=True, exist_ok=True)
    for p in struct_dir.glob("*"):
        shutil.rmtree(p) if p.is_dir() else p.unlink()
    jcfg = dict(base_cfg)
    jcfg["msa_dir"] = str(msa_dir)
    jcfg["struct_dir"] = str(struct_dir)
    jcfg["samples"] = samples
    state.predict_one(target, jcfg)
    return cif_sha(struct_dir)

# Load normal Boltz-2 once and test all normal cases on the SAME live model instance!
msa_root = TREE / ".msa_smoke_shared"
tgt512, a3m512 = fixdir / "cdk2x2_512.yaml", fixdir / "cdk2x2_512.a3m"
_, meta, state = B.build_fold("boltz2", msa_root, tgt512, a3m512, fast=False, trace=True)[:3]
dev = T.get_device()
dm = state.model.structure_module.score_model
base_cfg = meta["job_cfg"]
sdir = Path(meta["struct_dir"])

def check_normal(name, stem, size, samples=1, n_on=2, drop_after=True):
    tgt, a3m = fixdir / f"{stem}_{size}.yaml", fixdir / f"{stem}_{size}.a3m"
    T._B2_PERSISTENT_DIFF_TRACE = False
    B2._B2_FAST_DIFF_HOST = False
    base_cif = run_on_state(state, base_cfg, tgt, a3m, msa_root, sdir, samples=samples)
    base_dram = dram_mb(dev)

    T._B2_PERSISTENT_DIFF_TRACE = True
    B2._B2_FAST_DIFF_HOST = True
    tids, matches = [], []
    for _ in range(n_on):
        c = run_on_state(state, base_cfg, tgt, a3m, msa_root, sdir, samples=samples)
        pt = dm._persistent_trace
        tids.append(pt["tr"]["tid"] if pt is not None else None)
        matches.append(c == base_cif)
    on_dram = dram_mb(dev)
    same_tid = len(tids) >= 2 and tids[0] is not None and tids[0] == tids[1]

    after_drop_pt = None
    after_drop_dram = None
    if drop_after:
        account_state.drop_all()
        after_drop_pt = dm._persistent_trace is None
        after_drop_dram = dram_mb(dev)

    rec = {
        "case": name, "base_cif": base_cif, "matches": matches, "all_exact": all(matches),
        "tids": tids, "same_tid": same_tid, "base_dram": base_dram, "on_dram": on_dram,
        "after_drop_pt": after_drop_pt, "after_drop_dram": after_drop_dram,
    }
    results.append(rec)
    print(f"[SMOKE {name}] exact={rec['all_exact']} same_tid={same_tid} drop_ok={after_drop_pt} "
          f"dram={base_dram['alloc_mb']}->{on_dram['alloc_mb']}"
          f"{('->' + str(after_drop_dram['alloc_mb'])) if after_drop_dram else ''} MiB "
          f"free/bank={on_dram['largest_free_per_bank_mb']} MiB", flush=True)
    assert rec["all_exact"], f"CIF mismatch on {name}!"
    if drop_after:
        assert after_drop_pt, f"account_state.drop_all did not clear _persistent_trace on {name}!"

check_normal("cdk2x2_512_normal", "cdk2x2", 512, n_on=2, drop_after=True)

# Cross-protein reuse on the SAME persistent trace slot: cdk2x2_512 -> cfcb_512 -> cdk2x2_512
tgt_c, a3m_c = fixdir / "cfcb_512.yaml", fixdir / "cfcb_512.a3m"
T._B2_PERSISTENT_DIFF_TRACE = False
B2._B2_FAST_DIFF_HOST = False
c1_base = run_on_state(state, base_cfg, tgt512, a3m512, msa_root, sdir)
c2_base = run_on_state(state, base_cfg, tgt_c, a3m_c, msa_root, sdir)

T._B2_PERSISTENT_DIFF_TRACE = True
B2._B2_FAST_DIFF_HOST = True
c1_a = run_on_state(state, base_cfg, tgt512, a3m512, msa_root, sdir)
tid1 = dm._persistent_trace["tr"]["tid"] if dm._persistent_trace else None
c2_a = run_on_state(state, base_cfg, tgt_c, a3m_c, msa_root, sdir)
tid2 = dm._persistent_trace["tr"]["tid"] if dm._persistent_trace else None
c1_b = run_on_state(state, base_cfg, tgt512, a3m512, msa_root, sdir)
tid3 = dm._persistent_trace["tr"]["tid"] if dm._persistent_trace else None
xp_ok = (c1_a == c1_base) and (c2_a == c2_base) and (c1_b == c1_base)
results.append({"case": "cross_protein_512", "all_exact": xp_ok, "tids": [tid1, tid2, tid3]})
print(f"[SMOKE cross_protein_512] exact={xp_ok} tids={[tid1, tid2, tid3]}", flush=True)
assert xp_ok, f"Cross-protein mismatch: {c1_a}/{c1_base}, {c2_a}/{c2_base}, {c1_b}/{c1_base}"

# Cross-size eviction WITHOUT drop_all (verifies automatic release when shape changes!)
check_normal("cdk2x2_507_ragged", "cdk2x2", 507, n_on=2, drop_after=False)
check_normal("cdk2x2_256_normal", "cdk2x2", 256, n_on=2, drop_after=False)
check_normal("cdk2x2_768_normal", "cdk2x2", 768, n_on=2, drop_after=False)
check_normal("cdk2x2_1024_normal", "cdk2x2", 1024, n_on=2, drop_after=False)
check_normal("cdk2x2_512_samples2", "cdk2x2", 512, samples=2, n_on=2, drop_after=True)

# Fast mode 512
one_fast, meta_f, state_f = B.build_fold("boltz2", msa_root, tgt512, a3m512, fast=True, trace=True)[:3]
dm_f = state_f.model.structure_module.score_model
sdir_f = Path(meta_f["struct_dir"])
T._B2_PERSISTENT_DIFF_TRACE = False
B2._B2_FAST_DIFF_HOST = False
one_fast(); cf_base = cif_sha(sdir_f)
T._B2_PERSISTENT_DIFF_TRACE = True
B2._B2_FAST_DIFF_HOST = True
one_fast(); cf_1 = cif_sha(sdir_f); tid_f1 = dm_f._persistent_trace["tr"]["tid"] if dm_f._persistent_trace else None
one_fast(); cf_2 = cif_sha(sdir_f); tid_f2 = dm_f._persistent_trace["tr"]["tid"] if dm_f._persistent_trace else None
fast_ok = (cf_1 == cf_base) and (cf_2 == cf_base)
results.append({"case": "cdk2x2_512_fast", "all_exact": fast_ok, "tids": [tid_f1, tid_f2],
                "same_tid": tid_f1 is not None and tid_f1 == tid_f2})
print(f"[SMOKE cdk2x2_512_fast] exact={fast_ok} same_tid={tid_f1 is not None and tid_f1 == tid_f2}", flush=True)
assert fast_ok, f"Fast mode mismatch: {cf_1}/{cf_2} vs {cf_base}"
account_state.drop_all()

out_path = TREE / "perf" / "bzx_trunk_trace" / "smoke_verify.json"
out_path.write_text(json.dumps(results, indent=2, default=str))
print("ALL SMOKE CHECKS PASSED!", flush=True)
