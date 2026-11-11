#!/usr/bin/env bash
# OpenDDE-v2 TT arm for the quality grade: perf/mol1_quality/run_tt.sh with OpenDDE-v2's upstream recipe (base checkpoint,
# 10 cycles and 200 steps by tt-bio's opendde-v2 defaults, 5 samples). Runs on the host that holds the inputs (qb2).
#   bash tt_arm.sh A|B OUT "SEEDS" CHIP [CHIP ...]
# A: the 14 opendde-v2-ref feature jobs (~/conf/opendde-v2/ref/inputs, recipe from its flags.json), graded by featpair.py
#    against the CPU goldens (seeds 0 1) and fair-gpu's A100 CIFs. B: the FoldBench cases (~/mol1-quality/inputs,
#    QUALITY-PLAN.md), graded by kq_grade.py. Extra run_tt.sh flags (--book, --reverse, --cases) go through $RUN_FLAGS.
set -euo pipefail
TIER=${1:?A|B}; OUT=${2:?out}; SEEDS=${3:?seeds}; shift 3
K=$HOME/conf/opendde-v2
HERE=$(cd "$(dirname "$0")" && pwd)
export TT_BIO=${TT_BIO:-$K/ttbio-venv/bin/tt-bio} TT_BIO_LEASE_HOLDER=${TT_BIO_LEASE_HOLDER:-worker:opendde-v2-quality}
umask 077; mkdir -p "$OUT"; git -C "$K/tt-bio" rev-parse HEAD > "$OUT/code_sha"
if [ "$TIER" = A ]; then
  IN=$K/quality/tierA; mkdir -p "$IN"
  python3 - "$K/ref/inputs" "$IN" <<'PY'
import json, shutil, sys
from pathlib import Path
src, dst = Path(sys.argv[1]), Path(sys.argv[2])
rec = {"use_msa": {False: "use_msa_false"}, "use_template": {True: "use_template_true"},
       "use_rna_msa": {True: "use_rna_msa_true"}, "use_tfg_guidance": {True: "use_tfg_guidance_true"}}
idx = {"cases": {}, "recipes": {}}
for f, flags in json.loads((src / "flags.json").read_text()).items():
    shutil.copy(src / f"{f}.json", dst / f"{f}.json")
    idx["cases"][f] = f"{f}.json"
    flags = {"use_msa": False, **flags}  # opendde-v2-ref's harness default (kref.job_and_flags)
    hits = [rec[k][v] for k, v in flags.items() if v in rec.get(k, {})]
    if hits:
        idx["recipes"][f] = "+".join(hits)
(dst / "INDEX.json").write_text(json.dumps(idx, indent=1))
PY
else
  IN=$HOME/mol1-quality/inputs
fi
exec bash "$HERE/../../mol1_quality/run_tt.sh" ${RUN_FLAGS:-} --model opendde-v2 \
  --args "--diffusion_samples 5 --checkpoint $K/drop/opendde_v2_rc_bf16.pt" "$IN" "$OUT" "$SEEDS" "$@"
