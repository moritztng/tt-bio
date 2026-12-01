#!/bin/bash
# D-wc-36: chip block error of a precision build, graded the way the card-free map graded it. Runs trunk block 24
# (wcprec golden, 116 tok) on ONE leased chip through perf/opendde_v2/pf_block_parity.py twice, the arch's normal set and
# the candidate set, and prints block z/s rel error vs float64 for both and the ratio. Card-bound: TT_VISIBLE_DEVICES
# must be your lease; run from the build's tt-bio tree with its venv active.
#   TT_VISIBLE_DEVICES=3 perf/opendde_v2/wcprec/chip_block.sh '+trimul_gin_hifi2+trimul_bres_hifi2' [golden]
# Bar (PRECISION.md, emulated on the same golden): the BH tmh2 set reads z 1.03x today; a fused HiFi2 kernel that
# keeps fp32 dest should land near that, and ratio <= 1.10x is the block bar the orchestrator set (not torch.equal).
# A chip run of today carries every bf16 activation rounding the emulation leaves out, so compare RATIOS, not levels.
set -euo pipefail
CAND=${1:?lever spec, e.g. +trimul_gin_hifi2}
GOLD=${2:-$HOME/conf/opendde-v2/wcprec/goldens/PairformerBlock__pairformer_stack_blocks_24__call0.pt}
CKPT=${CKPT:-$HOME/conf/opendde-v2/drop/opendde_v2_rc_bf16.pt}
: "${TT_VISIBLE_DEVICES:?set TT_VISIBLE_DEVICES to your leased chip}"
out=$(mktemp -d)
for arm in "" "$CAND"; do  # empty TT_BIO_LEVERS = the arch's normal set
  TT_BIO_LEVERS=$arm timeout 900 python perf/opendde_v2/pf_block_parity.py "$CKPT" "$GOLD" > "$out/$(echo "${arm:-normal}" | tr '+' '_').log" 2>&1 \
    || { echo "arm ${arm:-normal} failed, log $out"; tail -5 "$out"/*.log; exit 1; }
done
python3 - "$out" normal "$CAND" <<'PY'
import ast, sys, re
d, arms = sys.argv[1], sys.argv[2:]
err = {}
for a in arms:
    t = open(f"{d}/{a.replace('+', '_')}.log").read()
    err[a] = {k: ast.literal_eval(re.search(rf"^{k} (\{{.*\}})$", t, re.M).group(1))["rel_fro"] for k in ("s", "z")}
    print(a, "s %.3e z %.3e" % (err[a]["s"], err[a]["z"]))
n, c = err[arms[0]], err[arms[1]]
print("ratio cand/normal  z %.3fx  s %.3fx   (emulated tmh2 z 1.03x s 1.00x; bar 1.10x)" % (c["z"] / n["z"], c["s"] / n["s"]))
print("logs", d)
PY
