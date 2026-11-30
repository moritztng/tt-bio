#!/bin/bash
# af2ig_cell.sh OUT: the served af2ig path (tt-bio predict) on the kitcmp fixture, target path made absolute
o=$1; F=$PWD/perf/kitcmp/fixtures; mkdir -p $o
sed "s#file: #file: $F/#" $F/af2ig_pdl1_l80_s0.yaml > $o/af2ig_pdl1_l80_s0.yaml
python -m tt_bio.main predict $o/af2ig_pdl1_l80_s0.yaml --model af2ig --accelerator tenstorrent --out_dir $o/cli || exit 1
grep -q "Done: 1 ok" $o/../cell/harness.log 2>/dev/null; python - <<PY
import json,glob,sys
r=glob.glob("$o/cli/*/results.json"); d=json.load(open(r[0])); print(json.dumps(d)[:400])
PY
