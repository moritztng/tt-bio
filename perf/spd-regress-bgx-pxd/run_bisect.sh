#!/usr/bin/env bash
set -euo pipefail
WT=/home/ttuser/.coworker/wt/spd-regress-bgx-pxd
OUT="$WT/perf/spd-regress-bgx-pxd"
PY=/home/ttuser/tt-bio/env/bin/python
export TT_VISIBLE_DEVICES=1
export TT_BIO_LEASE_CARDS=1
export TT_BIO_LEASE_HOLDER=worker:spd-regress-bgx-pxd

run_one() {
  local name="$1"; shift
  echo "=== [$(date -u +%FT%TZ)] START $name ==="
  timeout 900 "$PY" "$OUT/bisect_run.py" "$@" --out "$OUT/${name}.json" || echo "WARN: $name exited $?"
  echo "=== [$(date -u +%FT%TZ)] END $name ==="
}

run_one pxd_HEAD          --model pxdesign --sha HEAD --repeat 4
run_one pxd_HEAD_reck     --model pxdesign --sha HEAD --repeat 4 --levers "+dit_qkvf+dit_rec_k"
run_one pxd_HEAD_bitexact --model pxdesign --sha HEAD --repeat 4 --levers "+dit_qkvf+dit_rec_k+dit_mask_mcast+dit_kv_res+dit_qbox+dit_q128+dit_mask_chain"
run_one pxd_8c2221b4b     --model pxdesign --sha 8c2221b4b --repeat 4
run_one pxd_b828fb7c8     --model pxdesign --sha b828fb7c8 --repeat 4
run_one pxd_2fd61c730     --model pxdesign --sha 2fd61c730 --repeat 4
run_one pxd_f0d34a03d     --model pxdesign --sha f0d34a03d --repeat 4

run_one bgx_HEAD          --model boltzgen --sha HEAD --repeat 4
run_one bgx_1bcf2a085     --model boltzgen --sha 1bcf2a085 --repeat 4
run_one bgx_1bcf2a085_prev --model boltzgen --sha 1bcf2a085^ --repeat 4

echo "=== [$(date -u +%FT%TZ)] ALL DONE ==="
