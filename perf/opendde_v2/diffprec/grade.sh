#!/usr/bin/env bash
# Grade finished A/B arms on qb2: intra/inter-residue bond rms by radius against the A100 7zj4 set.
#   bash grade.sh DIR [DIR ...]     DIR: an arm's out dir (e.g. ~/conf/opendde-v2/diffprec/ab1/n); unfinished arms are skipped
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
REF=${REF:-$HOME/conf/opendde-v2/quality/work/gpu_self/pp/7zj4-assembly1}
PY=${PY:-$HOME/conf/opendde-v2/ttbio-venv/bin/python}
for d in "$@"; do
  p=$(dirname "$(find "$d" -path '*predictions/*_sample_0.cif' 2>/dev/null | head -1)" 2>/dev/null)
  [ -n "$p" ] && [ "$p" != . ] || { echo "== $d: no predictions"; continue; }
  echo "== $d"; PYTHONPATH=$HERE timeout 600 "$PY" "$HERE/site_split.py" "$REF" "$p" | grep '^predictions'
done
