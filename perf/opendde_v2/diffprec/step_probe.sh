#!/usr/bin/env bash
# One fold with step_probe.py loaded before the CLI, through ab.sh (booking, card flock, AICLK log). On qb2.
#   bash step_probe.sh OUT CHIP OWNER CASE SEED [STEPS]      grade: python -I step_grade.py OUT/probe
set -euo pipefail
OUT=${1:?out}; CHIP=${2:?chip}; OWNER=${3:?owner}; CASE=${4:?case}; SEED=${5:?seed}
HERE=$(cd "$(dirname "$0")" && pwd)
CLI=$HOME/conf/opendde-v2/ttbio-venv/bin/tt-bio; PY=$(head -1 "$CLI" | sed 's/^#!//')
mkdir -p "$OUT"; W=$OUT/tt-bio-probe
printf '#!/usr/bin/env bash\nexec %s -c %q "$@"\n' "$PY" \
  "import sys; sys.path.insert(0, '$HERE'); import step_probe; from tt_bio.main import cli; sys.argv[0] = 'tt-bio'; cli()" > "$W"
chmod 700 "$W"
export TT_BIO=$W PROBE_OUT=$OUT/probe PROBE_STEPS=${6:-100,150,180,195,199}
exec bash "$HERE/ab.sh" "$OUT" "$CHIP" "$OWNER" "$CASE" "$SEED" p=none
