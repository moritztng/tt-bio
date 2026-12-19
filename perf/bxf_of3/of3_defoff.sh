#!/usr/bin/env bash
# bxf-of3 on Galaxy .33: the default-OFF proof a merge owes (orchestrator 1219 08:0xZ). Land head vs
# origin/main, NOTHING armed (no TT_BIO_LEVERS, no OF3_ATOM_*), same seed, same mode, width 1, one
# chip, one box, legs main/land/land/main. Each leg writes its CIFs; coordinate digests must be
# identical across trees, or the stack is not default-off and is graded as a shipping change.
# Usage: of3_defoff.sh <chip> <fast|normal> <main tree> <land tree> <targets...>
set -u
CHIP=$1 MODE=$2 MAIN=$3 LAND=$4; shift 4
WT=/home/ttuser/bxf/bxf-of3
PY=/home/ttuser/bzg/env/bin/python3
[ -f "$WT/perf/bxf_of3/of3_solo_fold.py" ] || { echo "REFUSED: $WT/perf/bxf_of3/of3_solo_fold.py is not on this host"; exit 2; }
O=$WT/artifacts/bxf-of3/defoff/$MODE-c$CHIP
mkdir -p "$O"
export TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bxf-of3
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
export TT_METAL_CACHE=$WT/.metal-cache-c$CHIP OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
unset TT_BIO_LEVERS OF3_ATOM_PAD_NP OF3_ATOM_BUCKET OF3_MSA_ROW_BUCKET TT_BIO_MSA_CHUNK_SIZE OF3_DIFFUSION_TRACE
[ "$MODE" = fast ] && F=--fast || F=
L=$O/lane.log
echo "$(date -u +%FT%TZ) chip $CHIP $MODE main=$(git -C $MAIN rev-parse --short HEAD) land=$(git -C $LAND rev-parse --short HEAD) targets=$*" >> "$L"
for leg in m1 l1 l2 m2; do
  case $leg in m*) T=$MAIN;; *) T=$LAND;; esac
  echo "$(date -u +%FT%TZ) start $leg tree=$T" >> "$L"
  ( cd "$T" && PYTHONPATH=$T timeout 3600 $PY $WT/perf/bxf_of3/of3_solo_fold.py --tree "$T" $F --seed 101 --data "${DATA:-/home/ttuser/bxf/spd-data}" \
      --targets "$@" --outdir "$O/$leg" ) > "$O/$leg.log" 2>&1
  rc=$?   # captured BEFORE any command substitution: $(date) resets $? (rc_lint law 1219n)
  echo "$(date -u +%FT%TZ) end $leg rc=$rc" >> "$L"
  [ $rc -ne 0 ] && { echo "$(date -u +%FT%TZ) STOP $leg failed, see $O/$leg.log" >> "$L"; exit 6; }
done
# coordinate digest per leg per target: sha256 over the ATOM/HETATM records with the column layout kept
for leg in m1 l1 l2 m2; do for t in "$@"; do
  c=$(ls $O/$leg/$t/out/*/*.cif $O/$leg/$t/out/*.cif 2>/dev/null | head -1)
  [ -n "$c" ] && echo "DIGEST $leg $t $(grep -E "^(ATOM|HETATM)" "$c" | sha256sum | cut -c1-16) $(grep -cE "^(ATOM|HETATM)" "$c")" >> "$L" \
             || echo "DIGEST $leg $t MISSING" >> "$L"
done; done
echo "$(date -u +%FT%TZ) LANE DONE" >> "$L"
