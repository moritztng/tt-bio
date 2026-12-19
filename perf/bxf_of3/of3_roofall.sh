#!/usr/bin/env bash
# bxf-of3 on Galaxy .33: the WHOLE fold on the Blackhole roofline, stage by stage, not just the
# MSA module. Why: the MSA roofline (msaroof1219) named the MSA module's problem -- 37 % of it is
# transpose + permute at 9-24 % of peak bandwidth -- but the MSA module is small on the graded
# PAGE cell (35 MSA rows), so it cannot move the bar. The page cell's own two big stages are the
# sampler and the Pairformer, and at 512 tokens those run exactly the same shapes in the served
# harness as in the page one: their work is set by the token count, not by the MSA depth. So this
# prices them here, where the instrument already lives.
# Usage: of3_roofall.sh <chip> <fast|normal> <inputs-csv> [tag]
set -u
CHIP=$1
MODE=$2
IN=$3
TAG=${4:-roofall}
WT=/home/ttuser/bxf/bxf-of3
PY=/home/ttuser/bzg/env/bin/python3
GUARD=/home/ttuser/bzg/census/guard.sh
O=$WT/artifacts/bxf-of3/$TAG
mkdir -p "$O"
L=$O/c$CHIP-$MODE.log
export TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bxf-of3
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
export TT_METAL_CACHE=$WT/.metal-cache-c$CHIP PYTHONPATH=$WT
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
mkdir -p "$TT_METAL_CACHE"
F=""
[ "$MODE" = fast ] && F=--fast
cd "$WT" || exit 3
g=$(bash $GUARD 2>&1 | grep FOREIGN | grep -v "user=ttuser cwd=/home/ttuser/bxf/")
[ -n "$g" ] && { echo "$(date -u +%FT%TZ) STOP foreign: $g" >> "$L"; exit 4; }
# Law 1219v: a number is only readable beside the wheel it ran on.
echo "$(date -u +%FT%TZ) chip $CHIP $MODE in=$IN tree $(git rev-parse --short HEAD) py=$PY" >> "$L"
$PY -c "import ttnn,hashlib,os,glob;c=sorted(glob.glob(os.path.join(os.path.dirname(ttnn.__file__),'_ttnn*.so')));print('wheel',c[0].split('/')[-1] if c else 'none',hashlib.md5(open(c[0],'rb').read()).hexdigest()[:8] if c else '-')" 2>/dev/null | tail -1 >> "$L"
timeout 3600 $PY perf/bxf_of3/msa_roofline.py --tree "$WT" --data /home/ttuser/bxf/spd-data \
  $F --inputs "$IN" --out "$O/$MODE-c$CHIP.json" > "$O/$MODE-c$CHIP.out" 2>&1
rc=$?
echo "$(date -u +%FT%TZ) end rc=$rc" >> "$L"
[ $rc -eq 0 ] && touch "$O/DONE-$MODE-c$CHIP"
echo "$(date -u +%FT%TZ) ROOFALL LANE DONE $MODE c$CHIP rc=$rc" >> "$L"
