#!/usr/bin/env bash
# bxf-of3 on Galaxy .33: are DIFFUSION SAMPLES independent of each other?
# The member axis failed this test badly (a B=6 batched fold was 5.44 A from the solo fold), and the
# 4-sample serving lever rides the OTHER axis, so it owes the same proof before anyone arms it.
# Sample k draws seed+k (openfold3_fold.py `seed + k`), so sample 0 of an S-sample fold must be
# BIT-IDENTICAL to a 1-sample fold at the same seed. Compared as a SET of coordinate digests, so a
# confidence-ranked output order cannot fake a pass or a fail.
# Legs a1/b1/b2/a2 with a=S1, b=S<S>; same chip, same tree, same box, nothing armed.
# Usage: of3_sampindep.sh <chip> <fast|normal> <S> <tree> <targets...>
set -u
CHIP=$1 MODE=$2 S=$3 TREE=$4; shift 4
WT=/home/ttuser/bxf/bxf-of3
PY=/home/ttuser/bzg/env/bin/python3
[ -f "$WT/perf/bxf_of3/of3_solo_fold.py" ] || { echo "REFUSED: harness not on this host"; exit 2; }
O=$WT/artifacts/bxf-of3/sampindep/$MODE-c$CHIP${LEVERS:+-}${LEVERS//[^a-zA-Z0-9]/_}
mkdir -p "$O"
# THE LOCK BELONGS TO THE CHIP, not to whatever launched this. A guard that probes "is it already
# running?" over a network round trip and then launches is racing by construction, and on 2026-12-19
# it started two copies per chip twice in a row -- both folding on one card and appending to one
# lane.log. Locking the resource is immune to that whatever double-invokes it.
# Durable: serialise on the thing that cannot be shared (the card), never on the launcher.
LK=/tmp/bxf-of3-chip$CHIP.lock
exec 9>"$LK"
flock -n 9 || { echo "$(date -u +%FT%TZ) REFUSED: chip $CHIP already has a lane (lock $LK)" >> "$O/lane.log"; exit 7; }
export TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bxf-of3
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
export TT_METAL_CACHE=$WT/.metal-cache-c$CHIP OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
unset OF3_ATOM_PAD_NP OF3_ATOM_BUCKET OF3_MSA_ROW_BUCKET OF3_DIFFUSION_TRACE
# LEVERS="" is the stock set. LEVERS="fast-dit_b8" ABLATES one lever, which is how this lane
# bisects the fast set: if dropping lever X collapses the S=1 vs S=4 gap, X is the one that
# cannot take a width > 1 in the rollout.
export TT_BIO_LEVERS="${LEVERS:-}"
[ "$MODE" = fast ] && F=--fast || F=
L=$O/lane.log

# A LEVER SPEC THAT DOES NOT RESOLVE IS NOT A NULL, IT IS A DIFFERENT EXPERIMENT (law 1219y).
# `fast-dit_b8` reads as a NAMED SET, not as "the fast set minus dit_b8": it drops 29 levers and
# adds 38. Three lanes launched with that spelling came back bit-identical to 16 digits because
# they were one run wearing three names. Removal is `-dit_b8`. This refuses anything whose
# resolved set does not differ from the base in exactly the way the spec claims.
if [ -n "${LEVERS:-}" ]; then
  cd "$TREE" || exit 3
  PYTHONPATH=$TREE $PY - "$MODE" "$LEVERS" >> "$L" 2>&1 <<"PYEOF"
import os, sys
os.environ.pop("TT_BIO_LEVERS", None)
import tt_bio.openfold3_fold as O, tt_bio.tenstorrent as T
mode, spec = sys.argv[1], sys.argv[2]
normal, fast = O.BH_MODEL_LEVERS["openfold3"]
T._FAST_MODE = (mode == "fast")
base = set(T.model_levers(normal, fast, spec=None))
armed = set(T.model_levers(normal, fast, spec=spec))
gone, added = sorted(base - armed), sorted(armed - base)
want = [p.lstrip("-") for p in spec.split(",") if p.startswith("-")]
print("RESOLVED base=%d armed=%d removed=%s added=%s" % (len(base), len(armed), gone, added))
if not want:
    sys.exit("STOP: %r removes nothing; an ablation spec is -lever" % spec)
if added:
    sys.exit("STOP: %r ADDS %s -- that is a different set, not an ablation" % (spec, added))
if sorted(want) != gone:
    sys.exit("STOP: %r asked to drop %s but dropped %s" % (spec, sorted(want), gone))
PYEOF
  rc=$?
  [ $rc -ne 0 ] && { echo "$(date -u +%FT%TZ) STOP spec does not resolve as an ablation rc=$rc" >> "$L"; exit 5; }
fi
echo "$(date -u +%FT%TZ) chip $CHIP $MODE S=1 vs $S tree=$(git -C $TREE rev-parse --short HEAD) targets=$*" >> "$L"
for leg in a1 b1 b2 a2; do
  case $leg in a*) N=1;; *) N=$S;; esac
  echo "$(date -u +%FT%TZ) start $leg samples=$N" >> "$L"
  ( cd "$TREE" && PYTHONPATH=$TREE timeout 3600 $PY $WT/perf/bxf_of3/of3_solo_fold.py --tree "$TREE" $F \
      --seed 101 --samples $N --data "${DATA:-/home/ttuser/bxf/spd-data}" \
      --targets "$@" --outdir "$O/$leg" ) > "$O/$leg.log" 2>&1
  rc=$?   # before any command substitution (rc_lint 1219n)
  echo "$(date -u +%FT%TZ) end $leg rc=$rc samples=$N" >> "$L"
  [ $rc -ne 0 ] && { echo "$(date -u +%FT%TZ) STOP $leg failed" >> "$L"; exit 6; }
done
for leg in a1 b1 b2 a2; do for t in "$@"; do
  for c in $(ls $O/$leg/$t/out/*/*.cif $O/$leg/$t/out/*.cif 2>/dev/null); do
    echo "DIGEST $leg $t $(grep -E "^(ATOM|HETATM)" "$c" | sha256sum | cut -c1-16) $(basename $c)" >> "$L"
  done
done; done
echo "$(date -u +%FT%TZ) LANE DONE" >> "$L"
