#!/bin/bash
# bxf-of3 first-sight depth A/B: U = c93b9e781 (main+msaup), P = 53c145250 (+whole-tile PWA rows).
# DIAGNOSTIC ONLY: every alignment loses the same trailing rows in both arms, so each depth is one neither tree has built.
B=/home/ttuser/bxf; T=$B/of3-trees; O=$B/artifacts/firstsight1219; H=$T/ff46eccd2
PY=/home/ttuser/bzg/env/bin/python3; mkdir -p $O
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
for cut in 48 112; do
  D=$B/spd-data-cut$cut; mkdir -p $D/msa
  for x in inputs ref build MANIFEST.tsv grade_cache.json; do [ -e $D/$x ] || ln -s $B/spd-data/$x $D/$x; done
  $PY - $B/spd-data/msa $D/msa $cut <<'PY'
import sys, pathlib
src, dst, cut = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), int(sys.argv[3])
for f in src.glob("*.a3m"):
    lines = f.read_text().splitlines(keepends=True)
    heads = [i for i, l in enumerate(lines) if l.startswith(">")]
    keep = heads[max(1, len(heads) - cut)] if len(heads) > cut + 1 else len(lines)
    (dst / f.name).write_text("".join(lines[:keep]))
PY
done
echo "$(date -u +%FT%TZ) data staged" >> $O/chain.log
run() {  # chip mode data arms...
  c=$1 m=$2 d=$3; shift 3
  TT_METAL_CACHE=$B/bxf-of3/.metal-cache-c$c bash $H/perf/bxf_of3/of3_served_cell.sh $c $m $O/$m-$(basename $d) $H $PY $d 16 "$@" \
    > $O/c$c-$m-$(basename $d).nohup 2>&1
}
for spec in "0 fast" "19 normal"; do set -- $spec
  ( run $1 $2 $B/spd-data-cut48 U1=$T/c93b9e781 P1=$T/53c145250
    run $1 $2 $B/spd-data-cut112 P2=$T/53c145250 U2=$T/c93b9e781
    echo "$(date -u +%FT%TZ) c$1 $2 FIRSTSIGHT DONE" >> $O/chain.log ) &
done
wait
