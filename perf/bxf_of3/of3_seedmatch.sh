#!/usr/bin/env bash
# bxf-of3: does an S=4 fold's draw set CONTAIN the solo fold, or is it a different set of seeds?
#
# THIS LANE EXISTS TO TRY TO VOID MY OWN RESULT. The sample-independence bisect scores each config
# by the MINIMUM aligned RMSD over the four S=4 draws against the S=1 fold at seed 101, on the
# documented premise that sample k draws `seed + k` (openfold3_fold.py), so one draw must be seed
# 101 and must be bit-identical.
#
# Every config misses that by 0.75-4.6 A and the ordering across configs is erratic (two levers
# that each help are worse together; pairing with a true null is harmless). An erratic ordering is
# what you would also see if NO draw corresponds to seed 101 at all -- if the S=4 path draws
# 102-105, or shares one noise tensor -- because then "best of four" is just how lucky the closest
# of four unrelated structures was, and its magnitude means nothing. That reading would void the
# whole bisect, so it gets tested before anyone acts on the bisect.
#
# Folds solo at seeds 101..105 and S=4 at seed 101, then prints the full cross matrix. A bit-exact
# cell anywhere says which seed that draw actually is. An all-large matrix says the draws are not
# any of these seeds and the defect is real.
set -u
CHIP=$1 MODE=$2 TREE=$3; SPEC=${4:-}
WT=/home/ttuser/bxf/bxf-of3
PY=/home/ttuser/bzg/env/bin/python3
O=$WT/artifacts/bxf-of3/seedmatch/$MODE-c$CHIP${SPEC:+-}${SPEC//[^a-zA-Z0-9]/_}; mkdir -p "$O"; L=$O/lane.log
LK=/tmp/bxf-of3-chip$CHIP.lock
exec 9>"$LK"
flock -n 9 || { echo "$(date -u +%FT%TZ) REFUSED: chip $CHIP already has a lane" >> "$L"; exit 7; }
export TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bxf-of3
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
export TT_METAL_CACHE=$WT/.metal-cache-c$CHIP OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
unset OF3_ATOM_PAD_NP OF3_ATOM_BUCKET OF3_MSA_ROW_BUCKET OF3_DIFFUSION_TRACE
export TT_BIO_LEVERS="$SPEC"
if [ -n "$SPEC" ]; then
  cd "$TREE" || exit 3
  PYTHONPATH=$TREE $PY "$WT/perf/bxf_of3/lever_resolve.py" openfold3 "$MODE" "$SPEC" >> "$L" 2>&1
  rc=$?   # before any command substitution (rc_lint 1219n)
  [ $rc -ne 0 ] && { echo "$(date -u +%FT%TZ) STOP spec is not an ablation rc=$rc" >> "$L"; exit 5; }
fi
[ "$MODE" = fast ] && F=--fast || F=
aiclk() { for n in $(seq 0 31); do printf "%s=%s " "$n" "$(cat /sys/class/tenstorrent/tenstorrent\!$n/tt_aiclk 2>/dev/null || echo ?)"; done; }
echo "$(date -u +%FT%TZ) chip $CHIP (UMD) spec=${SPEC:-stock} $MODE aiclk_start $(aiclk)" >> "$L"
run() { # <tag> <seed> <samples>
  echo "$(date -u +%FT%TZ) start $1 seed=$2 samples=$3" >> "$L"
  ( cd "$TREE" && PYTHONPATH=$TREE timeout 3600 $PY $WT/perf/bxf_of3/of3_solo_fold.py --tree "$TREE" $F \
      --seed "$2" --samples "$3" --data "${DATA:-/home/ttuser/bxf/spd-data}" \
      --targets 9LLG_512 --outdir "$O/$1" ) > "$O/$1.log" 2>&1
  rc=$?   # before any command substitution (rc_lint 1219n)
  echo "$(date -u +%FT%TZ) end $1 rc=$rc" >> "$L"
  [ $rc -ne 0 ] && { echo "$(date -u +%FT%TZ) STOP $1 failed" >> "$L"; exit 6; }
}
for s in 101 102 103 104 105; do run "solo$s" "$s" 1; done
run "s4" 101 4
cd "$TREE" && PYTHONPATH=$TREE $PY - "$O" "$TREE" >> "$L" 2>&1 <<'PYEOF'
import sys, itertools
from pathlib import Path
O, TREE = Path(sys.argv[1]), sys.argv[2]
sys.path.insert(0, TREE); sys.path.insert(0, "/home/ttuser/bxf/bxf-of3/perf/bxf_of3")
from of3_cifcmp import read_cif_atoms
from tt_bio.openfold3_fold import kabsch_rmsd
solo = {s: sorted((O / ("solo%d" % s)).rglob("*.cif")) for s in (101, 102, 103, 104, 105)}
draws = sorted((O / "s4").rglob("*.cif"))
print("S=4 wrote %d structures" % len(draws))
hdr = "%-10s" % "draw" + "".join("%12s" % ("seed%d" % s) for s in solo)
print(hdr)
for i, d in enumerate(draws):
    xd, _ = read_cif_atoms(d)
    row = "%-10s" % ("draw%d" % i)
    for s, files in solo.items():
        if not files:
            row += "%12s" % "-"; continue
        xs, _ = read_cif_atoms(files[0])
        if xs.shape != xd.shape:
            row += "%12s" % "shape"; continue
        mx = float((xs - xd).norm(dim=-1).max())
        row += "%12s" % ("BIT-EXACT" if mx == 0.0 else "%.4f" % kabsch_rmsd(xs, xd))
    print(row)
best = {}
for i, d in enumerate(draws):
    xd, _ = read_cif_atoms(d)
    cand = []
    for s_, files in solo.items():
        if files:
            xs, _ = read_cif_atoms(files[0])
            if xs.shape == xd.shape:
                cand.append((float(kabsch_rmsd(xs, xd)), s_))
    if cand:
        best[i] = min(cand)
print("")
print("MATCHED SET -- each draw against the solo seed it actually is:")
for i in sorted(best):
    v, s_ = best[i]
    print("  draw%d -> seed%d  %.4f A" % (i, s_, v))
vals = [v for v, _ in best.values()]
seeds = [s_ for _, s_ in best.values()]
if vals:
    print("  n=%d  mean %.4f A  max %.4f A  spread %.4f A  seeds %s%s"
          % (len(vals), sum(vals) / len(vals), max(vals), max(vals) - min(vals), sorted(seeds),
             "" if len(set(seeds)) == len(seeds) else "  WARNING two draws matched one seed"))
print("\nsolo-vs-solo (how far apart different seeds are, the scale of 'a different draw'):")
for a, b in itertools.combinations(solo, 2):
    if solo[a] and solo[b]:
        print("  seed%d vs seed%d  %.4f A" % (a, b, kabsch_rmsd(read_cif_atoms(solo[a][0])[0],
                                                               read_cif_atoms(solo[b][0])[0])))
PYEOF
echo "$(date -u +%FT%TZ) LANE DONE" >> "$L"
