#!/usr/bin/env bash
# bxf-of3 on Galaxy .33: WHICH fast lever cannot take a width on the MEMBER axis?
#
# The sample axis (of3_sampindep.sh) answered first: stock fast is 4.22 A from the width-1 fold on
# 9LLG_512, `-edm_device` brings it to 0.75 A and `-dit_mask8` to 0.98 A, both replicated on two
# chips, and removing BOTH puts it back to 4.45 A. This runs the same ablations against the other
# width axis -- B=6 members -- because a lever that explains both axes is the result and a lever
# that explains one is a partial (bxf-orchestrator, 2026-12-19T08:4xZ, which lifted the B>1 hold
# for this test only: B>1 stays banned for every timing cell, composite and merge proposal).
#
# The reference is ALWAYS the width-1 solo fold of the same target, seed, chip, tree and box --
# never another batched arm.
#
# Usage: of3_memberbisect.sh <chip> <fast|normal> <tree> [spec]   (spec "" = stock)
set -u
CHIP=$1 MODE=$2 TREE=$3; SPEC=${4:-}
WT=/home/ttuser/bxf/bxf-of3
PY=/home/ttuser/bzg/env/bin/python3
[ -f "$WT/perf/bxf_of3/batch_indep.py" ] || { echo "REFUSED: harness not on this host"; exit 2; }
O=$WT/artifacts/bxf-of3/memberbis/$MODE-c$CHIP${SPEC:+-}${SPEC//[^a-zA-Z0-9]/_}
mkdir -p "$O"; L=$O/lane.log
# The lock belongs to the CHIP, not to whatever launched this -- a guard that probes over a network
# round trip and then launches is racing by construction.
LK=/tmp/bxf-of3-chip$CHIP.lock
exec 9>"$LK"
flock -n 9 || { echo "$(date -u +%FT%TZ) REFUSED: chip $CHIP already has a lane" >> "$L"; exit 7; }
export TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bxf-of3
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
export TT_METAL_CACHE=$WT/.metal-cache-c$CHIP OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
unset OF3_ATOM_PAD_NP OF3_ATOM_BUCKET OF3_MSA_ROW_BUCKET OF3_DIFFUSION_TRACE
export TT_BIO_LEVERS="$SPEC"
[ "$MODE" = fast ] && F=--fast || F=
# Law 1219A: a power cap in firmware RAM dies with its host, so read this chip's own tdp_limit
# rather than assuming the campaign's. A cell labelled 160 W that ran at 130 W is a fabricated
# number. Accuracy legs are not priced on it, but the label has to be true.
# Law 1219A: read this chip's OWN cap and clock rather than assuming the campaign's. The cap is
# firmware RAM read by NODE, and the measured UMD->node map lives in chipcap.sh.
. "$WT/perf/bxf_of3/chipcap.sh"
echo "$(date -u +%FT%TZ) chip $CHIP (UMD) $(of3_chip_label "$CHIP")" >> "$L"
if [ -n "$SPEC" ]; then
  cd "$TREE" || exit 3
  PYTHONPATH=$TREE $PY "$WT/perf/bxf_of3/lever_resolve.py" openfold3 "$MODE" "$SPEC" >> "$L" 2>&1
  rc=$?   # before any command substitution (rc_lint 1219n)
  [ $rc -ne 0 ] && { echo "$(date -u +%FT%TZ) STOP spec is not an ablation rc=$rc" >> "$L"; exit 5; }
fi
echo "$(date -u +%FT%TZ) start $MODE spec='${SPEC:-stock}' tree=$(git -C $TREE rev-parse --short HEAD)" >> "$L"
( cd "$TREE" && PYTHONPATH=$TREE timeout 7200 $PY $WT/perf/bxf_of3/batch_indep.py --tree "$TREE" \
    --data "${DATA:-/home/ttuser/bxf/spd-data}" --x 9LLG_512 \
    --mates1 9DBP_512,9HL2_512,28VJ_512,9LV4_512,9PCQ_512 \
    --mates2 9TH6_512,9TY2_512,9W3L_512,9W89_512,28VJ_512 \
    --unbucketed 9HL2_256 $F --out "$O/arms.json" ) > "$O/run.log" 2>&1
rc=$?
echo "$(date -u +%FT%TZ) end rc=$rc $(of3_chip_label "$CHIP")" >> "$L"
[ $rc -ne 0 ] && { echo "$(date -u +%FT%TZ) STOP lane failed" >> "$L"; exit 6; }
$PY - "$O/arms.json" >> "$L" 2>&1 <<'PYEOF'
import json, sys
d = json.load(open(sys.argv[1]))
print("VERDICT %s  batch1_vs_batch2=%s" % (d.get("verdict"), d.get("batch1_vs_batch2")))
for k, e in sorted(d.get("arms", {}).items()):
    print("  %-10s %-10s aligned=%s A  max_dev=%s A"
          % (k, e.get("verdict"), e.get("aligned_rmsd_A"), e.get("max_dev_A")))
PYEOF
echo "$(date -u +%FT%TZ) LANE DONE" >> "$L"
