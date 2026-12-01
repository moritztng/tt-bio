#!/usr/bin/env bash
# tt-bio on the frozen quality inputs, one process per leased chip, cases sharded round-robin. Writes upstream's
# layout, which grade.py reads. Default model mol1 at upstream defaults (20 cycles, 200 steps, 5 samples).
#   bash run_tt.sh [--reverse] [--book OWNER] [--cases CASES.json] [--model M] [--args "EXTRA"] INPUTS OUT \
#       "42 66 101 2024 8888" CHIP [CHIP ...]
# --model / --args: another model and the CLI flags its upstream recipe needs (OpenDDE v2: --model opendde-v2
# --args "--diffusion_samples 5 --checkpoint ..."). $TT_BIO names the CLI (default: tt-bio on PATH).
# Chip workers take cases by claim file, so several invocations on one host can share OUT. --reverse walks
# the case list from the end (a second host starts there; its finished .runs are copied back and skipped). --book
# --lock-wait S: wait up to S s for the card flock (default 0: give up at once).
# OWNER: a chip folds only while the box's arbiter (~/spd/feed/book.py) gives its card to OWNER, and stops when not.
# --cases: only the case ids a CASES.json lists under "paired" (an A/B subset).
# INPUTS = quality_inputs.py tree (cwd for every run, so MSA/FILE_ paths resolve). Restartable: a case+seed with
# rc=0 is skipped. AICLK of every chip at 1 Hz goes to OUT/aiclk.log for the whole run (accuracy does not depend
# on it; the record carries it anyway).
set -uo pipefail
REV=0; OWNER=; LOCK_WAIT=; SUB=; MODEL=mol1; EXTRA=; TT_BIO=${TT_BIO:-tt-bio}
while [[ ${1:-} == --* ]]; do case $1 in --reverse) REV=1; shift ;; --book) OWNER=$2; shift 2 ;; --lock-wait) LOCK_WAIT=$2; shift 2 ;; --cases) SUB=$(realpath "$2"); shift 2 ;; --model) MODEL=$2; shift 2 ;; --args) EXTRA=$2; shift 2 ;; *) echo "bad flag $1"; exit 2 ;; esac; done
IN=$(cd "${1:?inputs}" && pwd); OUT=$(mkdir -p "${2:?out}" && cd "$2" && pwd); SEEDS=${3:?seeds}; shift 3
HOLDER=${TT_BIO_LEASE_HOLDER:-worker:$MODEL-quality}; LOCK_HOST=${LOCK_HOST:-qb2}
CHIPS=("$@"); [ ${#CHIPS[@]} -gt 0 ] || { echo "no chip"; exit 2; }
( while :; do echo "$(date -u +%FT%TZ) $(cat /sys/class/tenstorrent/tenstorrent!*/tt_aiclk 2>/dev/null | tr '\n' ' ')"; sleep 1; done ) \
  >> "$OUT/aiclk.log" & CLK=$!; trap 'kill $CLK 2>/dev/null' EXIT
# case file -> recipe flags, from CASES.json via INDEX.json (default | use_msa_false | use_template_true |
# use_rna_msa_true | use_tfg_guidance_true, several joined by +)
mapfile -t JOBS < <(python3 - "$IN" "$SUB" <<'PY'
import json, sys
from pathlib import Path
idx = json.loads((Path(sys.argv[1]) / "INDEX.json").read_text())
rec = idx.get("recipes", {})
sub = {c["id"] for c in json.loads(Path(sys.argv[2]).read_text())["paired"]} if sys.argv[2] else None
for cid, f in sorted(idx["cases"].items()):
    if cid in idx.get("headline_only", ()) or (sub is not None and cid not in sub):  # GPU-only set / not in the subset
        continue
    flag = {"default": "", "use_msa_false": "--single_sequence", "use_template_true": "--use_template",
            "use_rna_msa_true": "--use_rna_msa", "use_tfg_guidance_true": "--use_tfg_guidance",
            "ligand_as_smiles": "", "ligand_as_sdf_file": ""}  # the ligand variant is in the input bytes
    print(f, " ".join(flag[r] for r in rec.get(cid, "default").split("+")))
PY
)
[ $REV = 1 ] && mapfile -t JOBS < <(printf '%s\n' "${JOBS[@]}" | tac)
gate_waiting() {  # chip: a release leg queued on its flock (flock_first.sh may carry --book OWNER SECONDS first)
  pgrep -f "flock_first[.]sh (--book [^ ]+ [0-9]+ )?$HOME/spd_${LOCK_HOST}_${LOCK_UNIT}$1[.]lock( |\$)" > /dev/null
}
in_window() { python3 ~/spd/feed/book.py active "$1" 2>/dev/null | tr " " "\n" | grep -qx "$OWNER"; }  # chip
await_window() {  # chip: a runner launched ahead of its booking waits for it WITHOUT the card flock, so the card stays
  # free for everyone until then (11-12: a runner sleeping inside the flock idled qb2 card 0 for 30 min ahead of a
  # booked verification). active may name several owners. A booking that is gone stops the runner.
  [ -n "$OWNER" ] || return 0
  until in_window "$1"; do
    python3 ~/spd/feed/book.py list 2>/dev/null | grep -q "$OWNER .*cards [0-9,]*\b$1\b" \
      || { echo "$(date -u +%FT%TZ) TT-STOP chip=$1 no booking"; return 1; }
    sleep 60
  done
}
worker() {  # chip
  local chip=$1 me=$BASHPID
  for job in "${JOBS[@]}"; do
    read -r f flags <<< "$job"; name=${f%.json}
    # one worker per case: predict resumes every unfinished seed in OUT's results.json, so workers sharing a case
    # refolded each other's seeds (11-30: 14 folds for 5 seeds on four lanes). A claim whose owner died is taken over.
    c=$OUT/.runs/$name/claim; mkdir -p "${c%/*}"
    if ! ( set -o noclobber; echo "$me" > "$c" ) 2>/dev/null; then
      kill -0 "$(cat "$c" 2>/dev/null)" 2>/dev/null && continue
      echo "$me" > "$c"
    fi
    for s in $SEEDS; do
      d=$OUT/.runs/$name/seed_$s; [ -f "$d/rc" ] && grep -q "rc=0" "$d/rc" && continue
      # the window opened before the flock was taken (await_window); once it closes this runner stops
      [ -z "$OWNER" ] || in_window "$chip" || { echo "$(date -u +%FT%TZ) TT-STOP chip=$chip window over"; return 0; }
      # release legs keep absolute priority (book.py): a gate queued on this card's flock gets it at the fold boundary
      gate_waiting "$chip" && { echo "$(date -u +%FT%TZ) TT-STOP chip=$chip gate waiting"; return 0; }
      mkdir -p "$d"
      # own process group: timeout kills only tt-bio, and an orphaned spawn worker kept card 3's lease for 7 h (11-03),
      # so every later fold on that chip exited 75. The group kill after the fold takes whatever is left.
      ( cd "$IN" && TT_VISIBLE_DEVICES=$chip TT_BIO_LEASE_CARDS=$chip TT_BIO_LEASE_HOLDER=$HOLDER \
          exec setsid timeout 5400 $TT_BIO predict "$f" --model "$MODEL" --seed "$s" \
          --out_dir "$OUT" $flags $EXTRA ) > "$d/log" 2>&1 &
      pg=$!; wait $pg; rc=$?; kill -KILL -- -$pg 2>/dev/null
      echo "rc=$rc" > "$d/rc"; echo "$(date -u +%FT%TZ) TT-DONE chip=$chip $name $s $(cat "$d/rc")"
    done
    rm -f "$c"
  done
}
# each chip worker holds the fleet's card flock for its whole run: the gate and spd take ~/spd_qb2_chip<N>.lock on
# qb2 (a p300 chip) and ~/spd_qb1_card<N>.lock on qb1, so a flock on any other name collides with them
[ "$LOCK_HOST" = qb2 ] && LOCK_UNIT=chip || LOCK_UNIT=card
W=()
for i in "${!CHIPS[@]}"; do
  ( await_window "${CHIPS[$i]}" || exit 0
    exec 9> "$HOME/spd_${LOCK_HOST}_${LOCK_UNIT}${CHIPS[$i]}.lock"
    flock -w "${LOCK_WAIT:-0}" 9 || { echo "chip ${CHIPS[$i]}: card lock held"; exit 3; }
    worker "${CHIPS[$i]}" ) & W+=($!)
done
wait "${W[@]}"  # not the AICLK sampler
echo "TT-ALL-DONE"
