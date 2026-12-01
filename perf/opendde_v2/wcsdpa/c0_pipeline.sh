#!/bin/bash
# opendde-v2-wc-sdpa: run module A/B (Step 1) and immediately follow with 1024 stream fold ABBA (Step 2)
# for the fastest passing arm inside a single booked Card 0 window (avoids losing the window between reads).
# usage: c0_pipeline.sh CARD SHA WIN TAG [ab.py extra args...]
set -u
C=$1; SHA=$2; WIN=$3; TAG=$4; shift 4
K=/home/ttuser/conf/opendde-v2
W=$K/wc-sdpa
T=$W/tree-$SHA
PY=$K/ttbio-venv/bin/python
CK=$K/drop/opendde_v2_rc_bf16.pt
OWNER=opendde-v2-wc-sdpa-fold1024-c$C
BOOK="python3 $HOME/spd/feed/book.py"
NOTE="wc-sdpa tri-att SDPA $TAG modAB+fold1024 ABBA, one chip"

OUT_AB=$W/ab-$SHA-$TAG-c$C
LOG=$W/pipeline-$SHA-$TAG-c$C.log
export TT_BIO_OPENDDE_V2_CONFORMERS=$K/fair/ccd_table.npz
umask 077
[ -d "$T" ] || { echo "no tree $SHA" >> "$LOG"; exit 2; }
mkdir -p "$OUT_AB"
exec >> "$LOG" 2>&1
say(){ echo "$(date -u +%FT%TZ) $*"; }

cleanup(){ $BOOK rm "$OWNER" >/dev/null 2>&1 || true; }
trap cleanup EXIT

say "wait pid $$ card $C sha $SHA win $WIN tag $TAG ab_args $*"
L=$(ls /home/ttuser/spd_qb*_chip$C.lock 2>/dev/null | head -1)
if [ -n "$L" ]; then
  exec 9> "$(readlink -f "$L")"
fi

while :; do
  [ -e "$OUT_AB/STOP" ] && { say "stopped"; exit 0; }
  NOW=$(date +%s)
  CUR_START=$(awk -v o="$OWNER" '$3==o {print $1; exit}' "$HOME/spd/feed/windows.tsv" 2>/dev/null || true)
  if [ -z "$CUR_START" ]; then
    START=$($BOOK add "$OWNER" "$C" "$WIN" --note "$NOTE" 2>/dev/null | tail -1 | awk '{print $1}')
  elif [ "$NOW" -lt "$CUR_START" ] && ! $BOOK active "$C" --except "$OWNER" >/dev/null && ! fuser "/dev/tenstorrent/$C" >/dev/null 2>&1; then
    # Previous job finished early and card is clear: pull booking forward safely.
    START=$($BOOK add "$OWNER" "$C" "$WIN" --note "$NOTE" 2>/dev/null | tail -1 | awk '{print $1}')
  else
    # Keep existing booking; never re-add while a preceding release leg overruns (flocked() +60s would jump past next booking).
    START=$CUR_START
  fi
  [ -z "$START" ] && { sleep 15; continue; }
  if [ "$NOW" -ge "$START" ] && [ ! -e "/home/ttuser/.coworker/state/cardblock-qb2-$C" ] \
     && ! $BOOK active "$C" --except "$OWNER" >/dev/null && ! fuser "/dev/tenstorrent/$C" >/dev/null 2>&1; then
    if [ -z "$L" ] || flock -n 9; then
      break
    fi
  fi
  echo "$START" > "$OUT_AB/start_epoch"
  sleep 15
done

export TT_VISIBLE_DEVICES=$C TT_BIO_LEASE_CARDS=$C TT_BIO_LEASE_HOLDER=worker:opendde-v2-wc-sdpa
fw=$(cat "/sys/class/tenstorrent/tenstorrent!$C/tt_fw_bundle_ver" 2>/dev/null || echo unknown)
say "start card $C fw $fw load $(cut -d' ' -f1-3 /proc/loadavg) aiclk $(cat /sys/class/tenstorrent/tenstorrent!$C/tt_aiclk 2>/dev/null)"

# ==================== STEP 1: Module A/B ====================
TO_AB=600
say "step1 ab start out=$OUT_AB"
rm -f "$OUT_AB/ab.jsonl" "$OUT_AB/ab.log" "$OUT_AB/STEP1_DONE"
(
  export PYTHONPATH=$T TT_METAL_LOGS_PATH=$OUT_AB/tt-logs TT_METAL_CACHE=$OUT_AB/cache XDG_CACHE_HOME=$OUT_AB/xdg
  cd "$OUT_AB" && timeout -s TERM $TO_AB timeout -s INT $((TO_AB-30)) \
    "$PY" "$T/perf/opendde_v2/wcsdpa/ab.py" "$OUT_AB" "$@" 9>&-
) > "$OUT_AB/ab.log" 2>&1
rc=$?
say "step1 ab rc=$rc rows $(wc -l < "$OUT_AB/ab.jsonl" 2>/dev/null || echo 0)"

if [ $rc -ne 0 ] && { grep -q "Timeout (" "$OUT_AB/ab.log" || [ $rc -ge 124 ]; }; then
  say "step1 HANG: $(grep -E '^# (warm|time)' "$OUT_AB/ab.log" | tail -1)"
  (
    export PYTHONPATH=$T TT_METAL_LOGS_PATH=$OUT_AB/tt-logs TT_METAL_CACHE=$OUT_AB/cache XDG_CACHE_HOME=$OUT_AB/xdg
    cd "$OUT_AB" && timeout -s TERM 480 \
      "$PY" "$T/perf/opendde_v2/wcsdpa/ab.py" "$OUT_AB/rerun" "$@" --after-hang "$OUT_AB/ab.log" 9>&-
  ) > "$OUT_AB/rerun.log" 2>&1
  rr=$?
  say "step1 rerun rc=$rr rows $(wc -l < "$OUT_AB/rerun/ab.jsonl" 2>/dev/null || echo 0): $(grep '^# after-hang' "$OUT_AB/rerun.log" | tail -1)"
  if [ $rr -ne 0 ]; then
    (
      export PYTHONPATH=$T TT_METAL_LOGS_PATH=$OUT_AB/tt-logs TT_METAL_CACHE=$OUT_AB/cache XDG_CACHE_HOME=$OUT_AB/xdg
      cd "$OUT_AB" && timeout -s TERM 90 \
        "$PY" "$T/perf/opendde_v2/wcsdpa/ab.py" "$OUT_AB/recover" --sizes 256 --rounds 1 --target-s 0.2 --arms base 9>&-
    ) > "$OUT_AB/recover.log" 2>&1
    say "step1 recover rc=$?"
  fi
fi
python3 - "$OUT_AB" <<'PYEOF'
import json, pathlib, sys
out = pathlib.Path(sys.argv[1])
for p in (out / "ab.jsonl", out / "rerun" / "ab.jsonl"):
    if p.exists():
        for ln in p.read_text().splitlines():
            if ln.strip():
                r = json.loads(ln)
                print(f"AB S={r['S']} {r['arm']:7s} ms={r['ms']:8.4f} vs={r['vs_first']:.4f} f64={r['rel_rms_vs_f64']:.5f} eq={r['equal_vs_first']} clk={r['aiclk']}")
PYEOF
touch "$OUT_AB/STEP1_DONE"

# ==================== STEP 2: Auto-pick winning arm & 1024 fold ABBA ====================
PICK=$(python3 - "$OUT_AB" <<'PYEOF'
import json, pathlib, sys
out = pathlib.Path(sys.argv[1])
rows = []
for p in (out / "ab.jsonl", out / "rerun" / "ab.jsonl"):
    if p.exists():
        for ln in p.read_text().splitlines():
            if ln.strip():
                rows.append(json.loads(ln))
env_map = {
    "_STREAMING": "TT_BIO_TRIATT_STREAMING",
    "_FAST_READ": "TT_BIO_TRIATT_FAST_READ",
    "_SEED_SRCB": "TT_BIO_TRIATT_SEED_SRCB",
    "_SUBEXP_SPLIT": "TT_BIO_TRIATT_SUBEXP_SPLIT",
    "_PACK_GRID": "TT_BIO_TRIATT_PACK_GRID",
}
cands = [
    r for r in rows
    if r.get("S") == 1024
    and r.get("arm") != "base"
    and r.get("finite") is True
    and (r.get("rel_rms_vs_f64") is not None and r["rel_rms_vs_f64"] <= 0.032)
    and (r.get("vs_first") is not None and r["vs_first"] <= 0.97)
]
if not cands:
    print("NONE")
    sys.exit(0)
best = min(cands, key=lambda r: r["ms"])
envs = []
for k, v in best.get("sets", []):
    if k not in env_map:
        print("NONE")
        sys.exit(0)
    envs.append(f"{env_map[k]}={v}")
print(f"{best['arm']} {','.join(envs)} {best['ms']} {best['vs_first']} {best['rel_rms_vs_f64']:.5f}")
PYEOF
)
say "step2 pick: $PICK"
BEST_ARM=$(echo "$PICK" | awk '{print $1}')
BEST_ON=$(echo "$PICK" | awk '{print $2}')

if [ -z "$BEST_ARM" ] || [ "$BEST_ARM" = "NONE" ] || [ -z "$BEST_ON" ]; then
  say "step2 skipped: no qualifying arm at 1024"
  exit 0
fi

OUT_FOLD=$W/fab-$SHA-$BEST_ARM-1024-c$C
mkdir -p "$OUT_FOLD"
IFS=, read -r -a ONV <<< "$BEST_ON"
say "step2 fold ABBA start out=$OUT_FOLD arm=$BEST_ARM on=$BEST_ON rounds=2"

i=0
for arm in base on on base; do
  i=$((i+1))
  [ -e "$OUT_AB/STOP_FOLD" ] && { say "step2 stopped by STOP_FOLD before arm $i"; break; }
  (
    [ "$arm" = on ] && export "${ONV[@]}"
    sw=$(PYTHONPATH=$T timeout 120 "$PY" -c 'import tt_bio.triatt_sdpa as m; print("switches seed_srcb", m._SEED_SRCB, "subexp_split", m._SUBEXP_SPLIT, "streaming", m._STREAMING, "fast_read", m._FAST_READ, "pack_grid", m._PACK_GRID)' 2>/dev/null | tail -1)
    echo "$(date -u +%FT%TZ) arm $i $arm $sw" >> "$OUT_FOLD/ab.log"
    cd "$K/fairgpu/inputs/inputs" && PYTHONPATH=$T \
      timeout 1320 "$PY" "$T/perf/mol1/fair/run.py" --model opendde-v2 --input k1024_7wux.json --size 1024 \
      --chips "$C" --part p300c --firmware "$fw" --rounds 2 --out "$OUT_FOLD/a$i-$arm" \
      --frozen-msa --checkpoint "$CK" --stream --arm normal \
      --work recycling_steps=10,sampling_steps=200,diffusion_samples=5 > "$OUT_FOLD/a$i-$arm.log" 2>&1 9>&-
  )
  arc=$?
  say "step2 arm $i $arm rc=$arc"
  echo "$(date -u +%FT%TZ) rc $arc arm $i $arm" >> "$OUT_FOLD/ab.log"
done

touch "$OUT_FOLD/DONE"
say "pipeline DONE"
