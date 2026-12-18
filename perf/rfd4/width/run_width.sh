#!/usr/bin/env bash
# rfn-width: the default sample width today ("auto", priced on the 1 GiB in-projection preference) against the
# width priced on T1's real DRAM share ("t1_share"), whole designs, one chip, shipped levers, ABBA per size.
# A batch runs at the width the engine would pick for it (`resolve_sample_chunk_width(designs, cap)`): at 16
# designs "auto" is 8 / 4 / 2 at 256 / 336 / 512 and "t1_share" 16 / 16 / 16 on a p150a. A Wormhole chip's
# share is 4 GiB, so it keeps a narrower pick at 512; WIDTHS carries the pair and the batch per cell. AICLK is sampled during every batch by fair/run.py.
#   run_width.sh CARD OUT ROOT [label ...]     every arm leaves OUT/<label>.done, so a rerun resumes
set -uo pipefail
CARD="$1"; OUT="$2"; ROOT="$3"; shift 3
PY="${PY:-/home/ttuser/tt-bio-dev/env/bin/python}"
W="${W:-/home/ttuser/rfd4-bundle}"
IN="${IN:-/home/ttuser/rfn-census/inputs}"
PART="${PART:-p150a-dev}"
# size:old_width:new_width:designs_a_batch:batches_an_arm
WIDTHS="${WIDTHS:-256:8:16:16:3 336:4:16:16:3 512:2:16:16:2}"
mkdir -p "$OUT"
export PATH="$HOME/.local/bin:$(dirname "$PY"):$PATH" PYTHONPATH="$ROOT"
export TT_VISIBLE_DEVICES="$CARD" TT_BIO_LEASE_CARDS="$CARD" TT_BIO_LEASE_HOLDER="worker:rfn-width"
export TT_BIO_LEASE_TIMEOUT="${TT_BIO_LEASE_TIMEOUT:-1500}" TT_METAL_WATCHER_DISABLE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
stamp() { date -u +%FT%TZ; }
spec() { case $1 in 336) echo "$OUT/rfd4_S336.yaml" ;; *) echo "$IN/pdl1-$1.yaml" ;; esac; }
echo "$(stamp) === rfn-width start host=$(hostname) card=$CARD sha=$(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null || cat "$ROOT/SHA") load=$(cut -d' ' -f1-3 /proc/loadavg) ==="
# The width "t1_share" would pick on this card, read from the device itself
[ -f "$OUT/share.txt" ] || timeout 600 "$PY" -c "
from tt_bio import tenstorrent as tt
from tt_bio.rfd4.engine import auto_width
from tt_bio.sample_chunks import resolve_sample_chunk_width as r
d = tt.get_device(); s = tt.t1_share_bytes(d)
print('dram', tt._dram_total_bytes(d), 'share', s, *(f'{n}:{r(16, auto_width(n))}->{r(16, auto_width(n, s))}' for n in (256, 336, 512)))
" > "$OUT/share.txt" 2> "$OUT/share.err"; echo "$(stamp) [share] $(cat "$OUT/share.txt")"
arm() {  # label size width designs batches
  local label=$1 size=$2 width=$3 designs=$4 nb=$5
  [ -f "$OUT/$label.done" ] && { echo "$(stamp) [skip done] $label"; return 0; }
  [ -e "$OUT/$label" ] && mv "$OUT/$label" "$OUT/$label.partial-$(date +%s)"
  echo "$(stamp) [arm] $label size=$size width=$width"
  timeout -s INT -k 60 3600 "$PY" "$ROOT/perf/rfd4/fair/run.py" --spec "$(spec "$size")" --weights "$W" \
      --out "$OUT/$label" --part "$PART" --batch "$designs" --lane-width "$width" --batches "$nb" --max-attempts "$nb" \
      --shared-box --max-foreign-cores 64 --quiet-timeout 0
  local rc=$?
  echo "$(stamp) [arm] $label rc=$rc"
  [ $rc -eq 0 ] && touch "$OUT/$label.done"
}
for cell in $WIDTHS; do
  IFS=: read -r size old new designs nb <<< "$cell"
  arm "s${size}_old_w${old}_a" "$size" "$old" "$designs" "$nb"
  arm "s${size}_new_w${new}_a" "$size" "$new" "$designs" "$nb"
  arm "s${size}_new_w${new}_b" "$size" "$new" "$designs" "$nb"
  arm "s${size}_old_w${old}_b" "$size" "$old" "$designs" "$nb"
done
echo "$(stamp) === rfn-width finished ==="
