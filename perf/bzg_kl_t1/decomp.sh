#!/bin/bash
# Which part of the T1 stack moves Boltz-2's numbers?  Both graded champions (lut2z and poly6) FAILED the
# 44-fold normal grade on DockQ, so split the stack by digest on chip 10 before grading anything else:
#   d_base  fgate/fgmask/lut2z all off          (= origin/main BH_LEVERS_NORMAL)
#   d_fg    fused DST gate only                 (masked T1 calls fall back to the unfused path)
#   d_fgm   fused gate + fgmask                 (= the graded poly6 arm)
#   d_full  branch default                      (= the graded lut2z arm)
# d_fg == d_base on every fold would mean every Boltz-2 T1 call is masked, so the whole numeric change
# (and the whole win) rides on fgmask's compute-unmasked-then-zero recipe.
set -u
ROOT=/home/ttuser/bzg/bzg-kl-t1
TREE=${TREE:-$ROOT/tt-bio}
RUN=${RUN:-$ROOT/out/decomp}
DATA=${DATA:-/home/ttuser/bzg/bzg-precision-graded/spd-data}
PY=/home/ttuser/bzg/env/bin/python
GUARD=/home/ttuser/bzg/census/guard.sh
CHIP=${CHIP:-10}
IN=${IN:-9TH6,9DBP}

export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 TORCH_NUM_THREADS=2
mkdir -p "$RUN/mcache" "$ROOT/tmp/decomp"
cd "$TREE" || exit 1
log() { echo "$(date -u +%FT%TZ) $*"; }

ARMS=("d_base:L=-trimul_t1_fgate-trimul_t1_fgmask-trimul_t1_lut2z"
      "d_fg:L=-trimul_t1_fgmask-trimul_t1_lut2z"
      "d_fgm:L=-trimul_t1_lut2z"
      "d_full")

for spec in "${ARMS[@]}"; do
    name=${spec%%:*}
    out=$RUN/$name/c$CHIP
    [ -s "$out/done" ] && { log "skip $name: done"; continue; }
    bash "$GUARD" >/dev/null 2>&1 || { log "STOP: guard tripped"; echo "guard" > "$RUN/STOPPED"; exit 3; }
    mkdir -p "$out"
    flock "/tmp/bzg-chip-$CHIP.lock" \
        taskset -c "$CHIP,$((CHIP + 32))" \
        env PYTHONPATH="$TREE" TT_METAL_CACHE="$RUN/mcache" TMPDIR="$ROOT/tmp/decomp" \
            TT_VISIBLE_DEVICES="$CHIP" TT_BIO_LEASE_CARDS="$CHIP" \
            TT_BIO_LEASE_HOLDER=worker:bzg-kl-t1 \
            timeout 5400 "$PY" perf/spd/bench.py --model boltz2 --data "$DATA" --out "$out" \
            --chip "$CHIP" --arm "$spec" --inputs "$IN" --seed 101 --warm 1 > "$out/bench.log" 2>&1 \
        && date -u +%FT%TZ > "$out/done"
    log "arm $name done=$([ -s "$out/done" ] && echo 1 || echo 0)"
done

"$PY" - "$RUN" <<'PYEOF' | tee "$RUN/digests.txt"
import json, sys, pathlib
run = pathlib.Path(sys.argv[1])
dig = {}
for f in sorted(run.rglob("bench.jsonl")):
    for line in f.read_text().splitlines():
        r = json.loads(line)
        if r.get("ev") == "rep" and not r.get("err"):
            dig.setdefault(r["arm"], {})[(r["input"], r["seed"])] = r.get("digest")
base = dig.get("d_base", {})
for arm, d in dig.items():
    keys = sorted(set(d) & set(base))
    same = sum(d[k] == base[k] for k in keys)
    print(f"{arm}: {len(d)} folds, vs d_base identical {same}/{len(keys)}")
    for k in keys:
        print(f"    {k} {d[k]} {'==' if d[k] == base[k] else '!='} base")
PYEOF
log "DECOMP DONE"
date -u +%FT%TZ > "$RUN/ALL_DONE"
