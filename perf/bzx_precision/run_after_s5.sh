#!/bin/bash
# Chained behind run_s5_grade.sh (card 2):
#   Step A: finish the remaining 3 inputs (9DBP,9PCQ,l512) of run5/fnew (BH_LEVERS_FAST 44-fold fast grade) and score.
#   Step B: single-session benchlocked screen_clean on card 2 (quiet-host guarded) for mode walls + ABBA precision levers.
set -u
WT=/home/ttuser/.coworker/wt/bzx-precision-graded
P=$WT/perf/bzx_precision
RUN=$P/run5
OUT=$P/screen_clean
CARD=2
PY=/home/ttuser/tt-bio-dev/env/bin/python
DOCKQ=/home/ttuser/dockqenv/lib/python3.12/site-packages
WAIT_PID="${1:-132631}"
mkdir -p "$OUT" "$RUN"
cd "$WT"

echo "$(date -u +%FT%TZ) waiting for run_s5_grade.sh pid=$WAIT_PID"
while kill -0 "$WAIT_PID" 2>/dev/null; do
  sleep 15
done
echo "$(date -u +%FT%TZ) pid=$WAIT_PID finished; starting Step A"

# Step A: finish remaining 3 inputs of run5/fnew (9DBP,9PCQ,l512)
if [ ! -s "$RUN/fnew/c2_rest/done" ]; then
  echo "$(date -u +%FT%TZ) start run5/fnew remainder (9DBP,9PCQ,l512) on card $CARD"
  PYTHONPATH="$WT" TT_VISIBLE_DEVICES=$CARD TT_BIO_LEASE_CARDS=$CARD TT_BIO_LEASE_HOLDER=worker:bzx-precision-graded \
    timeout 3600 "$PY" perf/spd/bench.py --model boltz2 --out "$RUN/fnew/c2_rest" \
      --chip $CARD --arm fnew:fast --inputs "9DBP,9PCQ,l512" --seed 101 --warm 3
  rc=$?
  echo "$(date -u +%FT%TZ) end run5/fnew remainder rc=$rc"
  [ $rc -eq 0 ] && date -u +%FT%TZ > "$RUN/fnew/c2_rest/done"
fi

if [ -s "$RUN/m0/c0/done" ] && [ -s "$RUN/fnew/c2_rest/done" ]; then
  echo "$(date -u +%FT%TZ) scoring run5 (fnew vs m0, --mode fast)"
  PYTHONPATH="$WT:$DOCKQ" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 "$PY" perf/spd/grade.py \
    --base m0 --test fnew --mode fast --data /home/ttuser/spd-data "$RUN" \
    > "$P/grade_main_fast.md" 2> "$P/grade_main_fast.log"
  echo "$(date -u +%FT%TZ) grade.py rc=$?"
  PYTHONPATH="$WT:$DOCKQ" OMP_NUM_THREADS=4 "$PY" "$P/aa_rmsd.py" "$RUN" m0 fnew 2>&1 || true
  python3 "$P/walls.py" "$RUN" m0,fnew 2>&1 || true
fi

# Step B: clean benchlocked screen on card 2
cat > "$OUT/do_clean_screen.sh" << "INNER"
#!/bin/bash
set -u
WT=/home/ttuser/.coworker/wt/bzx-precision-graded
OUT=$WT/perf/bzx_precision/screen_clean
CARD=2
PY=/home/ttuser/tt-bio-dev/env/bin/python
cd "$WT"
OLD_FAST_DROP="-atom_mod-dit_gres-dit_tl1-triatt_k1-triatt_sdpa_tail-triatt_tail_t_pipe-trimul_t1_psig-ws_l1dest-ws_psilu-trimul_bres_bh"

wait_quiet() {
  for _ in $(seq 1 18); do
    la=$(awk "{print int(\$1)}" /proc/loadavg)
    [ "$la" -le 4 ] && return 0
    sleep 5
  done
}

run_arm() { # label, mode_flag, levers_env
  local lbl="$1" mflag="$2" lev="$3"
  [ -s "$OUT/$lbl.json" ] && return
  mkdir -p "$OUT/$lbl"
  wait_quiet
  echo "$(date -u +%FT%TZ) start $lbl mode=${mflag:-normal} lev=${lev:-default} load=$(cut -d" " -f1 /proc/loadavg)"
  PYTHONPATH="$WT" TT_BIO_LEVERS="$lev" TT_VISIBLE_DEVICES=$CARD TT_BIO_LEASE_CARDS=$CARD \
    TT_BIO_LEASE_HOLDER=worker:bzx-precision-graded \
    timeout 600 "$PY" perf/of3_4xpd/xmodel_ab.py --model boltz2 --tree "$WT" \
      --size 512 $mflag --trace --repeat 4 --label "$lbl" --out "$OUT/$lbl/$lbl.json" \
      > "$OUT/$lbl/run.log" 2>&1
  local rc=$?
  echo "$(date -u +%FT%TZ) end $lbl rc=$rc"
  [ -s "$OUT/$lbl/$lbl.json" ] && cp "$OUT/$lbl/$lbl.json" "$OUT/$lbl.json"
}

run_ab() { # label, mode_flag, ab_lever
  local lbl="$1" mflag="$2" ab="$3"
  [ -s "$OUT/$lbl.json" ] && return
  mkdir -p "$OUT/$lbl"
  wait_quiet
  echo "$(date -u +%FT%TZ) start AB $lbl mode=${mflag:-normal} ab=$ab load=$(cut -d" " -f1 /proc/loadavg)"
  PYTHONPATH="$WT" TT_VISIBLE_DEVICES=$CARD TT_BIO_LEASE_CARDS=$CARD \
    TT_BIO_LEASE_HOLDER=worker:bzx-precision-graded \
    timeout 900 "$PY" perf/of3_4xpd/xmodel_ab.py --model boltz2 --tree "$WT" \
      --size 512 $mflag --trace --repeat 4 --ab-lever "$ab" --label "$lbl" --out "$OUT/$lbl/$lbl.json" \
      > "$OUT/$lbl/run.log" 2>&1
  local rc=$?
  echo "$(date -u +%FT%TZ) end AB $lbl rc=$rc"
  [ -s "$OUT/$lbl/$lbl.json" ] && cp "$OUT/$lbl/$lbl.json" "$OUT/$lbl.json"
}

# Process-level mode walls (interleaved norm_1 .. norm_2)
run_arm C_norm_1      ""       ""
run_arm C_fast_old    "--fast" "$OLD_FAST_DROP"
run_arm C_fast_new    "--fast" ""
run_arm C_fast_noacc  "--fast" "-acc_off"
run_arm C_fast_plus   "--fast" "+trimul_bres_hifi2+trimul_gin_hifi2+dit_cond_hifi2+trimul_t1w8"
run_arm C_ie_dev      ""       "+ie_dev"
run_arm C_dit_fast    ""       "+dit_chunk+dit_hifi2+dit_mask8+small_mm"
run_arm C_norm_2      ""       ""

# In-process 4-pair ABBA precision lever screens
run_ab ab_trimul_bres_hifi2 "--fast" "trimul_bres_hifi2"
run_ab ab_trimul_gin_hifi2  "--fast" "trimul_gin_hifi2"
run_ab ab_trimul_t1w8       "--fast" "trimul_t1w8"
run_ab ab_ws_lofi           "--fast" "ws_lofi"
run_ab ab_dit_cond_hifi2    "--fast" "dit_cond_hifi2"
run_ab ab_dit_mod16         "--fast" "dit_mod16"
run_ab ab_opm_b8            ""       "opm_b8"
run_ab ab_opm_b8cfg         "--fast" "opm_b8cfg"
INNER
chmod +x "$OUT/do_clean_screen.sh"

echo "$(date -u +%FT%TZ) === Step B: waiting for qb2 benchlock (screen_clean on card $CARD) ==="
BENCHLOCK_WAIT_S=14400 /home/ttuser/.coworker/scripts/benchlock.sh bzx-precision-graded -- bash "$OUT/do_clean_screen.sh"
echo "$(date -u +%FT%TZ) Step B finished rc=$?"

# Clean summary with exact page_rmsd.py invocation (no broken import)
PYTHONPATH="$WT:$DOCKQ" "$PY" - << "SUM" > "$OUT/summary.txt" 2>&1
import json, subprocess, sys
from pathlib import Path
out = Path("perf/bzx_precision/screen_clean")
base_j = out / "C_norm_1.json"
base_med = json.load(open(base_j))["median_s"] if base_j.exists() else None
for p in sorted(out.glob("*.json")):
    d = json.load(open(p))
    lbl = p.stem
    la = d.get("loadavg", [None])[0]
    clk = "{}/{}".format(d.get("aiclk_mhz"), d.get("aiclk_min"))
    bres = d.get("bmm_res")
    if "ab_lever_s" in d:
        ab = d["ab_lever_s"]
        r = subprocess.run([sys.executable, "perf/bzx_precision/page_rmsd.py", str(out), lbl],
                           capture_output=True, text=True).stdout.strip()
        print("AB %-22s delta=%+.3fs pairs=%s clk=%-9s load=%-5s ident=%s | %s" % (lbl, ab["median_delta"], ab["delta"], clk, la, ab.get("identical_cifs"), r))
    else:
        med = d.get("median_s", -1)
        sp = d.get("spread_s", -1)
        delta = f"{med - base_med:+.3f}s" if base_med and med > 0 else "n/a"
        r = ""
        if lbl != "C_norm_1" and base_j.exists():
            r = subprocess.run([sys.executable, "perf/bzx_precision/page_rmsd.py", str(out), f"C_norm_1:{lbl}"],
                               capture_output=True, text=True).stdout.strip()
        print(f"M  {lbl:22s} med={med:6.3f}s ({delta:8s}) sp={sp:.3f} clk={clk:9s} load={str(la):5s} bres={str(bres):12s} | {r}")
SUM
cat "$OUT/summary.txt"
echo "$(date -u +%FT%TZ) run_after_s5.sh DONE"
