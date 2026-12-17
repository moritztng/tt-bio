#!/bin/bash
# Single-session benchlocked page-cell screen on origin/main + 44-fold BH fast grade of the fixed BH_LEVERS_FAST.
# Card 0 (worker grant). Part 1 acquires benchlock ONCE for all 13 arms (~7 min quiet); Part 2 runs untimed.
set -u
WT=/home/ttuser/.coworker/wt/bzx-precision-graded
P=$WT/perf/bzx_precision
OUT=$P/screen_main
RUN=$P/run5
CARD=0
PY=/home/ttuser/tt-bio-dev/env/bin/python
DOCKQ=/home/ttuser/dockqenv/lib/python3.12/site-packages
mkdir -p "$OUT" "$RUN"
cd "$WT"

echo "$(date -u +%FT%TZ) === Part 1: waiting for qb2 benchlock (one acquisition for all screen_main arms) ==="
cat > "$OUT/do_screen.sh" << "INNER"
#!/bin/bash
set -u
WT=/home/ttuser/.coworker/wt/bzx-precision-graded
OUT=$WT/perf/bzx_precision/screen_main
CARD=0
PY=/home/ttuser/tt-bio-dev/env/bin/python
cd "$WT"
OLD_FAST_DROP="-atom_mod-dit_gres-dit_tl1-triatt_k1-triatt_sdpa_tail-triatt_tail_t_pipe-trimul_t1_psig-ws_l1dest-ws_psilu-trimul_bres_bh"

run_arm() { # label, mode_flag ("" or "--fast"), levers_env
  local lbl="$1" mflag="$2" lev="$3"
  [ -s "$OUT/$lbl.json" ] && return
  mkdir -p "$OUT/$lbl"
  echo "$(date -u +%FT%TZ) start $lbl mode=${mflag:-normal} lev=${lev:-default}"
  PYTHONPATH="$WT" TT_BIO_LEVERS="$lev" TT_VISIBLE_DEVICES=$CARD TT_BIO_LEASE_CARDS=$CARD \
    TT_BIO_LEASE_HOLDER=worker:bzx-precision-graded \
    timeout 600 "$PY" perf/of3_4xpd/xmodel_ab.py --model boltz2 --tree "$WT" \
      --size 512 $mflag --trace --repeat 3 --label "$lbl" --out "$OUT/$lbl/$lbl.json" \
      > "$OUT/$lbl/run.log" 2>&1
  local rc=$?
  echo "$(date -u +%FT%TZ) end $lbl rc=$rc"
  [ -s "$OUT/$lbl/$lbl.json" ] && cp "$OUT/$lbl/$lbl.json" "$OUT/$lbl.json"
}

run_arm M_norm             ""       ""
run_arm M_fast_old         "--fast" "$OLD_FAST_DROP"
run_arm M_fast_new         "--fast" ""
run_arm M_fast_noacc       "--fast" "-acc_off"
run_arm M_ie_dev           ""       "+ie_dev"
run_arm M_opm_b8           ""       "+opm_b8"
run_arm M_dit_fast         ""       "+dit_chunk+dit_hifi2+dit_mask8+small_mm"
run_arm M_acc_bres         ""       "+acc_off+trimul_bres_bh"
run_arm M_ws_lofi          ""       "+ws_lofi"
run_arm M_trimul_gin_hifi2 ""       "+trimul_gin_hifi2"
run_arm M_trimul_bres_hifi2 ""      "+trimul_bres_hifi2"
run_arm M_triatt_lofi      ""       "+triatt_lofi"
run_arm M_norm_r2          ""       ""
INNER
chmod +x "$OUT/do_screen.sh"

BENCHLOCK_WAIT_S=14400 /home/ttuser/.coworker/scripts/benchlock.sh bzx-precision-graded -- bash "$OUT/do_screen.sh"
rc1=$?
echo "$(date -u +%FT%TZ) Part 1 finished rc=$rc1"

# Summarize Part 1 (warm medians, spreads, AICLK, bmm_res served/declined, and CA + all-atom RMSD vs M_norm)
PYTHONPATH="$WT:$DOCKQ" "$PY" - << "SUM" > "$OUT/summary.txt" 2>&1
import json, glob
from pathlib import Path
import sys
sys.path.insert(0, "perf/bzx_precision")
sys.path.insert(0, "perf/spd")
out = Path("perf/bzx_precision/screen_main")
base_j = out / "M_norm.json"
base_med = json.load(open(base_j))["median_s"] if base_j.exists() else None
base_cif = out / "M_norm" / "warm0_cdk2x2_512.cif"
try:
    import page_rmsd
    have_rmsd = True
except Exception as e:
    have_rmsd = False
    print("rmsd import err:", e)
for p in sorted(out.glob("*.json")):
    d = json.load(open(p))
    lbl = p.stem
    med = d.get("median_s", -1)
    sp = d.get("spread_s", -1)
    clk = f"{d.get(\"aiclk_mhz\")}/{d.get(\"aiclk_min\")}"
    bres = d.get("bmm_res")
    delta = f"{med - base_med:+.3f}s" if base_med and med > 0 else "n/a"
    cif = out / lbl / "warm0_cdk2x2_512.cif"
    rstr = ""
    if have_rmsd and base_cif.exists() and cif.exists() and lbl != "M_norm":
        if base_cif.read_bytes() == cif.read_bytes():
            rstr = "IDENTICAL"
        else:
            try:
                res = page_rmsd.pair(base_cif, cif)
                rstr = str(res)
            except Exception as e:
                rstr = f"err:{e}"
    print(f"{lbl:22s} med={med:6.3f}s ({delta:8s}) sp={sp:.3f} clk={clk:9s} bres={str(bres):12s} {rstr}")
SUM
cat "$OUT/summary.txt"

echo "$(date -u +%FT%TZ) === Part 2: 44-fold BH fast grade (m0=BH_LEVERS_NORMAL vs fnew=BH_LEVERS_FAST) on card $CARD ==="
IN="9TH6,9W89,9W8A,9TY2,9W3L,9LV4,9LLG,28VJ,9HL2,9DBP,9PCQ,l512"
for spec in "m0" "fnew:fast"; do
  name=${spec%%:*}
  [ -s "$RUN/$name/c$CARD/done" ] && continue
  echo "$(date -u +%FT%TZ) start grade arm $spec"
  PYTHONPATH="$WT" TT_VISIBLE_DEVICES=$CARD TT_BIO_LEASE_CARDS=$CARD TT_BIO_LEASE_HOLDER=worker:bzx-precision-graded \
    timeout 10800 "$PY" perf/spd/bench.py --model boltz2 --out "$RUN/$name/c$CARD" \
      --chip $CARD --arm "$spec" --inputs "$IN" --seed 101 --warm 3
  rc=$?
  echo "$(date -u +%FT%TZ) end grade arm $spec rc=$rc"
  [ $rc -eq 0 ] && date -u +%FT%TZ > "$RUN/$name/c$CARD/done"
done

if [ -s "$RUN/m0/c$CARD/done" ] && [ -s "$RUN/fnew/c$CARD/done" ]; then
  echo "$(date -u +%FT%TZ) scoring run5 (fnew vs m0, --mode fast)"
  PYTHONPATH="$WT:$DOCKQ" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 "$PY" perf/spd/grade.py \
    --base m0 --test fnew --mode fast --data /home/ttuser/spd-data "$RUN" \
    > "$P/grade_main_fast.md" 2> "$P/grade_main_fast.log"
  echo "$(date -u +%FT%TZ) grade.py rc=$?"
  PYTHONPATH="$WT:$DOCKQ" OMP_NUM_THREADS=4 "$PY" "$P/aa_rmsd.py" "$RUN" m0 fnew 2>&1 || true
  python3 "$P/walls.py" "$RUN" m0,fnew 2>&1 || true
fi
echo "$(date -u +%FT%TZ) run_main_fast.sh DONE"
