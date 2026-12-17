#!/bin/bash
set -u
WT=/home/ttuser/.coworker/wt/bzx-precision-graded
OUT=$WT/perf/bzx_precision/screen_main2
CARD=0
PY=/home/ttuser/tt-bio-dev/env/bin/python
DOCKQ=/home/ttuser/.coworker/wt/bzx-precision-graded/perf/pfm_accuracy
mkdir -p "$OUT"
cd "$WT"

# Exact levers present in BH_LEVERS_NORMAL on origin/main (dba0b950e) that old BH_LEVERS_FAST lacked (+ trimul_bres_bh)
OLD_FAST_DROP="-atom_mod-dit_act_l1-dit_cond_l1-dit_gres-dit_gres_n3-dit_qbox-dit_tl1-triatt_k1-triatt_sdpa_tail-triatt_tail_t_pipe-trimul_sig6-trimul_t1_psig-trimul_t2_psig-ws_l1dest-ws_lut2-ws_psilu-trimul_bres_bh"

cat > "$OUT/do_screen.sh" << INNER
#!/bin/bash
set -u
WT=$WT
OUT=$OUT
CARD=$CARD
PY=$PY
OLD_FAST_DROP="$OLD_FAST_DROP"
cd "\$WT"

wait_quiet() {
  for _ in \$(seq 1 36); do
    la=\$(awk "{print int(\\\$1)}" /proc/loadavg)
    [ "\$la" -le 5 ] && return 0
    sleep 5
  done
}

run_arm() {
  local lbl="\$1" mflag="\$2" lev="\$3"
  [ -s "\$OUT/\$lbl.json" ] && return
  mkdir -p "\$OUT/\$lbl"
  wait_quiet
  echo "\$(date -u +%FT%TZ) start \$lbl mode=\${mflag:-normal} lev=\${lev:-default} load=\$(cut -d\" \" -f1 /proc/loadavg)"
  PYTHONPATH="\$WT" TT_BIO_LEVERS="\$lev" TT_VISIBLE_DEVICES=\$CARD TT_BIO_LEASE_CARDS=\$CARD \\
    TT_BIO_LEASE_HOLDER=worker:bzx-precision-graded \\
    timeout 600 "\$PY" perf/of3_4xpd/xmodel_ab.py --model boltz2 --tree "\$WT" \\
      --size 512 \$mflag --trace --repeat 4 --label "\$lbl" --out "\$OUT/\$lbl/\$lbl.json" \\
      > "\$OUT/\$lbl/run.log" 2>&1
  local rc=\$?
  echo "\$(date -u +%FT%TZ) end \$lbl rc=\$rc"
  [ -s "\$OUT/\$lbl/\$lbl.json" ] && cp "\$OUT/\$lbl/\$lbl.json" "\$OUT/\$lbl.json"
}

run_ab() {
  local lbl="\$1" mflag="\$2" ab="\$3"
  [ -s "\$OUT/\$lbl.json" ] && return
  mkdir -p "\$OUT/\$lbl"
  wait_quiet
  echo "\$(date -u +%FT%TZ) start AB \$lbl mode=\${mflag:-normal} ab=\$ab load=\$(cut -d\" \" -f1 /proc/loadavg)"
  PYTHONPATH="\$WT" TT_VISIBLE_DEVICES=\$CARD TT_BIO_LEASE_CARDS=\$CARD \\
    TT_BIO_LEASE_HOLDER=worker:bzx-precision-graded \\
    timeout 900 "\$PY" perf/of3_4xpd/xmodel_ab.py --model boltz2 --tree "\$WT" \\
      --size 512 \$mflag --trace --repeat 4 --ab-lever "\$ab" --label "\$lbl" --out "\$OUT/\$lbl/\$lbl.json" \\
      > "\$OUT/\$lbl/run.log" 2>&1
  local rc=\$?
  echo "\$(date -u +%FT%TZ) end AB \$lbl rc=\$rc"
  [ -s "\$OUT/\$lbl/\$lbl.json" ] && cp "\$OUT/\$lbl/\$lbl.json" "\$OUT/\$lbl.json"
}

run_arm N1      ""       ""
run_arm F_old   "--fast" "\$OLD_FAST_DROP"
run_arm F_new   "--fast" ""
run_arm F_hifi2 "--fast" "+trimul_gin_hifi2+trimul_bres_hifi2"
run_arm N2      ""       ""

run_ab ab_fast_gin_hifi2    "--fast" "trimul_gin_hifi2"
run_ab ab_fast_bres_hifi2   "--fast" "trimul_bres_hifi2"
run_ab ab_fast_trimul_hifi2 "--fast" "trimul_gin_hifi2,trimul_bres_hifi2"
run_ab ab_norm_gin_hifi2    ""       "trimul_gin_hifi2"
run_ab ab_norm_trimul_hifi2 ""       "trimul_gin_hifi2,trimul_bres_hifi2"
run_ab ab_norm_opm_b8       ""       "opm_b8"
run_ab ab_norm_ie_dev       ""       "ie_dev"
INNER
chmod +x "$OUT/do_screen.sh"

echo "$(date -u +%FT%TZ) waiting for qb2 benchlock (screen_main2 on card $CARD, sha=$(git rev-parse --short HEAD))"
BENCHLOCK_WAIT_S=14400 /home/ttuser/.coworker/scripts/benchlock.sh bzx-precision-graded -- bash "$OUT/do_screen.sh"
echo "$(date -u +%FT%TZ) benchlock block finished rc=$?"

PYTHONPATH="$WT:$DOCKQ" "$PY" - << "SUM" > "$OUT/summary.txt" 2>&1
import json, subprocess, sys
from pathlib import Path
out = Path("perf/bzx_precision/screen_main2")
base_j = out / "N1.json"
base_med = json.load(open(base_j)).get("median_s") if base_j.exists() else None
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
        print("AB %-22s delta=%+.3fs pairs=%s clk=%-9s load=%-5s ident=%s | %s" % (
            lbl, ab["median_delta"], ab["delta"], clk, la, ab.get("identical_cifs"), r))
    else:
        med = d.get("median_s") or -1
        sp = d.get("spread_s") or -1
        delta = f"{med - base_med:+.3f}s" if base_med and med > 0 else "n/a"
        r = ""
        if lbl != "N1" and base_j.exists():
            r = subprocess.run([sys.executable, "perf/bzx_precision/page_rmsd.py", str(out), f"N1:{lbl}"],
                               capture_output=True, text=True).stdout.strip()
        print(f"M  {lbl:22s} med={med:6.3f}s ({delta:8s}) sp={sp:.3f} clk={clk:9s} load={str(la):5s} bres={str(bres):12s} | {r}")
SUM
cat "$OUT/summary.txt"
echo "$(date -u +%FT%TZ) run_main2_screen.sh DONE"
