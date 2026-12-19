#!/bin/bash
set -u
WT=/home/ttuser/.coworker/wt/bzx-trunk-kern
cd "$WT" || exit 1
export TT_VISIBLE_DEVICES=2 TT_BIO_LEASE_CARDS=2 TT_BIO_LEASE_HOLDER=worker:bzx-trunk-kern
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
PY=/home/ttuser/tt-bio-dev/env/bin/python3
OUTD="$WT/perf/bzx_trunk_kern/out/chain1"
mkdir -p "$OUTD/triatt_edge" "$OUTD/t1_b8b"

load1=$(cut -d" " -f1 /proc/loadavg)
echo "=== chain1_inner start $(date -u +%FT%TZ) host=$(hostname) card=$TT_VISIBLE_DEVICES head=$(git rev-parse --short HEAD) loadavg=$(cut -d" " -f1-3 /proc/loadavg) ==="
if ! awk -v l="$load1" "BEGIN{exit !(l+0 < 2.0)}"; then
  echo "ABORT: loadavg=$load1 >= 2.0 after benchlock wait; refusing contaminated measurement"
  exit 76
fi

echo "=== LEG1 triatt_edge_n8 start $(date -u +%FT%TZ) loadavg=$(cut -d" " -f1-3 /proc/loadavg) ==="
timeout 1800 "$PY" perf/of3_4xpd/xmodel_ab.py --model boltz2 --tree "$WT" --size 512 \
  --target cdk2x2 --trace --ab-attr "tt_bio.triatt_sdpa_tail:PACK_ODD_EDGE=1/0" --repeat 8 \
  --label triatt_edge_n8 --out "$OUTD/triatt_edge/ab.json"
rc1=$?
echo "=== LEG1 done rc=$rc1 $(date -u +%FT%TZ) loadavg=$(cut -d" " -f1-3 /proc/loadavg) ==="

echo "=== LEG2 t1_b8b_n8 start $(date -u +%FT%TZ) loadavg=$(cut -d" " -f1-3 /proc/loadavg) ==="
timeout 1800 "$PY" perf/of3_4xpd/xmodel_ab.py --model boltz2 --tree "$WT" --size 512 \
  --target cdk2x2 --trace --ab-lever "trimul_t1_b8b" --repeat 8 \
  --label t1_b8b_n8 --out "$OUTD/t1_b8b/ab.json"
rc2=$?
echo "=== LEG2 done rc=$rc2 $(date -u +%FT%TZ) loadavg=$(cut -d" " -f1-3 /proc/loadavg) ==="

"$PY" - "$OUTD" << "PYEOF"
import json, statistics, sys
from pathlib import Path
sys.path.insert(0, str(Path("perf/other512").resolve()))
from cif_rmsd import read_atoms, kabsch_rmsd

outd = Path(sys.argv[1])
summary = {}
for name, key in [("triatt_edge", "ab_attr_s"), ("t1_b8b", "ab_lever_s")]:
    p = outd / name / "ab.json"
    if not p.exists():
        summary[name] = {"error": "missing ab.json"}
        continue
    d = json.loads(p.read_text())
    ab = d.get(key, {})
    deltas = ab.get("delta", [])
    warm_deltas = deltas[1:] if len(deltas) > 1 else deltas
    on_w = ab.get("on", [])[1:]
    off_w = ab.get("off", [])[1:]
    folds = d.get("folds", [])
    clks_med = [f["aiclk"]["median"] for f in folds[2:] if f.get("aiclk", {}).get("median")]
    clks_min = [f["aiclk"]["min"] for f in folds[2:] if f.get("aiclk", {}).get("min")]
    loads = [float(f["loadavg"][0]) for f in folds[2:] if f.get("loadavg")]
    plddt_on = [f["plddt"] for f in folds[2:] if f["tag"].endswith("-on")]
    plddt_off = [f["plddt"] for f in folds[2:] if f["tag"].endswith("-off")]
    rec = {
        "n_warm_pairs": len(warm_deltas),
        "all_deltas": deltas,
        "warm_deltas": warm_deltas,
        "warm_delta_med": round(statistics.median(warm_deltas), 4) if warm_deltas else None,
        "on_med": round(statistics.median(on_w), 4) if on_w else None,
        "off_med": round(statistics.median(off_w), 4) if off_w else None,
        "on_spread": round(max(on_w) - min(on_w), 4) if on_w else None,
        "off_spread": round(max(off_w) - min(off_w), 4) if off_w else None,
        "aiclk_med": statistics.median(clks_med) if clks_med else None,
        "aiclk_min": min(clks_min) if clks_min else None,
        "load1_max": max(loads) if loads else None,
        "identical_cifs": ab.get("identical_cifs"),
        "plddt_on": round(statistics.median(plddt_on), 5) if plddt_on else None,
        "plddt_off": round(statistics.median(plddt_off), 5) if plddt_off else None,
    }
    if not ab.get("identical_cifs"):
        c_on = sorted((outd / name).glob("warm1-on_*.cif"))
        c_off = sorted((outd / name).glob("warm1-off_*.cif"))
        if c_on and c_off:
            a_on = read_atoms(c_on[0])
            a_off = read_atoms(c_off[0])
            ca_on = a_on[2]
            ca_off = a_off[2]
            rec["ca_rmsd_all"] = round(float(kabsch_rmsd(ca_on, ca_off)), 4)
            half = len(ca_on) // 2
            rec["ca_rmsd_copy1"] = round(float(kabsch_rmsd(ca_on[:half], ca_off[:half])), 4)
            rec["ca_rmsd_copy2"] = round(float(kabsch_rmsd(ca_on[half:], ca_off[half:])), 4)
    summary[name] = rec
(outd / "summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
PYEOF
echo "=== chain1_inner done rc1=$rc1 rc2=$rc2 $(date -u +%FT%TZ) ==="
exit $((rc1 || rc2))
