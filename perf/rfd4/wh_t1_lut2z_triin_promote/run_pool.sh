#!/bin/bash
# rfn-wh-t1-lut2z-triin-promote: single resumable prio-1 .103 multi-shape verification job for promoted WH `t1_lut2z_ns`.
# Checks:
#   0. check_modes.py (WH 65 / BH 66)
#   1. Default-mode smokes (TT_BIO_LEVERS unset):
#      128 b8 normal, 256 b4 normal, 512 b1 normal, 336 b1 normal,
#      352 b4 normal vs 352 b4 --fast (assert bit-identical digest)
#      Confirm 512 b1 t1_or=True stays sp_sig=2 fgd=2 nostall=False and tri_in fits l1_gate (sp_sig=4 fgd=3 nostall=True).
#   2. Single-chip 336 b4 default ON (TT_BIO_LEVERS unset) vs OFF (TT_BIO_LEVERS=-t1_lut2z_ns)
#      Verify expected saving ~ -0.11 s/d (>= 0.08 s/d) and deterministic digests.
#   3. Finite-CIF check across all generated CIFs (excluding inputs/*.cif).
set -u
[ -f ~/japanfold/env.sh ] && . ~/japanfold/env.sh > /dev/null 2>&1
R=$HOME/rfn/rfn-wh-t1-lut2z-triin-promote
T=${TREE:?TREE unset}
CACHE=${CACHE:-$HOME/japanfold/cache}
OUT=$R/out/verify_stack65
mkdir -p "$OUT" "$R/specs" "$R/leases"
[ -L "$R/run_cell.sh" ] || ln -sf /home/ubuntu/spd/spd-orchestrator/run_cell.sh "$R/run_cell.sh"

S336=$T/perf/dsfix/fixtures/rfd4_S336.yaml
for t in 128 256 352 512; do
  b=$((t - 115))
  sed -e "s|\"221-221, |\"$b-$b, |" \
      -e "s|input: \.\./\.\./|input: $T/perf/|" \
      "$S336" > "$R/specs/rfd4_S$t.yaml"
done

say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$OUT/verify.log"; }
chip_tag() {
  python3 -c 'import json, os, sys; c = sys.argv[1]
print(c, json.load(open(os.path.expanduser("~/spd/galaxy/umd2node.json"))).get(c, "?"))' \
    "$CHIP" 2>/dev/null || echo "$CHIP ?"
}

clear_env() { unset TT_BIO_LEVERS; }

set_arm_env() {
  clear_env
  case "$1" in
    on) ;;
    off) export TT_BIO_LEVERS="-t1_lut2z_ns" ;;
    *) echo "unknown arm: $1" >&2; return 2 ;;
  esac
}

run_one() {  # tag spec batch seed arm mode(normal|fast) timeout_s
  local tag=$1 spec=$2 batch=$3 seed=$4 arm=$5 mode=$6 tmo=$7
  local d="$OUT/$tag"
  rm -rf "$d"; mkdir -p "$d"
  chip_tag > "$d/chip"
  set_arm_env "$arm" || return $?
  local fflag=""
  [ "$mode" = "fast" ] && fflag="--fast"
  say "RUN $tag chip=$CHIP arm=$arm mode=$mode batch=$batch seed=$seed env=$(env | grep '^TT_BIO_' | sort | tr '\n' ' ')"
  TREE=$T bash "$R/run_cell.sh" "$CHIP" "$d/cell" "$tmo" -- \
    env TT_BIO_CACHE="$CACHE" BOLTZ_CACHE="$CACHE" HF_HOME="$CACHE/huggingface" \
    PYTHONPATH="$T:$T/perf" \
    python "$T/perf/rfd4/wh_t1_lut2z_triin_promote/fair_counted.py" $fflag \
      --spec "$spec" --weights nvidia/RFD4-Proteina --part wh --shared-box \
      --max-foreign-cores 60 --batch "$batch" --batches 1 \
      --max-attempts 1 --seed "$seed" --out "$d"
  local rc=$?
  [ "$rc" = 0 ] && touch "$d/done"
  say "END $tag rc=$rc"
  return "$rc"
}

smoke_one() {
  local tag=$1
  [ -f "$OUT/$tag/done" ] && { say "SKIP $tag (done)"; return 0; }
  run_one "$tag" "$2" "$3" "$4" on "$5" "$6"
}

# 0. Card-free mode check
if [ ! -f "$OUT/check_modes.done" ]; then
  clear_env
  PYTHONPATH="$T" python3 "$T/perf/rfd4/wh_pair_ws/check_modes.py" > "$OUT/check_modes.json" || exit $?
  touch "$OUT/check_modes.done"
  say "PASS check_modes"
fi

# 1. Default-mode smokes (TT_BIO_LEVERS unset)
smoke_one smoke_128_b8_normal "$R/specs/rfd4_S128.yaml" 8 1000 normal 600 || exit $?
smoke_one smoke_256_b4_normal "$R/specs/rfd4_S256.yaml" 4 1000 normal 600 || exit $?
smoke_one smoke_512_b1_normal "$R/specs/rfd4_S512.yaml" 1 1000 normal 600 || exit $?
smoke_one smoke_336_b1_normal "$S336"                    1 1000 normal 600 || exit $?
smoke_one smoke_352_b4_normal "$R/specs/rfd4_S352.yaml" 4 1000 normal 600 || exit $?
smoke_one smoke_352_b4_fast   "$R/specs/rfd4_S352.yaml" 4 1000 fast   600 || exit $?

# 2. Same-chip 336 b4 default ON vs TT_BIO_LEVERS=-t1_lut2z_ns OFF
on_d="$OUT/check_336_b4_on"
off_d="$OUT/check_336_b4_off"
if [ -f "$on_d/done" ] && [ -f "$off_d/done" ] && cmp -s "$on_d/chip" "$off_d/chip"; then
  say "SKIP check_336_b4 (done same chip)"
else
  run_one check_336_b4_on  "$S336" 4 1000 on  normal 600 || exit $?
  run_one check_336_b4_off "$S336" 4 1000 off normal 600 || exit $?
fi

# 3. Assertions + finite-CIF check
PYTHONPATH="$T" python3 - "$OUT" <<'PY' | tee "$OUT/verify_summary.json"
import json, math, re, sys
from pathlib import Path

out = Path(sys.argv[1])


def parse_run(name):
    d = out / name
    log = (d / "cell" / "harness.log").read_text(errors="replace")
    m = re.findall(r"T1_LUT2Z_PROMOTE_COUNTS (\{.*\})", log)
    counts = json.loads(m[-1]) if m else {}
    warm = {}
    rj = d / "runs.jsonl"
    if rj.exists():
        rows = [json.loads(ln) for ln in rj.read_text(errors="replace").splitlines() if ln.strip()]
        meas = [r for r in rows if r.get("phase") == "measure"]
        warm = meas[-1] if meas else (rows[-1] if rows else {})
    cifs = [p for p in d.rglob("*.cif") if "inputs" not in p.parts]
    atoms = 0
    bad = 0
    for p in cifs:
        cols = []
        for line in p.read_text(errors="replace").splitlines():
            s = line.strip()
            if s.startswith("_atom_site."):
                cols.append(s.split(".")[1])
            elif s.startswith(("ATOM ", "HETATM ")):
                toks = s.split()
                try:
                    ix = cols.index("Cartn_x")
                    iy = cols.index("Cartn_y")
                    iz = cols.index("Cartn_z")
                    xyz = (float(toks[ix]), float(toks[iy]), float(toks[iz]))
                except Exception:
                    bad += 1
                    continue
                atoms += 1
                if not all(math.isfinite(v) for v in xyz):
                    bad += 1
    batch = int(warm.get("batch") or 0)
    ds = float(warm.get("design_s") or 0.0)
    ws = float(warm.get("wall_s") or 0.0)
    return {
        "chip": (d / "chip").read_text().strip() if (d / "chip").exists() else "?",
        "t1_or_stats": counts.get("t1_or_stats", []),
        "t1_stats": counts.get("t1_stats", []),
        "or_counts": counts.get("or_counts", {}),
        "t1_builds": counts.get("t1_builds", []),
        "batch": batch,
        "design_s": ds,
        "design_s_per_d": round(ds / batch, 4) if batch else 0.0,
        "wall_s": ws,
        "wall_s_per_d": round(ws / batch, 4) if batch else 0.0,
        "aiclk_mhz": warm.get("aiclk_mhz"),
        "aiclk_min_mhz": warm.get("aiclk_min_mhz"),
        "aiclk_samples": warm.get("aiclk_samples"),
        "power_w": warm.get("power_w"),
        "power_w_peak": warm.get("power_w_peak"),
        "digest": warm.get("digest", ""),
        "cif_count": len(cifs),
        "atoms": atoms,
        "bad_atoms": bad,
    }


names = [
    "smoke_128_b8_normal", "smoke_256_b4_normal", "smoke_512_b1_normal",
    "smoke_336_b1_normal", "smoke_352_b4_normal", "smoke_352_b4_fast",
    "check_336_b4_on", "check_336_b4_off",
]
data = {n: parse_run(n) for n in names}
fail = []
if data["check_336_b4_on"]["chip"] != data["check_336_b4_off"]["chip"]:
    fail.append("336 b4 ON/OFF chip mismatch")
on_b = data["check_336_b4_on"]["t1_builds"]
off_b = data["check_336_b4_off"]["t1_builds"]
on_tri_in = [b for b in on_b if not b.get("t1_or") and not b.get("stats")]
off_tri_in = [b for b in off_b if not b.get("t1_or") and not b.get("stats")]
if not on_tri_in or not all(b.get("sp_sig") == 4 and b.get("fgd") == 3 and b.get("nostall") is True for b in on_tri_in):
    fail.append(f"336 b4 ON tri_in did not engage sp_sig=4 fgd=3 nostall=True: {on_tri_in}")
if any(b.get("sp_sig") == 4 for b in off_tri_in):
    fail.append(f"336 b4 OFF still engaged sp_sig=4: {off_tri_in}")
saving_s_d = data["check_336_b4_off"]["design_s_per_d"] - data["check_336_b4_on"]["design_s_per_d"]
if saving_s_d < 0.08:
    fail.append(f"336 b4 saving below kill bar: {saving_s_d:.4f} s/d < 0.08")
d_norm = data["smoke_352_b4_normal"]["digest"]
d_fast = data["smoke_352_b4_fast"]["digest"]
if not d_norm or d_norm != d_fast:
    fail.append(f"352 b4 normal vs --fast digest mismatch: {d_norm} vs {d_fast}")
b512 = data["smoke_512_b1_normal"]["t1_builds"]
b512_or = [b for b in b512 if b.get("t1_or")]
b512_in = [b for b in b512 if not b.get("t1_or") and not b.get("stats")]
if not b512_or or any(b.get("sp_sig") != 2 or b.get("fgd") != 2 or b.get("nostall") is not False for b in b512_or):
    fail.append(f"512 b1 t1_or=True did not stay sp_sig=2 fgd=2 nostall=False: {b512_or}")
if not b512_in or any(b.get("sp_sig") != 4 or b.get("fgd") != 3 or b.get("nostall") is not True for b in b512_in):
    fail.append(f"512 b1 tri_in did not engage sp_sig=4 fgd=3 nostall=True: {b512_in}")
total_cifs = sum(v["cif_count"] for v in data.values())
total_atoms = sum(v["atoms"] for v in data.values())
total_bad = sum(v["bad_atoms"] for v in data.values())
if total_bad != 0 or total_cifs == 0:
    fail.append(f"CIF check failed: cifs={total_cifs} bad={total_bad}")
print(json.dumps({
    "ok": not fail,
    "fail": fail,
    "saving_336_b4_s_d": round(saving_s_d, 4),
    "wall_saving_336_b4_s_d": round(data["check_336_b4_off"]["wall_s_per_d"] - data["check_336_b4_on"]["wall_s_per_d"], 4),
    "total_cifs": total_cifs,
    "total_atoms": total_atoms,
    "total_bad": total_bad,
    "runs": data,
}, indent=2, sort_keys=True))
sys.exit(1 if fail else 0)
PY
rc=$?
[ "$rc" = 0 ] || exit "$rc"
touch "$OUT/ALL_DONE"
say "ALL_DONE"
