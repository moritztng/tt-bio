#!/bin/bash
# rfn-wh-t2-post-lut2-promote: single resumable prio-1 .103 multi-shape verification job for promoted WH `t2_wh_h3_m4`.
# Checks:
#   0. check_modes.py (WH 65 / BH 66)
#   1. Default-mode smokes (TT_BIO_LEVERS unset):
#      128 b8 normal, 256 b4 normal, 512 b1 normal, 336 b1 normal,
#      352 b4 normal vs 352 b4 --fast (assert bit-identical digest)
#   2. Single-chip 336 b4 default ON (TT_BIO_LEVERS unset) vs OFF (TT_BIO_LEVERS=-t2_wh_h3_m4)
#   3. Assertions (digests, saving >= 0.15 s/d, HiFi3 counts) + finite-CIF check (excluding inputs/*.cif)
set -uo pipefail
[ -f ~/japanfold/env.sh ] && . ~/japanfold/env.sh > /dev/null 2>&1
R=$HOME/rfn/rfn-wh-t2-post-lut2-promote
T=${TREE:?TREE unset}
CACHE=${CACHE:-$HOME/japanfold/cache}
OUT=$R/out/verify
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
    off) export TT_BIO_LEVERS="-t2_wh_h3_m4" ;;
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
    python "$T/perf/rfd4/wh_t2_post_lut2/fair_counted.py" $fflag \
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

# 1. Default-mode smokes (TT_BIO_LEVERS unset, WH 65)
smoke_one smoke_128_b8_normal "$R/specs/rfd4_S128.yaml" 8 1000 normal 600 || exit $?
smoke_one smoke_256_b4_normal "$R/specs/rfd4_S256.yaml" 4 1000 normal 600 || exit $?
smoke_one smoke_512_b1_normal "$R/specs/rfd4_S512.yaml" 1 1000 normal 600 || exit $?
smoke_one smoke_336_b1_normal "$S336"                    1 1000 normal 600 || exit $?
smoke_one smoke_352_b4_normal "$R/specs/rfd4_S352.yaml" 4 1000 normal 600 || exit $?
smoke_one smoke_352_b4_fast   "$R/specs/rfd4_S352.yaml" 4 1000 fast   600 || exit $?

# 2. Same-chip 336 b4 default ON vs TT_BIO_LEVERS=-t2_wh_h3_m4 OFF
on_d="$OUT/check_336_b4_on"
off_d="$OUT/check_336_b4_off"
if [ -f "$on_d/done" ] && [ -f "$off_d/done" ] && cmp -s "$on_d/chip" "$off_d/chip"; then
  say "SKIP check_336_b4 (done same chip)"
else
  run_one check_336_b4_on  "$S336" 4 1000 on  normal 600 || exit $?
  run_one check_336_b4_off "$S336" 4 1000 off normal 600 || exit $?
fi

# 3. Assertions + finite-CIF check
python3 - "$OUT" <<'PY' | tee "$OUT/verify_summary.json"
import json, math, re, sys
from pathlib import Path

out = Path(sys.argv[1])
def parse_run(name):
    d = out / name
    counts = {}
    cell_dir = d / "cell"
    if cell_dir.exists():
        for p in sorted(cell_dir.iterdir()):
            if p.is_file():
                m = re.findall(r"T2_POST_LUT2_COUNTS (\{.*\})", p.read_text(errors="replace"))
                if m:
                    counts = json.loads(m[-1])
    res = {}
    rj = d / "runs.jsonl"
    if rj.exists():
        rows = [json.loads(line) for line in rj.read_text().splitlines() if line.strip()]
        meas = [r for r in rows if r.get("phase") == "measure"]
        if meas:
            res = meas[-1]
    cifs = [p for p in d.rglob("*.cif") if "inputs" not in p.parts]
    atoms = 0
    bad = 0
    for p in cifs:
        cols = []
        in_loop = False
        for line in p.read_text(errors="replace").splitlines():
            s = line.strip()
            if s.startswith("_atom_site."):
                cols.append(s.split()[0])
                in_loop = True
            elif in_loop and s.startswith(("ATOM ", "HETATM ")):
                toks = s.split()
                try:
                    ix = cols.index("_atom_site.Cartn_x")
                    iy = cols.index("_atom_site.Cartn_y")
                    iz = cols.index("_atom_site.Cartn_z")
                    xyz = (float(toks[ix]), float(toks[iy]), float(toks[iz]))
                except Exception:
                    bad += 1
                    continue
                atoms += 1
                if not all(math.isfinite(v) for v in xyz):
                    bad += 1
    return {
        "chip": (d / "chip").read_text().strip() if (d / "chip").exists() else "?",
        "sigpoly_counts": counts.get("sigpoly_counts", {}),
        "mm_fid_counts": counts.get("mm_fid_counts", {}),
        "retile_calls": counts.get("retile_calls", 0),
        "fused_served": counts.get("fused_served", 0),
        "builds": counts.get("builds", []),
        "summary": res,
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

def digest_of(n):
    s = data[n]["summary"]
    return s.get("digest16") or s.get("digest", "")[:16]

def dsd_of(n):
    s = data[n]["summary"]
    return s.get("design_s_per_design") or (
        (s["design_s"] / s["batch"]) if ("design_s" in s and s.get("batch")) else None
    )

d_norm = digest_of("smoke_352_b4_normal")
d_fast = digest_of("smoke_352_b4_fast")
if not d_norm or d_norm != d_fast:
    fail.append(f"352 b4 normal vs fast digest mismatch: {d_norm!r} vs {d_fast!r}")

if data["check_336_b4_on"]["chip"] != data["check_336_b4_off"]["chip"]:
    fail.append("336 b4 ON/OFF chip mismatch")

on_fid = data["check_336_b4_on"]["mm_fid_counts"]
off_fid = data["check_336_b4_off"]["mm_fid_counts"]
if not any("HiFi3" in k and v > 0 for k, v in on_fid.items()):
    fail.append(f"336 b4 ON missing HiFi3: {on_fid}")
if any("HiFi3" in k and v > 0 for k, v in off_fid.items()):
    fail.append(f"336 b4 OFF unexpectedly ran HiFi3: {off_fid}")

on_dsd = dsd_of("check_336_b4_on")
off_dsd = dsd_of("check_336_b4_off")
delta_dsd = (on_dsd - off_dsd) if (on_dsd is not None and off_dsd is not None) else None
if delta_dsd is None or (-delta_dsd) < 0.15:
    fail.append(f"336 b4 saving below 0.15 s/d kill bar: on={on_dsd} off={off_dsd} delta={delta_dsd}")

total_cifs = sum(v["cif_count"] for v in data.values())
total_atoms = sum(v["atoms"] for v in data.values())
total_bad = sum(v["bad_atoms"] for v in data.values())
if total_bad != 0 or total_cifs == 0:
    fail.append(f"CIF check failed: cifs={total_cifs} bad={total_bad}")

print(json.dumps({
    "ok": not fail,
    "fail": fail,
    "delta_336_b4_design_s_per_design": delta_dsd,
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
