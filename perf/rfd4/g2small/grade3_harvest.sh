#!/usr/bin/env bash
# Pull Grade 3 off qb2 when it ends and grade it on pc, in one pass.
#
#   1. the same-card digest check: xcheck-1000 must reproduce Grade 2's base-1000 design digests,
#      otherwise the arm is not comparable to Grade 2's stored base legs and nothing is graded;
#   2. the official grade: quality.py --feature binder, bit-exact arm vs Grade 2's base arm, onto a
#      COPY of state/rfd4/QUALITY.json (--out is the doc quality.py loads, so grading into a fresh
#      path silently drops the calibrated seed floor);
#   3. the seed-split envelope of this arm at 128, for the same reading Grade 2 got.
set -uo pipefail
G=/home/moritz/.coworker/artifacts/rfn-bh-small/grade3
G2=/home/moritz/.coworker/artifacts/rfn-bh-small/grade2
WT=/home/moritz/.coworker/wt/rfn-bh-small
R=/home/ttuser/scratch/rfn-bh-small/grade3
[ -f "$G/SUMMARY.txt" ] && exit 0
timeout 20 ssh -o BatchMode=yes qb2 "tail -1 $R/grade3.log 2>/dev/null | grep -qE 'run_booked. exiting rc='" || exit 0
mkdir -p "$G"
timeout 600 rsync -a qb2:"$R/" "$G/" || exit 0

python3 - "$G" "$G2" <<'PY' > "$G/SUMMARY.txt" 2>&1
import json, pathlib, shutil, subprocess, sys
g, g2 = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
wt = pathlib.Path("/home/moritz/.coworker/wt/rfn-bh-small")
seeds = [1000, 1010, 1100, 1110]

def digests(leg, seed):
    p = leg / "runs.jsonl"
    for line in p.read_text().splitlines():
        r = json.loads(line)
        if r.get("phase") == "compile" and r.get("batch") == 16 and r.get("seed") == seed:
            return r["digest"], r["design_digests"], r.get("aiclk_mhz"), r.get("aiclk_min_mhz")
    return None, None, None, None

xd, xdd, xclk, xclkmin = digests(g / "xcheck-1000", 1000)
bd, bdd, bclk, bclkmin = digests(g2 / "base-1000", 1000)
same = xd == bd and xdd == bdd
print(f"same-card base digest check (seed 1000): {'IDENTICAL' if same else 'DIFFERENT'}")
print(f"  xcheck  {xd}  AICLK med {xclk} min {xclkmin}")
print(f"  grade2  {bd}  AICLK med {bclk} min {bclkmin}")
if not same:
    print("STOP: the base arm did not reproduce on this card, so the stored base legs are not a "
          "valid reference for this arm. No grade written.")
    raise SystemExit(0)

arms = g / "arms"
shutil.rmtree(arms, ignore_errors=True)
(arms / "bitexact").mkdir(parents=True)
(arms / "base").mkdir(parents=True)
for s in seeds:
    for cif in (g / f"bx-{s}/b16/compile-s{s}").glob("*.cif"):
        shutil.copy2(cif, arms / "bitexact" / cif.name)
    for cif in (g2 / f"base-{s}/b16/compile-s{s}").glob("*.cif"):
        shutil.copy2(cif, arms / "base" / cif.name)
print(f"arms: bitexact {len(list((arms/'bitexact').glob('*.cif')))}, "
      f"base {len(list((arms/'base').glob('*.cif')))}")

# Whole-arm digest comparison: a bit-exact arm needs no grade at all.
bits = []
for s in seeds:
    a, aa, *_ = digests(g / f"bx-{s}", s)
    b, bb, *_ = digests(g2 / f"base-{s}", s)
    bits.append((s, a == b, a, b))
for s, eq, a, b in bits:
    print(f"  seed {s}: {'IDENTICAL' if eq else 'MOVED'}  {a}  vs  {b}")
print(f"bit-exact on {sum(1 for _, eq, *_ in bits if eq)}/{len(bits)} seeds")

out = g / "grade3-bitexact-vs-base.json"
shutil.copy2("/home/moritz/.coworker/state/rfd4/QUALITY.json", out)
r = subprocess.run([sys.executable, str(wt / "perf/rfd4/quality.py"), "grade", "--feature", "binder",
                    "--allow-no-oracle", "--allow-unbound", "--tt", str(arms / "bitexact"),
                    "--ref", str(arms / "base"), "--label",
                    "V6 + bmm_res whole_ch + outer_residual WRITE_FLUSH (no BH minimal_matmul table), 128 b16 n=64",
                    "--out", str(out)], capture_output=True, text=True)
print(r.stdout.strip() or r.stderr.strip()[-800:])
d = json.load(out.open())["features"]["binder"]
print(f"verdict {d['verdict']}, failed {d['failed']}")
for k, v in d["metrics"].items():
    if v.get("n_tt") and "d" in v:
        print(f"  {k}: d={v['d']} p={v['p']} med {v['median_tt']} vs {v['median_ref']} "
              f"(delta {v['delta_median']}), inside_floor={v['inside_seed_floor']}, pass={v['pass']}")
    elif v.get("n_tt"):
        print(f"  {k}: {json.dumps({x: v[x] for x in v if not isinstance(v[x], (list, dict))})}")

subprocess.run([sys.executable, str(wt / "perf/rfd4/g2small/seedsplit_floor.py"),
                "--label", "Grade 3 bit-exact arm, pdl1-128, qb2 card 2", "--json",
                str(g / "seedsplit-bitexact-128.json")]
               + [a for s in seeds for a in ("--leg", str(g / f"bx-{s}/b16/compile-s{s}"))],
               capture_output=True, text=True)
env = json.load((g / "seedsplit-bitexact-128.json").open())["envelope"]["geom.radius_of_gyration"]
print(f"this arm's own seed-split envelope at 128: Rg d {env['d_min']}-{env['d_max']}, "
      f"median shift {env['delta_median_abs_min']}-{env['delta_median_abs_max']} A")
PY
echo "$(date -u +%FT%TZ) harvested + graded Grade 3 into $G" >> /home/moritz/.coworker/artifacts/rfn-bh-small/tick.log
