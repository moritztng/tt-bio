#!/usr/bin/env bash
# Pull Grade 4 off qb2 when it ends and grade it on pc, in one pass.
#
#   1. the reference gate: xcheck-bx-1000 must reproduce Grade 3's bx-1000 design digests, else the
#      keepacc legs are not comparable to Grade 3's stored shippable legs and nothing is graded;
#   2. the official grade: quality.py --feature binder, keepacc arm vs Grade 3's shippable arm,
#      onto a COPY of state/rfd4/QUALITY.json (--out is the doc quality.py loads, so grading into a
#      fresh path silently drops the calibrated seed floor);
#   3. the keepacc arm's own seed-split envelope at 128, the reading Grades 2 and 3 both got.
set -uo pipefail
G=/home/moritz/.coworker/artifacts/rfn-bh-small/grade4
G3=/home/moritz/.coworker/artifacts/rfn-bh-small/grade3
WT=/home/moritz/.coworker/wt/rfn-bh-small
R=/home/ttuser/scratch/rfn-bh-small/grade4
[ -f "$G/SUMMARY.txt" ] && exit 0
timeout 20 ssh -o BatchMode=yes qb2 "tail -1 $R/grade4.log 2>/dev/null | grep -qE 'run_booked. exiting rc='" || exit 0
mkdir -p "$G"
timeout 600 rsync -a qb2:"$R/" "$G/" || exit 0

python3 - "$G" "$G3" <<'PY' > "$G/SUMMARY.txt" 2>&1
import json, pathlib, shutil, subprocess, sys
g, g3 = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
wt = pathlib.Path("/home/moritz/.coworker/wt/rfn-bh-small")
seeds = [1000, 1010, 1100, 1110]

def digests(leg, seed):
    p = leg / "runs.jsonl"
    if not p.exists():
        return None, None, None, None
    for line in p.read_text().splitlines():
        r = json.loads(line)
        if r.get("phase") == "compile" and r.get("batch") == 16 and r.get("seed") == seed:
            return r["digest"], r["design_digests"], r.get("aiclk_mhz"), r.get("aiclk_min_mhz")
    return None, None, None, None

xd, xdd, xclk, xclkmin = digests(g / "xcheck-bx-1000", 1000)
bd, bdd, bclk, bclkmin = digests(g3 / "bx-1000", 1000)
same = xd is not None and xd == bd and xdd == bdd
print(f"reference gate, shippable arm seed 1000: {'IDENTICAL' if same else 'DIFFERENT'}")
print(f"  grade4 xcheck  {xd}  AICLK med {xclk} min {xclkmin}")
print(f"  grade3 bx      {bd}  AICLK med {bclk} min {bclkmin}")
if not same:
    print("STOP: today's tree does not reproduce Grade 3's shippable arm, so the stored legs are "
          "not a valid reference. No grade written.")
    raise SystemExit(0)

arms = g / "arms"
shutil.rmtree(arms, ignore_errors=True)
(arms / "keepacc").mkdir(parents=True)
(arms / "ship").mkdir(parents=True)
for s in seeds:
    for cif in (g / f"ka-{s}/b16/compile-s{s}").glob("*.cif"):
        shutil.copy2(cif, arms / "keepacc" / cif.name)
    for cif in (g3 / f"bx-{s}/b16/compile-s{s}").glob("*.cif"):
        shutil.copy2(cif, arms / "ship" / cif.name)
print(f"arms: keepacc {len(list((arms/'keepacc').glob('*.cif')))}, "
      f"ship {len(list((arms/'ship').glob('*.cif')))}")

bits = []
for s in seeds:
    a, _aa, aclk, _ = digests(g / f"ka-{s}", s)
    b, _bb, *_ = digests(g3 / f"bx-{s}", s)
    bits.append((s, a == b, a, b, aclk))
for s, eq, a, b, aclk in bits:
    print(f"  seed {s}: {'IDENTICAL' if eq else 'MOVED'}  {a}  vs  {b}  (AICLK med {aclk})")
print(f"bit-exact on {sum(1 for _, eq, *_ in bits if eq)}/{len(bits)} seeds")

out = g / "grade4-keepacc-vs-ship.json"
shutil.copy2("/home/moritz/.coworker/state/rfd4/QUALITY.json", out)
r = subprocess.run([sys.executable, str(wt / "perf/rfd4/quality.py"), "grade", "--feature", "binder",
                    "--allow-no-oracle", "--allow-unbound", "--tt", str(arms / "keepacc"),
                    "--ref", str(arms / "ship"), "--label",
                    "V6 + bmm_res whole_ch + OR WRITE_FLUSH + BH minimal_matmul KEEPACC blocks, 128 b16 n=64",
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
                "--label", "Grade 4 keepacc arm, pdl1-128, qb2 card 2", "--json",
                str(g / "seedsplit-keepacc-128.json")]
               + [a for s in seeds for a in ("--leg", str(g / f"ka-{s}/b16/compile-s{s}"))],
               capture_output=True, text=True)
try:
    env = json.load((g / "seedsplit-keepacc-128.json").open())["envelope"]["geom.radius_of_gyration"]
    print(f"this arm's own seed-split envelope at 128: Rg d {env['d_min']}-{env['d_max']}, "
          f"median shift {env['delta_median_abs_min']}-{env['delta_median_abs_max']} A")
except Exception as e:
    print(f"seed-split envelope unavailable: {e}")
PY
echo "$(date -u +%FT%TZ) harvested + graded Grade 4 into $G" >> /home/moritz/.coworker/artifacts/rfn-bh-small/tick.log
