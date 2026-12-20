#!/usr/bin/env bash
# Grade 5 (rfn-bh-land): grade keepacc against ship, both arms measured on the landing tree on one
# card, so no stored reference is needed (main moved under Grade 3's legs).
#
#   1. the official grade: quality.py --feature binder, keepacc vs ship, onto a COPY of
#      state/rfd4/QUALITY.json (--out is the doc quality.py loads, so grading into a fresh path
#      silently drops the calibrated seed floor);
#   2. the keepacc arm's own seed-split envelope at 128, the reading every earlier grade got.
set -uo pipefail
G=/home/moritz/.coworker/artifacts/rfn-bh-land/grade5
WT=/home/moritz/.coworker/wt/rfn-bh-land
[ -f "$G/PULLED" ] || exit 0
[ -f "$G/SUMMARY.txt" ] && exit 0

python3 - "$G" "$WT" <<'PY' > "$G/SUMMARY.txt" 2>&1
import json, pathlib, shutil, subprocess, sys
g, wt = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
seeds = [1000, 1010, 1100, 1110]

def compile_run(leg, seed):
    p = leg / "runs.jsonl"
    if not p.exists():
        return {}
    for line in p.read_text().splitlines():
        r = json.loads(line)
        if r.get("phase") == "compile" and r.get("batch") == 16 and r.get("seed") == seed:
            return r
    return {}

arms = g / "arms"
shutil.rmtree(arms, ignore_errors=True)
(arms / "keepacc").mkdir(parents=True)
(arms / "ship").mkdir(parents=True)
for s in seeds:
    for pre, arm in (("ka", "keepacc"), ("sh", "ship")):
        for cif in (g / f"{pre}-{s}/b16/compile-s{s}").glob("*.cif"):
            shutil.copy2(cif, arms / arm / cif.name)
n_ka = len(list((arms / "keepacc").glob("*.cif")))
n_sh = len(list((arms / "ship").glob("*.cif")))
print(f"arms: keepacc {n_ka}, ship {n_sh} (both measured on the landing tree, qb2 card 2)")

for s in seeds:
    a, b = compile_run(g / f"ka-{s}", s), compile_run(g / f"sh-{s}", s)
    eq = a.get("digest") and a.get("digest") == b.get("digest")
    print(f"  seed {s}: {'IDENTICAL' if eq else 'MOVED'}  ka {str(a.get('digest'))[:16]} "
          f"vs sh {str(b.get('digest'))[:16]}  AICLK ka {a.get('aiclk_mhz')}/{a.get('aiclk_min_mhz')} "
          f"sh {b.get('aiclk_mhz')}/{b.get('aiclk_min_mhz')}")

out = g / "grade5-keepacc-vs-ship.json"
shutil.copy2("/home/moritz/.coworker/state/rfd4/QUALITY.json", out)
r = subprocess.run([sys.executable, str(wt / "perf/rfd4/quality.py"), "grade", "--feature", "binder",
                    "--allow-no-oracle", "--allow-unbound", "--tt", str(arms / "keepacc"),
                    "--ref", str(arms / "ship"), "--label",
                    "landing tree: V6 + BH minimal_matmul KEEPACC blocks vs ship, 128 b16 n=64",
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
                "--label", "Grade 5 keepacc arm, landing tree, pdl1-128, qb2 card 2", "--json",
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
echo "$(date -u +%FT%TZ) graded Grade 5 into $G" >> /home/moritz/.coworker/artifacts/rfn-bh-land/tick.log
