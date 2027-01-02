"""SPD accuracy harness: grade an arm against a base arm on the ground-truth set, per the SPD charter's bars.

    ~/pfm-accuracy-data/venv/bin/python perf/spd/grade.py RUN_DIR [RUN_DIR ...] --base exact --test lpx \
        --mode normal|fast [--data ~/spd-data] [--out report.md]

Folds come from bench.py run over the accuracy inputs (the 11 PDB ids of perf/pfm_accuracy/set.tsv, or the same
complexes cropped to 512 or 256 tokens in set512.tsv / set256.tsv, ids <PDB>_512 / <PDB>_256), 4+ seeds,
on as many chips as you like:
    bench.py --out RUN/<arm>/c<chip> --chip N --arm <spec> --inputs 9TH6,9W89,... --seed 101 --warm 3
Every RUN_DIR holding a bench.jsonl is read; records are grouped by (arch, arm), so one call grades WH and BH.

Per prediction, against the deposited structure (score.py from pfm-accuracy: DockQ v2, iRMSD, LRMSD = binder
RMSD after target fit, TM) plus CA-lDDT of the complex (global, 15 A inclusion, 0.5/1/2/4 A thresholds).
Docking metrics use the top-ranked sample of a fold (what a user keeps); CA-lDDT and pLDDT are the mean over
its samples, which halves their sampling noise.

FLOOR (A/A, base arm only): |base(s) - base(s')| over seed pairs, per metric, and the pose deviation between those
top poses (CA RMSD after a whole-complex fit, resolved residues only). What re-running the base with another seed
moves; every test delta is read against it.
PAIRED: test(s) - base(s), same seed; averaged per complex over seeds, then a percentile bootstrap over complexes
(20,000 resamples) for the 95 % interval. Same-seed pose deviation test vs base is quoted in A beside the floor,
pooled and again on the REPRODUCIBLE SUBSET: the complexes whose own A/A pose median is within the kill bar, with
N of the total. A pooled median over a panel holding multi-pose complexes measures the panel, not the lever.

Inputs outside the 11-set (size ladder, c730, PopVax: no deposited structure) get a NO-TRUTH table: the test's top
pose against the base's at the same seed (CA RMSD, CA-lDDT with the base as reference, pLDDT delta) beside the same
numbers for base seed pairs. So a speed run's own folds grade the lever at 256-1536 tokens; it does not enter the verdict.

Verdict, from state/spd/CHARTER.md:
  normal  every fold finite and present; DockQ, CA-lDDT, TM, pLDDT, ipTM intervals reach 0 or lie on the better
          side, LRMSD's likewise (lower is better); pLDDT and ipTM fail only on a measurable drop beyond
          CONF_TOL: mean < -CONF_TOL with the CI excluding 0 (ipTM's seed noise alone moves a null lever's mean
          past 0.005, and a CI-only test would fail a resolved 1e-4 shift)
          (orchestrator 2026-10-09: 44 near-deterministic pairs resolve a 1e-4 shift, which is no accuracy loss);
          median same-seed pose deviation <= max(0.60 A kill bar,
          this arch's A/A seed floor median) (orchestrator 2026-10-08: on the 11-set a re-seed moves the top pose
          0.82 A, so the bar as written would fail a re-seed)
  fast    every fold finite; mean paired CA-lDDT and pLDDT drop each <= 0.03; no complex loses > 0.05 pLDDT
          (confidence collapse); docking success (DockQ >= 0.23, top pose) at most 5 points below base
  Either: fewer than 4 paired seeds, or a complex missing from one arm, is INSUFFICIENT, never PASS. A test arm that
  matches base bit for bit with no test-only lever latch serving is INVALID: nothing shows its lever ran.
"""
import argparse, itertools, json, os, statistics, sys, tempfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import gemmi
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "pfm_accuracy"))
from score import ca, chains, kabsch, score  # noqa: E402

# The 11-set and the same complexes cropped to 512 or 256 tokens (make_inputs.py --truth): each is a verdict set.
SET = {l.split("\t")[0]: l.split("\t")[1:3] for t in sorted((HERE.parent / "pfm_accuracy").glob("set*.tsv"))
       for l in t.read_text().splitlines()[1:]}
KILL_BAR = 0.60
CONF_TOL = 0.005  # normal: tolerated mean pLDDT / ipTM drop (fast bar is 0.03)
SUCCESS = 0.23



def _default_jobs():
    """Cores - 2, but never more workers than the free memory carries: a large-complex worker holds ~1.5-2 GB, and on
    2026-10-10 two runs at cores - 2 = 10 workers each took pc (30 GB, no swap) into the OOM killer until it hung."""
    env = os.environ.get("SPD_GRADE_JOBS")
    if env:
        return max(1, int(env))
    cores = max(1, (os.cpu_count() or 2) - 2)
    try:
        avail_kb = next(int(l.split()[1]) for l in open("/proc/meminfo") if l.startswith("MemAvailable:"))
        return max(1, min(cores, int(avail_kb / (2.5 * 1024 * 1024))))
    except (OSError, StopIteration, ValueError):
        return min(cores, 4)

def lddt_ca(P, Q):
    dq = np.linalg.norm(Q[:, None] - Q[None], axis=-1)
    dp = np.linalg.norm(P[:, None] - P[None], axis=-1)
    m = (dq < 15.0) & ~np.eye(len(Q), dtype=bool)
    diff = np.abs(dp - dq)[m]
    return float(np.mean([(diff < t).mean() for t in (0.5, 1.0, 2.0, 4.0)]))


def ref_keys(ref, pdb):
    return [set(c) for c in chains(ref, SET[pdb])]


def pose_ca(cif, keys):
    """CA coordinates of both chains on the reference-resolved residues, concatenated (None if any is absent)."""
    p = chains(cif)
    try:
        return np.vstack([ca(p[i], sorted(keys[i])) for i in range(2)])
    except (KeyError, IndexError):
        return None


def rmsd(P, Q):
    R, t = kabsch(P, Q)
    return float(np.sqrt(((P @ R + t - Q) ** 2).sum(-1).mean()))


def score_one(job):
    cif, ref, pdb = job
    with tempfile.TemporaryDirectory() as tmp:
        s = score(cif, ref, SET[pdb], tmp, 0)
    p, r = chains(cif), chains(ref, SET[pdb])
    keys = [sorted(set(pc) & set(rc)) for pc, rc in zip(p, r)]
    P = np.vstack([ca(p[i], keys[i]) for i in range(2)])
    Q = np.vstack([ca(r[i], keys[i]) for i in range(2)])
    s["lddt_ca"] = lddt_ca(P, Q)
    return cif, {k: float(v) for k, v in s.items()}


def all_ca(cif):
    """(chain, label_seq) -> CA position over every polymer chain; the no-truth inputs have more than two."""
    st = gemmi.read_structure(str(cif))
    st.setup_entities()
    return {(ch.name, r.label_seq): np.array(r["CA"][0].pos.tolist()) for ch in st[0] for r in ch.get_polymer()
            if r.label_seq is not None and r.find_atom("CA", "*")}


def self_pair(x, y):
    """Top pose x against top pose y: CA RMSD after a fit, and CA-lDDT of x with y as the reference."""
    k = sorted(set(x) & set(y))
    P, Q = np.array([x[i] for i in k]), np.array([y[i] for i in k])
    return rmsd(P, Q), lddt_ca(P, Q)


def boot(vals, n=20000, seed=0):
    v = np.asarray(vals, float)
    rng = np.random.default_rng(seed)
    m = v[rng.integers(0, len(v), (n, len(v)))].mean(1)
    return float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def no_truth(free, failed, a):
    """Inputs without a deposited structure (the size ladder, c730, PopVax): the test arm's top pose against the
    base's at the same seed, beside what a re-seed of the base moves. Informational; the verdict is the 11-set's.

    A re-seed can move a fold far less than its own samples differ: on l1536 (OF3, 10-23) the base re-seeded at 0.8 A
    while one fold's five samples spread 18 A, so a test top pose 13-17 A away read as wrong when one of its samples
    matched the base top pose better than the base's own did. In-fold is the base's other samples against its top
    pose; best is the test's closest sample to it. A test whose best sits at or above in-fold is inside the base's
    sample distribution."""
    poses = {k: [all_ca(c) for c in f["cifs"]] for k, f in free.items()}
    top = {k: (poses[k][0], statistics.mean(c["plddt"] for c in f["conf"])) for k, f in free.items()}
    out = [f"## No ground truth: {a.test} vs {a.base} top pose, same seed (A/A = {a.base} across seeds)\n",
           "| arch | input | A/A pairs | A/A CA RMSD med (A) | A/A CA-lDDT med | paired | CA RMSD med / max (A) | "
           "CA-lDDT med / min | in-fold CA-lDDT med | best-sample CA-lDDT med | pLDDT delta mean | failed |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for arch, inp in sorted({(k[0], k[2]) for k in top}):
        B = {k[3]: v for k, v in top.items() if k[0] == arch and k[2] == inp and k[1] == a.base}
        T = {k[3]: v for k, v in top.items() if k[0] == arch and k[2] == inp and k[1] == a.test}
        aa = [self_pair(B[s1][0], B[s2][0]) for s1, s2 in itertools.combinations(sorted(B), 2)]
        pr = [self_pair(T[s][0], B[s][0]) for s in sorted(set(B) & set(T))]
        dp = [T[s][1] - B[s][1] for s in sorted(set(B) & set(T))]
        kb = lambda s, t: poses[(arch, t, inp, s)]  # noqa: E731
        inf = [self_pair(x, kb(s, a.base)[0])[1] for s in B for x in kb(s, a.base)[1:]]
        best = [max(self_pair(x, B[s][0])[1] for x in kb(s, a.test)) for s in sorted(set(B) & set(T))]
        md = lambda v: f"{statistics.median(v):.3f}" if v else "-"  # noqa: E731
        nf = sum(1 for k in failed if k[0] == arch and k[2] == inp)
        f = lambda v, i, g: f"{g([x[i] for x in v]):.3f}" if v else "-"
        out.append(f"| {arch} | {inp} | {len(aa)} | {f(aa, 0, statistics.median)} | {f(aa, 1, statistics.median)} | "
                   f"{len(pr)} | {f(pr, 0, statistics.median)} / {f(pr, 0, max)} | {f(pr, 1, statistics.median)} / "
                   f"{f(pr, 1, min)} | {md(inf)} | {md(best)} | {f'{statistics.mean(dp):+.4f}' if dp else '-'} | {nf} |")
    return "\n".join(out) + "\n"


def lost_reach(reps, arch, base, test):
    """Levers whose kernels the test arm never ran though it was meant to: one served in `base` and refused or
    blocked in `test` (a refusal latched it off for the fold), or one named only in `test` that latches and never
    served. gfc 10-20 read PASS while its test arm ran neither dit_fc123g nor dit_shard: fc12g raised at 5 samples.
    A latch the test arm never reached is not lost: the lever under test replaced its path (bnwg 10-23,
    transition_ws retires the row-blocked FC1 and its l1_out latch with it)."""
    served, tried = {base: defaultdict(int), test: defaultdict(int)}, defaultdict(int)
    named, seen = {base: set(), test: set()}, set()
    for r in reps:
        if r["arch"] != arch:
            continue
        named[r["arm"]] |= set(filter(None, (r.get("arm_env") or {}).get("TT_BIO_LEVERS", "").split("+")))
        for k, v in (r.get("latches") or {}).items():
            seen.add(k)
            served[r["arm"]][k] += v.get("served", 0)
            if r["arm"] == test:
                tried[k] += v.get("refused", 0) + v.get("blocked", 0)
    lost = [f"{k} served {v} in {base}, 0 in {test} ({tried[k]} refused or blocked)"
            for k, v in served[base].items() if v and not served[test][k] and tried[k]]
    lost += [f"{k} (only in {test}) never served" for k in sorted(named[test] - named[base])
             if k in seen and not served[test][k]]
    return lost


def no_op(reps, arch, base, test):
    """A test arm whose every same-seed fold is digest-identical to base, with no test-only lever latch serving,
    never showed that its lever ran. ge 11-19 read PASS on 88 identical folds: bench opened the chip without a trace
    region, so edm_device (traced rollout only) never engaged. A bit-exact lever that did run passes: its test-only
    latch served (trimul_t1_lnpass). Returns the reason, or None."""
    dig = {b: {} for b in (base, test)}
    named, served_t = {base: set(), test: set()}, defaultdict(int)
    for r in reps:
        if r["arch"] != arch or r["err"] or not r.get("digest"):
            continue
        dig[r["arm"]][(r["input"], r["seed"])] = r["digest"]
        named[r["arm"]] |= set(filter(None, (r.get("arm_env") or {}).get("TT_BIO_LEVERS", "").split("+")))
        if r["arm"] == test:
            for k, v in (r.get("latches") or {}).items():
                served_t[k] += v.get("served", 0)
    paired = set(dig[base]) & set(dig[test])
    if not paired or any(dig[base][k] != dig[test][k] for k in paired):
        return None
    if any(served_t[k] for k in named[test] - named[base]):
        return None
    return (f"{test} reproduced {base} bit for bit on all {len(paired)} paired folds and no test-only lever latch "
            f"served: the lever never showed it ran (check the arm's env, trace region and latches)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--base", default="exact")
    ap.add_argument("--test", required=True)
    ap.add_argument("--mode", required=True, choices=["normal", "fast"])
    ap.add_argument("--data", type=Path, default=Path("~/spd-data").expanduser())
    ap.add_argument("--out", type=Path)
    ap.add_argument("--min-seeds", type=int, default=4, help="charter: 4; lower only to test the harness")
    ap.add_argument("--expect-test-levers", default=None,
                    help="refuse unless the test arm folded under exactly this TT_BIO_LEVERS spec")
    ap.add_argument("--jobs", type=int, default=_default_jobs(),
                    help="worker processes (default: cores - 2, capped so each worker gets ~2.5 GB of the memory "
                         "available now; SPD_GRADE_JOBS overrides)")
    a = ap.parse_args()

    reps = []
    for d in a.runs:
        for f in [d] if d.is_file() else d.rglob("bench.jsonl"):
            for line in f.read_text().splitlines():
                r = json.loads(line)
                if r.get("ev") == "rep" and r["arm"] in (a.base, a.test):
                    reps.append(dict(r, _dir=f.parent))
    folds, free, failed, free_failed = {}, {}, [], []
    for r in reps:
        key = (r["arch"], r["arm"], r["input"], r["seed"])
        # A one-sample fold has nothing to rank, so the engine leaves metrics["all_runs"] (-> samples_conf) empty
        # and reports that sample in conf. It is the fold's only pose, hence rank 0: read it from conf.
        sc = r.get("samples_conf")
        if not sc and r.get("samples") == 1 and len(r.get("conf") or []) == 1:
            sc = [dict(r["conf"][0], rank=0)]
        if r["err"] or not r["finite"] or not sc:
            (failed if r["input"] in SET else free_failed).append(key); continue
        sd = Path(r["struct_dir"])
        sd = sd if sd.exists() else r["_dir"] / sd.name  # a run copied off its box
        cifs = [sd / (f"{r['input']}.cif" if k == 0 else f"{r['input']}_model_{k}.cif")
                for k in range(len(sc))]
        (folds if r["input"] in SET else free)[key] = dict(cifs=cifs, conf=sc)
    failed = [k for k in failed if k not in folds]  # a rerun that finished supersedes a crashed attempt

    # Score every sample once; cache next to the data so a re-grade costs nothing.
    cache_f = a.data / "grade_cache.json"
    # Rows grade at once against one data dir: read what parses (an older non-atomic write could leave a tail) and
    # replace the file atomically below, so a concurrent reader never sees half of it.
    cache = json.JSONDecoder().raw_decode(cache_f.read_text())[0] if cache_f.exists() else {}
    jobs = [(str(c), str(a.data / "ref" / f"{k[2]}.cif"), k[2]) for k, f in folds.items() for c in f["cifs"]
            if str(c) not in cache]
    with ProcessPoolExecutor(a.jobs) as ex:
        for cif, s in ex.map(score_one, jobs, chunksize=2):
            cache[cif] = s
    tmp = cache_f.with_name(f"{cache_f.name}.{os.getpid()}")
    tmp.write_text(json.dumps(cache))
    os.replace(tmp, cache_f)

    refkeys = {p: ref_keys(a.data / "ref" / f"{p}.cif", p) for p in {k[2] for k in folds}}
    fold_m = {}
    for k, f in folds.items():
        s = [cache[str(c)] for c in f["cifs"]]
        top = s[0]  # rank 0 = highest confidence_score
        fold_m[k] = dict(dockq=top["dockq"], irmsd=top["irmsd"], lrmsd=top["lrmsd"], tm=top["tm_complex"],
                         iptm=f["conf"][0]["iptm"], lddt_ca=statistics.mean(x["lddt_ca"] for x in s),
                         plddt=statistics.mean(c["plddt"] for c in f["conf"]),
                         top_ca=pose_ca(f["cifs"][0], refkeys[k[2]]))

    M = ["dockq", "lddt_ca", "tm", "lrmsd", "irmsd", "plddt", "iptm"]
    LOWER_BETTER = {"lrmsd", "irmsd"}
    # An arm NAME is not an arm. bxf-esmf 12-18: a leg launched as `--arm g2` (no `L=`) and a leg
    # launched as `--arm g2:L=-trimul_sig_lut2` write the same out dir under the same arm name, and
    # bench.jsonl is append-mode, so the report read \"g2 vs g0\" while every scored fold was the
    # model default, digest for digest against the g1 leg it was meant to repair. `no_op` cannot see
    # it: the void arm differs from the BASE just fine. So print the lever spec each arm actually
    # folded under, and refuse a leg whose reps disagree about it.
    spec = defaultdict(set)
    for r in reps:
        spec[r["arm"]].add((r.get("arm_env") or {}).get("TT_BIO_LEVERS", ""))
    mixed = {k: sorted(v) for k, v in spec.items() if len(v) > 1}
    if mixed:
        sys.exit(f"arm spec is not constant within an arm: {mixed}. Two launchers wrote one run dir; "
                 f"score each arm from its own dir.")
    if a.expect_test_levers is not None and a.expect_test_levers not in spec.get(a.test, {""}):
        sys.exit(f"test arm {a.test} folded under TT_BIO_LEVERS={sorted(spec.get(a.test, {}))!r}, "
                 f"not the expected {a.expect_test_levers!r}: the arm never carried its lever spec.")

    def _spec(arm):
        v = sorted(spec.get(arm, set()))
        return v[0] if v and v[0] else "(model default, TT_BIO_LEVERS unset)"

    out = [f"# grade: {a.test} vs {a.base}, {a.mode} mode\n",
           f"Arms: base {a.base} under {_spec(a.base)}; test {a.test} under {_spec(a.test)}\n",
           f"Records: {len(reps)} reps from {len(a.runs)} run dirs; failed/non-finite folds: {len(failed)}"
           + (f" {sorted(set(failed))[:12]}" if failed else "") + "\n"]
    verdicts = {}
    for arch in sorted({k[0] for k in fold_m}):
        B = {(k[2], k[3]): v for k, v in fold_m.items() if k[0] == arch and k[1] == a.base}
        T = {(k[2], k[3]): v for k, v in fold_m.items() if k[0] == arch and k[1] == a.test}
        pdbs = sorted({p for p, _ in B} | {p for p, _ in T})
        paired = sorted(set(B) & set(T))
        seeds = sorted({s for _, s in paired})
        P = out.append
        P(f"## {arch}\n")
        P(f"Complexes {len(pdbs)}; paired folds {len(paired)}; paired seeds per complex: "
          + ", ".join(f"{p} {sum(1 for q, _ in paired if q == p)}" for p in pdbs) + "\n")

        # A/A floor of the base arm.
        P(f"### FLOOR (A/A, {a.base} seed vs seed, median / mean of |diff|)\n")
        floor, pose_floor, pose_floor_by = {}, [], defaultdict(list)
        for p in pdbs:
            ss = sorted(s for q, s in B if q == p)
            for s1, s2 in itertools.combinations(ss, 2):
                for m in M:
                    floor.setdefault(m, []).append(abs(B[(p, s1)][m] - B[(p, s2)][m]))
                x, y = B[(p, s1)]["top_ca"], B[(p, s2)]["top_ca"]
                if x is not None and y is not None:
                    pose_floor.append(rmsd(x, y))
                    pose_floor_by[p].append(rmsd(x, y))
        P("| metric | n pairs | median | mean |\n|---|---|---|---|")
        for m in M:
            v = floor.get(m, [])
            if v:
                P(f"| {m} | {len(v)} | {statistics.median(v):.4f} | {statistics.mean(v):.4f} |")
        if pose_floor:
            P(f"| top-pose CA RMSD (A) | {len(pose_floor)} | {statistics.median(pose_floor):.3f} | "
              f"{statistics.mean(pose_floor):.3f} |")
        P("")

        # Paired test - base.
        P(f"### PAIRED ({a.test} - {a.base}, same seed; mean over complexes [95 % bootstrap CI])\n")
        per = defaultdict(dict)
        for m in M:
            for p in pdbs:
                d = [T[(p, s)][m] - B[(p, s)][m] for q, s in paired if q == p]
                if d:
                    per[m][p] = statistics.mean(d)
        res = {m: boot(list(per[m].values())) for m in M if len(per[m]) >= 2}
        P("| metric | mean delta | 95 % CI | better side |\n|---|---|---|---|")
        for m, (mu, lo, hi) in res.items():
            P(f"| {m} | {mu:+.4f} | [{lo:+.4f}, {hi:+.4f}] | {'lower' if m in LOWER_BETTER else 'higher'} |")
        dev = [rmsd(T[k]["top_ca"], B[k]["top_ca"]) for k in paired
               if T[k]["top_ca"] is not None and B[k]["top_ca"] is not None]
        succ_b = sum(B[k]["dockq"] >= SUCCESS for k in paired)
        succ_t = sum(T[k]["dockq"] >= SUCCESS for k in paired)
        n = max(len(paired), 1)
        if dev:
            P(f"\nSame-seed top-pose deviation {a.test} vs {a.base}: median {statistics.median(dev):.3f} A, max "
              f"{max(dev):.3f} A (n={len(dev)}); A/A seed floor median "
              f"{statistics.median(pose_floor) if pose_floor else float('nan'):.3f} A; kill bar {KILL_BAR} A.")
        P(f"Docking success (DockQ >= {SUCCESS}, top pose): {a.base} {succ_b}/{n} = {100 * succ_b / n:.1f} %, "
          f"{a.test} {succ_t}/{n} = {100 * succ_t / n:.1f} %.")
        pl_drop = {p: -per["plddt"][p] for p in per["plddt"]}
        P(f"Per-complex mean pLDDT change: " + ", ".join(f"{p} {-v:+.3f}" for p, v in sorted(pl_drop.items())))
        P(f"Per-complex mean DockQ change: " + ", ".join(f"{p} {v:+.3f}" for p, v in sorted(per["dockq"].items())))
        far = sorted(((rmsd(T[k]["top_ca"], B[k]["top_ca"]), k) for k in paired
                      if T[k]["top_ca"] is not None and B[k]["top_ca"] is not None), reverse=True)[:3]
        P("Largest same-seed pose deviations: " + ", ".join(f"{p} seed {s} {d:.2f} A" for d, (p, s) in far) + "\n")

        # Reproducible subset (orchestrator 2026-12-18): a pooled median over a panel whose own members move
        # several Angstrom when rerun against themselves measures the panel, not the lever. Re-read the same-seed
        # deviation on the complexes whose own A/A pose median is within the kill bar. The A/A arm picks the
        # subset, never the test, and N is always on the page beside the pooled number.
        # A run whose poses did not load (no struct_dir, a truncated pulled tree, --no-coords) leaves
        # dev and the A/A floor empty, and every line of the pose read below medians over them. Say so
        # once and skip the section: crashing mid-report reads as "the lever failed the grade" when the
        # fault is upstream of the grade. 2026-12-18, bxf-ddev2.
        repro = {p: statistics.median(v) for p, v in pose_floor_by.items() if v}
        if not dev or not repro:
            P(f"POSE READ UNAVAILABLE: {len(dev)} paired folds carry both poses and {len(repro)} "
              f"complexes have an A/A pose floor, so the same-seed pose read is skipped. Check that "
              f"both run dirs still hold their struct_* directories and that bench.jsonl records "
              f"struct_dir.\n")
        else:
            keep = {p for p, d in repro.items() if d <= KILL_BAR}
            sub = [rmsd(T[k]["top_ca"], B[k]["top_ca"]) for k in paired if k[0] in keep
                   and T[k]["top_ca"] is not None and B[k]["top_ca"] is not None]
            # Per complex, the lever's same-seed move beside that complex's own re-seed move. Scale-free, nothing
            # chosen by hand: a complex that is stable against itself and moves under the test is the leak this read
            # is looking for.
            dev_by = defaultdict(list)
            for k in paired:
                if T[k]["top_ca"] is not None and B[k]["top_ca"] is not None:
                    dev_by[k[0]].append(rmsd(T[k]["top_ca"], B[k]["top_ca"]))
            P(f"| complex | A/A pose median (A) | {a.test} vs {a.base} same-seed median (A) | ratio |"
              "\n|---|---|---|---|")
            over = []
            for p in sorted(repro):
                d = statistics.median(dev_by[p]) if dev_by.get(p) else float("nan")
                P(f"| {p} | {repro[p]:.2f} | {d:.2f} | {d / repro[p]:.2f} |")
                if d > repro[p]:
                    over.append(p)
            P(f"\nComplexes whose same-seed deviation exceeds their OWN A/A re-seed deviation: "
              f"{len(over)} of {len(repro)}" + (f" {sorted(over)}" if over else "") + ".")
            if sub:
                P(f"REPRODUCIBLE SUBSET (own A/A median <= {KILL_BAR} A): {len(keep)} of {len(pdbs)} complexes "
                  f"{sorted(keep)}, {len(sub)} of {len(dev)} paired folds. Same-seed deviation on it: median "
                  f"{statistics.median(sub):.3f} A, max {max(sub):.3f} A, against pooled median "
                  f"{statistics.median(dev):.3f} A and kill bar {KILL_BAR} A.\n")
            else:
                P(f"REPRODUCIBLE SUBSET (own A/A median <= {KILL_BAR} A): EMPTY, 0 of {len(pdbs)} complexes. The "
                  f"lowest per-complex A/A median on this panel is {min(repro.values()):.2f} A, so the {KILL_BAR} A "
                  f"bar is below what the panel reproduces against itself on EVERY complex and no lever can be read "
                  f"against it here. Pooled median {statistics.median(dev):.3f} A; use the per-complex ratios "
                  f"above.")
                # Fall back to the most reproducible complexes the panel actually has, at a threshold fixed in code
                # (2x the kill bar) so the subset is never picked by which complexes flatter the test.
                keep2 = {q for q, d in repro.items() if d <= 2 * KILL_BAR}
                sub2 = [rmsd(T[k]["top_ca"], B[k]["top_ca"]) for k in paired if k[0] in keep2
                        and T[k]["top_ca"] is not None and B[k]["top_ca"] is not None]
                if sub2:
                    P(f"MOST REPRODUCIBLE SUBSET (own A/A median <= {2 * KILL_BAR} A, 2x the bar, threshold fixed "
                      f"in code): {len(keep2)} of {len(pdbs)} complexes {sorted(keep2)}, {len(sub2)} of {len(dev)} "
                      f"paired folds. Same-seed deviation on it: median {statistics.median(sub2):.3f} A, max "
                      f"{max(sub2):.3f} A, against the {KILL_BAR} A kill bar.")
                P("")

        # Verdict.
        why = []
        missing = [p for p in pdbs if not any(q == p for q, _ in paired)]
        lost = lost_reach(reps, arch, a.base, a.test)
        idle = no_op(reps, arch, a.base, a.test)
        if lost or idle:
            v = "INVALID"
            why.extend(lost or [idle])
        elif missing or len(seeds) < a.min_seeds or any(k[0] == arch for k in failed):
            v = "INSUFFICIENT"
            why.append(f"missing complexes {missing}" if missing else "")
            why.append(f"{len(seeds)} paired seeds (< {a.min_seeds})" if len(seeds) < a.min_seeds else "")
            why.append(f"{sum(k[0] == arch for k in failed)} failed/non-finite folds" if any(k[0] == arch for k in failed) else "")
        elif a.mode == "normal":
            for m, (mu, lo, hi) in res.items():
                if m in ("plddt", "iptm"):
                    if mu < -CONF_TOL and hi < 0:
                        why.append(f"{m} mean drop {-mu:.4f} > {CONF_TOL}, CI [{lo:+.4f}, {hi:+.4f}] excludes 0")
                elif lo > 0 if m in LOWER_BETTER else hi < 0:
                    why.append(f"{m} worse, CI [{lo:+.4f}, {hi:+.4f}] excludes 0")
            bar = max(KILL_BAR, statistics.median(pose_floor)) if pose_floor else KILL_BAR
            if dev and statistics.median(dev) > bar:
                why.append(f"median pose deviation {statistics.median(dev):.3f} A > bar {bar:.3f} A "
                           f"(max of kill bar {KILL_BAR} A and A/A floor median)")
            v = "FAIL" if why else "PASS"
        else:
            if res["lddt_ca"][0] < -0.03:
                why.append(f"CA-lDDT drop {-res['lddt_ca'][0]:.4f} > 0.03")
            if res["plddt"][0] < -0.03:
                why.append(f"pLDDT drop {-res['plddt'][0]:.4f} > 0.03")
            col = [p for p, d in pl_drop.items() if d > 0.05]
            if col:
                why.append(f"pLDDT collapse (> 0.05) on {col}")
            if 100 * (succ_b - succ_t) / n > 5:
                why.append(f"docking success {100 * (succ_b - succ_t) / n:.1f} points below {a.base}")
            v = "FAIL" if why else "PASS"
        why = [w for w in why if w]
        verdicts[arch] = v
        P(f"### VERDICT {arch}: {v}" + (": " + "; ".join(why) if why else "") + "\n")
    if free or free_failed:
        out.append(no_truth(free, free_failed, a))
    out.append("SUMMARY: " + ", ".join(f"{arch} {v}" for arch, v in verdicts.items()))
    text = "\n".join(out)
    print(text)
    if a.out:
        a.out.write_text(text + "\n")


if __name__ == "__main__":
    main()
