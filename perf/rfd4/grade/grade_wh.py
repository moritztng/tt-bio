"""rfn-grade: grade Wormhole arms against the shipped b1 recipe, on the CPU (pc).

    python3 perf/rfd4/grade/grade_wh.py [--arms l1 psig] [--no-pull]

Reads what `perf/rfd4/grade/submit_wh.sh` ran on the .108 pool: every arm over the same eight
seeds (1010-1013, 1110-1113), four designs a seed. The reference arm is main at lane width 1, so
every design is a B=1 trunk call, the shipped b1 recipe; an arm's design (seed, k) pairs with the
reference's (seed, k) because per_design noise is design_seed(seed, k) whatever the width
(tt_bio/rfd4/sampler.py, DesignRng).

Two instruments, the ones LAND9-12 and the Wormhole bring-up used:

* per design, `perf/rfd4/e2e/grade.py`: designed-chain CA RMSD arm vs reference at the same
  (seed, k), against the reference's own seed floor (reference (seed, k) vs (seed, k+1), two
  independent draws of the same input);
* per arm, `perf/rfd4/quality.py grade --feature binder`, the population KS grade against the
  calibrated binder floor in state/rfd4/QUALITY.json.

Before either, the digests: a batched arm whose design digests equal the reference's is
bit-identical and needs no grade at all.

Writes `<work>/grade.json` (or `grade-vs-<base>.json`), the per-pair `g-*.json` and `quality-*.json`, and prints one table.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import statistics as st
import subprocess
import sys

WT = pathlib.Path(__file__).resolve().parents[3]
BOX = os.environ.get("BOX", "ubuntu@172.16.102.108")
REMOTE = dict.fromkeys(("fx", "fxb4", "mfx", "mainb4", "wstack", "wstackb4", "main2", "main2b4", "t1b8", "t1b8b4", "wb", "wbb4", "prc", "prcb4", "prb", "prbb4", "prf", "prfb4", "pfb", "pfbb4", "prt", "prtb4", "stk", "stkb4", "stkb", "stkbb4", "stf", "stfb4", "stfb", "stfbb4", "stk4t", "stkb4t", "aw", "awb"), "spd/rfn-grade2/out")
REMOTE.update(dict.fromkeys(("bpr", "bprb"), "rfn-grade2/out"))  # the Blackhole legs on qb2  # arm -> out dir on the box, where it is not rfn-grade's
REMOTE.update(dict.fromkeys(("fus", "fusb"), "rfn-grade2/out-fuseh"))  # the fused-bias legs on qb2
REMOTE.update(dict.fromkeys(("prd", "prdb"), "rfn-grade2/out-prd"))
REMOTE.update(dict.fromkeys(("bw", "bwb"), "rfn-grade2/out-aw"))  # auto_width at 352 on qb2
REMOTE.update(dict.fromkeys(("pbf", "pbfb"), "rfn-grade2/out-pbf"))  # D-rfn-133 pair_bias_fuse flip at 256 b8 on qb2
REMOTE.update(dict.fromkeys(("hoc", "hocb"), "rfn-grade2/out-hoc"))  # rfn-bh-heads heads_on_card at 128 b32 on qb2
ARM_BOX = dict.fromkeys(("bpr", "bprb", "fus", "fusb", "prd", "prdb", "bw", "bwb", "pbf", "pbfb", "hoc", "hocb"), "qb2")  # arm -> box, for an arm run on another box than BOX
PY = os.environ.get("PY", "/home/moritz/rfd4-cpu-venv/bin/python")
CELLS = {a: (f"{a}-a", f"{a}-b") for a in ("ref", "l1", "psig", "fx", "fxb4", "mfx", "mainb4", "wstack", "wstackb4", "main2", "main2b4", "t1b8", "t1b8b4", "wb", "wbb4", "prc", "prcb4", "prb", "prbb4", "prf", "prfb4", "pfb", "pfbb4", "prt", "prtb4", "stk", "stkb4", "stkb", "stkbb4", "stf", "stfb4", "stfb", "stfbb4", "stk4t", "stkb4t", "bpr", "bprb", "fus", "fusb", "prd", "prdb", "aw", "awb", "bw", "bwb", "pbf", "pbfb", "hoc", "hocb")}
CAMPAIGN_QUALITY = pathlib.Path("/home/moritz/.coworker/state/rfd4/QUALITY.json")


def pull(work: pathlib.Path, cells):
    for c in cells:
        arm = c.rsplit("-", 1)[0]
        remote = REMOTE.get(arm, "spd/rfn-grade/out")
        (work / c).mkdir(parents=True, exist_ok=True)
        subprocess.run(["rsync", "-a", "--prune-empty-dirs", "--include=*/", "--include=*.cif",
                        "--include=runs.jsonl", "--include=done", "--include=aiclk.tsv",
                        "--include=nodes.txt", "--include=chip", "--exclude=*",
                        f"{ARM_BOX.get(arm, BOX)}:{remote}/{c}/", f"{work}/{c}/"], check=True)


def lines(work: pathlib.Path, arm):
    """The warm measure batches of an arm, seed -> line, across its two cells."""
    out = {}
    for c in CELLS[arm]:
        p = work / c / "runs.jsonl"
        if not p.exists():
            continue
        for ln in p.read_text().splitlines():
            r = json.loads(ln)
            if r.get("kind") == "warm" and r.get("phase") == "measure":
                out[r["seed"]] = r  # a requeued cell reruns a seed; the last line is the one that finished
    return out


def clock(work: pathlib.Path, arm):
    """AICLK sampled DURING the cell, per arm: the device node run_cell.sh opened, 0.5 s samples.

    The measure lines in runs.jsonl carry no clock of their own on this path (only the cold load
    line does), so a number quoted without this is a number without a clock. Wormhole on .108 runs
    at 1000 MHz; the host is shared, so the loadavg beside each sample is reported too.
    """
    out = {}
    for c in CELLS[arm]:
        tsv, nodes = work / c / "cell/aiclk.tsv", work / c / "cell/nodes.txt"
        if not tsv.exists() or not nodes.exists():
            continue
        want = {n.strip().split("/")[-1] for n in nodes.read_text().split() if n.strip()}
        mhz, load = [], []
        for ln in tsv.read_text().splitlines():
            f = ln.split("\t")
            if len(f) == 4 and f[1] in want and f[2].isdigit():
                mhz.append(int(f[2]))
                load.append(float(f[3]))
        if mhz:
            out[c] = {"node": sorted(want), "n_samples": len(mhz), "mhz_median": st.median(mhz),
                      "mhz_min": min(mhz), "mhz_max": max(mhz),
                      "host_loadavg_median": round(st.median(load), 2)}
    return out


def designs(work: pathlib.Path, arm, seed):
    """CIF paths by design index for one seed, newest batch dir wins."""
    hits = {}
    for c in CELLS[arm]:
        for d in sorted((work / c).glob(f"b[0-9]*/measure-s{seed}")):
            for f in sorted(d.glob(f"*_s{seed}_d*.cif")):
                hits[int(f.stem.rsplit("_d", 1)[1])] = f
    return hits


def pair_grade(ours, ref, floor, out):
    r = subprocess.run([PY, str(WT / "perf/rfd4/e2e/grade.py"), "--ours", str(ours),
                        "--upstream", str(ref), "--floor", str(floor), "--out", str(out)],
                       capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(WT)})
    if r.returncode:
        print(f"  grade failed for {ours.name}: {r.stderr.strip().splitlines()[-1:]}")
        return None
    return json.loads(out.read_text())


# fx: the Wormhole HiFi2 hang fix (rfn-batchhang) at --batch 4 --lane-width 1, the b1 recipe.
# fxb4: the same tree at --batch 4, the fix on top of L1.
# wstack / wstackb4: wk/rfn-land-cand3, main b2938a23b2 + trimul_t1_fgmask + trimul_t2_psig in the Wormhole
# normal set, at the b1 recipe and at --batch 4.
# main2 / main2b4: main 3a0c4e0b18, the stack as landed; `--base wstack --arms main2` and
# `--base wstackb4 --arms main2b4` read its digests against the graded candidate.
# t1b8 / t1b8b4: wk/rfn-wh-bytes 4f36fa9f73 (base main 617f840ef0) with TT_BIO_LEVERS=+trimul_t1b8_near, at the
# b1 recipe and at --batch 4. wb / wbb4: the same tree with the lever off, run on the same chip as the lever
# arm in the same cell (submit_ab.sh), so their s a design is the whole-design A/B;
# `--base main2 --arms wb` and `--base main2b4 --arms wbb4` read its digests against the graded stack.
# mfx: main 457498adbd (L1 landed) merged with the fix, --batch 4; `--base fxb4 --arms mfx` reads its digests.
ARM_SHA = {"ref": "00d10f67a9", "aw": "b45c84b16e", "awb": "7b20a865da", "bw": "b45c84b16e", "bwb": "b45c84b16e", "l1": "0391dd574a", "psig": "5fa5509e63", "fx": "b80f6d2c64",
           "fxb4": "b80f6d2c64", "mfx": "457498adbd+b80f6d2c64", "mainb4": "b2938a23b2",
           "wstack": "59322df176", "wstackb4": "59322df176",
           "main2": "3a0c4e0b18", "main2b4": "3a0c4e0b18",
           "t1b8": "4f36fa9f73+trimul_t1b8_near", "t1b8b4": "4f36fa9f73+trimul_t1b8_near",
           "wb": "4f36fa9f73", "wbb4": "4f36fa9f73",
           # bpr / bprb: the Blackhole 512 legs on qb2 chip 1, main 414e47d8ce, lever on by TT_BIO_LEVERS
           # (+pair_recycle) against the same tree's default set (submit_bh.sh).
           "bpr": "414e47d8ce+pair_recycle", "bprb": "414e47d8ce",
           # fus / fusb: the Blackhole 512 legs on qb2 chip 1, main 7b20a865da + 95a510921b (wk/rfn-grade2-fuseh)
           "fus": "8f9b330b5c+pair_bias_fuse", "fusb": "8f9b330b5c",
           # prd / prdb: Blackhole 256 b8 lane 4, rfn-land's candidate 253a548132 (pair_recycle in NORMAL_LEVERS)
           # on its defaults against itself with the lever signed off (= main 7b20a865da's default set)
           "prd": "253a548132", "prdb": "253a548132-pair_recycle",
           # pbf / pbfb: Blackhole 256 b8 lane 4, rfn-land's candidate 5c94d7ce96 (pair_bias_fuse in NORMAL_LEVERS, D-rfn-133)
           # on its defaults against itself with the lever signed off (= main e012a44058's default set)
           "pbf": "5c94d7ce96", "pbfb": "5c94d7ce96-pair_bias_fuse",
           # hoc / hocb: Blackhole 128 b32 lane 32, wk/rfn-grade2-hoc@63f6ef9cee (main 14c9353132 + 5c2b464fdc heads_on_card)
           # --heads-on-card vs default off (= main 14c9353132)
           "hoc": "63f6ef9cee+heads_on_card", "hocb": "63f6ef9cee",
           # prc / prcb4: wk/rfn-wh-rest 9dcd610461 (base main e61c3496fd) with TT_BIO_LEVERS=+pair_recycle; prb / prbb4
           # the same tree with the lever off, same chip (submit_ab.sh).
           "prc": "9dcd610461+pair_recycle", "prcb4": "9dcd610461+pair_recycle",
           "prb": "9dcd610461", "prbb4": "9dcd610461",
           # rfn-wh-rest's later tip 07f1f924f3 (the program also serves the bfp8 pair stream). prt / prtb4: +pair_recycle
           # at seeds 1010-1013, digests against prc / prcb4. prf / prfb4: +pair_recycle under --fast (submit_ab.sh FAST=1),
           # pfb / pfbb4 the same tree under --fast with the lever off, same chip.
           "prt": "07f1f924f3+pair_recycle", "prtb4": "07f1f924f3+pair_recycle",
           "prf": "07f1f924f3 --fast +pair_recycle", "prfb4": "07f1f924f3 --fast +pair_recycle",
           "pfb": "07f1f924f3 --fast", "pfbb4": "07f1f924f3 --fast",
           # The two levers as one stack on today's main: wk/rfn-grade2-stack 52f9693934 = main 9aba84cfd3 merged with
           # 4f36fa9f73 and 07f1f924f3. stk / stkb4: +trimul_t1b8_near+pair_recycle; stkb / stkbb4 the tree with both off
           # (digests against main2 / main2b4). stf / stfb4: --fast +pair_recycle; stfb / stfbb4 --fast, lever off.
           "stk": "52f9693934+trimul_t1b8_near+pair_recycle", "stkb4": "52f9693934+trimul_t1b8_near+pair_recycle",
           "stkb": "52f9693934", "stkbb4": "52f9693934",
           "stf": "52f9693934 --fast +pair_recycle", "stfb4": "52f9693934 --fast +pair_recycle",
           "stfb": "52f9693934 --fast", "stfbb4": "52f9693934 --fast",
           # stk4t / stkb4t: stkb4 / stkbb4 again, for the same-chip wall only (a recall split both first cells).
           "stk4t": "52f9693934+trimul_t1b8_near+pair_recycle", "stkb4t": "52f9693934"}


def on_main(sha):
    return subprocess.run(["git", "merge-base", "--is-ancestor", sha, "origin/main"],
                          cwd=str(WT), capture_output=True).returncode == 0


def population(work: pathlib.Path, arm, ref_cifs, arm_cifs, label, base, base_sha):
    """quality.py's binder grade over the two pools, against the campaign's calibrated seed floor."""
    pool = work / f"pool-{arm}-vs-{base}"
    for side, cifs in (("tt", arm_cifs), ("ref", ref_cifs)):
        d = pool / side
        d.mkdir(parents=True, exist_ok=True)
        for f in d.glob("*"):
            f.unlink()
        for f in cifs:
            (d / f"{f.stem}_generated.cif").symlink_to(f)  # quality.py reads *_generated.cif
    qj = work / f"quality-{arm}-vs-{base}.json"
    qj.write_text(json.dumps({"seed_floor": json.loads(CAMPAIGN_QUALITY.read_text())["seed_floor"]}))
    # rebind.check_arm fails an arm whose sha exists but is not an ancestor of origin/main, and
    # --allow-unbound excuses only a MISSING sha (perf/rfd4/rebind.py:190). A candidate is graded
    # before it is merged, by definition, so naming its branch sha here would make every pre-merge
    # grade come back REBIND_FAILED whatever the metrics said. The sha is named in the label and in
    # grade.json instead, and the gate still re-derives every number from the CIFs and counts each
    # design once. The reference arm is on main, so it is bound properly.
    cmd = [PY, str(WT / "perf/rfd4/quality.py"), "grade", "--feature", "binder",
           "--tt", str(pool / "tt"), "--ref", str(pool / "ref"), "--allow-no-oracle",
           "--repo", str(WT), "--label", f"{label} [tt sha {ARM_SHA.get(arm, '?')}]", "--out", str(qj)]
    sha = ARM_SHA.get(arm)
    cmd += ["--tt-sha", sha] if sha and on_main(sha) else ["--allow-unbound"]
    if base_sha and on_main(base_sha):
        cmd += ["--ref-sha", base_sha]
    r = subprocess.run(cmd, capture_output=True, text=True,
                       env={**os.environ, "PYTHONPATH": str(WT)})
    (work / f"quality-{arm}-vs-{base}.log").write_text(r.stdout + r.stderr)
    return json.loads(qj.read_text()), r.returncode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", default=["l1", "psig"])
    ap.add_argument("--base", default="ref",
                    help="the arm every other arm is graded against. Default ref (main at lane "
                         "width 1, the shipped b1 recipe). `--base l1 --arms psig` grades the psig "
                         "lever alone, against its own tree without the lever.")
    ap.add_argument("--work", default=os.path.expanduser("~/scratch/rfn-grade"))
    ap.add_argument("--no-pull", action="store_true")
    ap.add_argument("--bar", type=float, default=0.60)
    a = ap.parse_args()
    work = pathlib.Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    cells = [c for arm in dict.fromkeys([a.base, *a.arms]) for c in CELLS[arm]]
    arms = [x for x in a.arms if x != a.base]
    if not a.no_pull:
        pull(work, cells)

    ref_lines = lines(work, a.base)
    seeds = sorted(ref_lines)
    if not seeds:
        sys.exit(f"no {a.base} batches pulled yet")
    report = {"base": a.base, "base_sha": ARM_SHA.get(a.base), "seeds": seeds, "arms": {}}
    report["ref_aiclk"] = clock(work, a.base)
    print(f"base {a.base} ({ARM_SHA.get(a.base)}), seeds {seeds}, AICLK {report['ref_aiclk']}")

    for arm in arms:
        arm_lines = lines(work, arm)
        shared = [s for s in seeds if s in arm_lines]
        same = [s for s in shared if arm_lines[s]["design_digests"] == ref_lines[s]["design_digests"]]
        rows, ref_pool, arm_pool = [], [], []
        for s in shared:
            rc, ac = designs(work, a.base, s), designs(work, arm, s)
            for k in sorted(set(rc) & set(ac)):
                fl = rc.get((k + 1) % len(rc))
                if fl is None:
                    continue
                g = pair_grade(ac[k], rc[k], fl,
                               work / f"g-{arm}-vs-{a.base}-s{s}-d{k}.json")
                if g:
                    rows.append({"seed": s, "k": k,
                                 **{x: g[x] for x in ("rmsd_a", "seed_floor_a", "cross_a", "verdict")},
                                 "identity": round(g["pair"]["sequence_identity"], 4),
                                 "identity_floor": round(g["floor"]["sequence_identity"], 4)})
                ref_pool.append(rc[k])
                arm_pool.append(ac[k])
        r = [x["rmsd_a"] for x in rows]
        fl = [x["seed_floor_a"] for x in rows]
        ident = [x["identity"] for x in rows]
        ident_fl = [x["identity_floor"] for x in rows]
        entry = {"n_designs": len(arm_pool), "seeds": shared,
                 "digest_identical_seeds": f"{len(same)}/{len(shared)}",
                 "bit_identical": len(same) == len(shared) and bool(shared),
                 "rmsd_median_a": round(st.median(r), 3) if r else None,
                 "rmsd_mean_a": round(st.mean(r), 3) if r else None,
                 "rmsd_max_a": round(max(r), 3) if r else None,
                 "seed_floor_median_a": round(st.median(fl), 3) if fl else None,
                 "ratio_to_floor": round(st.median(r) / st.median(fl), 4) if r and st.median(fl) else None,
                 "under_floor": f"{sum(x < y for x, y in zip(r, fl))}/{len(r)}",
                 f"per_design_le_{a.bar}": f"{sum(x <= a.bar for x in r)}/{len(r)}",
                 "identity_median": round(st.median(ident), 4) if ident else None,
                 "identity_floor_median": round(st.median(ident_fl), 4) if ident_fl else None,
                 "s_per_design": [round(arm_lines[s]["wall_s"] / arm_lines[s]["designs"], 3) for s in shared],
                 "aiclk": clock(work, arm),
                 "rows": rows}
        # How to read the per-design numbers. RFD4 decides a discrete sequence as it denoises, so a
        # lever that moves numerics at all can flip those decisions: the pair is then the same draw
        # that took a different branch, not a perturbed copy. Two independent designs of this input
        # share about 9 % of their residues (measured, 336-token PD-L1, rfn-grade 2026-11-29), so an
        # identity near that is a full re-roll and anything short of ~1.0 means the 0.60 A bar
        # cannot pass or fail the pair. The population grade is the verdict whenever that holds.
        if ident:
            im, fm = st.median(ident), st.median(ident_fl)
            entry["pairing"] = ("identical" if im > 0.995 else
                                "re-rolled" if im <= 1.5 * fm else "partial")
            entry["per_design_is_descriptive"] = entry["pairing"] != "identical"
        if entry["bit_identical"]:
            entry["verdict"] = f"BIT-IDENTICAL to {a.base}: no grade owed"
        elif arm_pool:
            q, rc_q = population(work, arm, ref_pool, arm_pool,
                                 f"rfn-grade: {arm} vs {a.base} ({ARM_SHA.get(a.base)}), "
                                 f"336-token PD-L1 binder", a.base, ARM_SHA.get(a.base))
            b = q.get("features", {}).get("binder", {})
            entry["binder_grade"] = b.get("verdict", f"quality.py rc={rc_q}")
            entry["binder_metrics"] = {k: v.get("p") for k, v in (b.get("metrics") or {}).items()
                                       if not v.get("missing")}
            entry["metrics_missing"] = sorted(k for k, v in (b.get("metrics") or {}).items()
                                              if v.get("missing"))
            entry["verdict"] = (f"{entry['binder_grade']} (population grade; per-design pairing "
                                f"{entry.get('pairing')})")
        report["arms"][arm] = entry
        print(f"\n{arm}: n {entry['n_designs']} | digests equal {entry['digest_identical_seeds']} seeds | "
              f"RMSD median {entry['rmsd_median_a']} A (max {entry['rmsd_max_a']}) | floor median "
              f"{entry['seed_floor_median_a']} A | pairing {entry.get('pairing')} "
              f"(identity {entry.get('identity_median')} vs {entry.get('identity_floor_median')} "
              f"independent) | binder {entry.get('binder_grade', '-')} | "
              f"{entry['s_per_design']} s a design at "
              f"{[ (c, v['mhz_median'], v['mhz_min'], v['host_loadavg_median']) for c, v in entry['aiclk'].items() ]} "
              f"(cell, median MHz, min MHz, host loadavg, sampled during the run)")

    out = work / ("grade.json" if a.base == "ref" else f"grade-vs-{a.base}.json")
    out.write_text(json.dumps(report, indent=1))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
