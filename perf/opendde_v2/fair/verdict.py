"""OpenDDE v2's fair ratio against one B200, from the evidence on both sides. CPU only.

    python perf/opendde_v2/fair/verdict.py --runs <dir>/runs.jsonl [...] --state <coworker>/state/opendde-v2 \
        --repo <tt-bio clone with remote conf> [--dry]

The TT runs come from `perf/mol1/fair/run.py --model opendde-v2 --work recycling_steps=10,sampling_steps=200,
diffusion_samples=5 --frozen-msa` (the serving path, one process per chip, AICLK sampled during every round). Admission is
Mol-1's (`perf/mol1/fair/verdict.py`): warm measure rounds, no dev flags, clean tree, BH on a p150a or, while qb1
is out, one chip of qb2's loaded p300c box (D-ko-19; the board is on every line and in FAIR.md), WH on >= 8
chips of one Galaxy (or summed over concurrent solo sessions on several, D-ko-214), plus this campaign's rules
from state/opendde-v2/PROTOCOL.md: the sha is on conf/opendde-v2 (the embargoed integration branch stands in for main
until release), the run config did the protocol's work, and the round's AICLK clears its arch (BH >= 1200 MHz,
WH within 5 % of its 1000 MHz nominal, D-kfg-02), and the sha carries its arch's engine floor (--engine-floor ARCH=SHA:
the fp32-diffusion fix on both, D-ko-118, plus the HiFi3 trunk on BH, D-ko-224), so a cell timed on an older,
faster engine cannot stand in for the one that ships.

    ratio = (predictions_s_tt / chips / usd_per_tt_chip) / (predictions_s_b200 / usd_per_b200_in_a_dgx)

Prices as the gate reads them: tt-bio origin/main site/data/perf-512aa.json first, state/opendde-v2/PRICES.json for a
platform it does not list. Writes evidence/tt-galaxy_bh.jsonl and tt-galaxy_wh.jsonl, VERDICT.json in the shape
scripts/bringup_gate.py reads, FAIR.md (earlier verdicts kept) and rows/opendde-v2-fair-tt.json. No deck cell: the
deck auto-publishes and the model is embargoed (charter EMBARGO 7).
"""
import argparse
import hashlib
import importlib.util
import json
import re
import tempfile
import statistics
import subprocess
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

PERF = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("mol1_verdict", PERF / "mol1" / "fair" / "verdict.py")
M = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(M)

MODEL, REF = "opendde-v2", "conf/opendde-v2"
WORK = {"recycling_steps": 10, "sampling_steps": 200, "diffusion_samples": 5}  # PROTOCOL section 1
SIZES, BAR = M.SIZES, M.BAR
PLATFORM = {"bh": "galaxy_bh", "wh": "galaxy_wh"}
BH_BOARDS = ("p150a", "p300c")  # D-ko-19: a qb2 p300c chip stands in while qb1's p150a is out
CLOCK = {"bh": (1200, None), "wh": (950, 1050)}  # admitted AICLK MHz per round, PROTOCOL section 5
# per arch: diffusion in fp32 like upstream, ~15 % slower than bf16 (767f2cd2d, D-ko-118); on BH also the normal
# trunk at HiFi3, the bhconf quality fix (dfc5070d6, D-ko-224, which carries 767f2cd2d). D-ko-285: the graded stack,
# BH 842d384ed (pair-RNE, PAIR16 off on BH normal) and WH 8da4144a8 (tri-att tail without fp32 unpack-to-DEST on WH)
ENGINE_FLOOR = {"bh": "842d384ed", "wh": "8da4144a8"}


def floor_check(repo, floors):
    """(r, arch) -> reason or None: the run's sha must contain its arch's floor."""
    seen = {}

    def f(r, arch):
        sha, floor = r.get("sha") or "", floors[arch]
        if (floor, sha) not in seen:
            seen[floor, sha] = bool(sha) and subprocess.run(["git", "merge-base", "--is-ancestor", floor, sha],
                                                            cwd=repo, capture_output=True).returncode == 0
        return None if seen[floor, sha] else f"engine: {sha[:9]} predates the {arch} floor {floor}"
    return f


def model_key(repo, sha):
    """The model bytes a commit ships, or None when the sha is unknown here: the git tree id of tt_bio plus a hash of
    pyproject.toml without its `version = ...` line (D-ko-345: a release bump changes no prediction, deps and extras
    still count). perf/, tests/ and docs never change a prediction."""
    tree = subprocess.run(["git", "rev-parse", f"{sha}:tt_bio"], cwd=repo, capture_output=True, text=True)
    proj = subprocess.run(["git", "show", f"{sha}:pyproject.toml"], cwd=repo, capture_output=True, text=True)
    if tree.returncode or proj.returncode:
        return None
    deps = "".join(ln for ln in proj.stdout.splitlines(True) if not re.match(r"version\s*=", ln))
    return tree.stdout.strip(), hashlib.sha256(deps.encode()).hexdigest()


def grade_check(quality, repo):
    """(r, arch) -> reason or None: a cell is claimed only on a tree opendde-v2-quality graded on that arch
    (QUALITY.json graded_shas, D-ko-342). A run counts when its commit ships the same model bytes as a graded sha
    (model_key), so a perf/ or tests/ commit on top of a graded head never voids the grade. The run may come first;
    its lines count from the first collect after."""
    graded = json.loads(Path(quality).read_text())["graded_shas"]
    keys = {arch: {k for k in (model_key(repo, x) for x in shas) if k} for arch, shas in graded.items()}
    seen = {}

    def g(r, arch):
        sha = r.get("sha") or ""
        if sha not in seen:
            seen[sha] = model_key(repo, sha) if len(sha) >= 9 else None
        ok = any(x.startswith(sha) or sha.startswith(x) for x in graded.get(arch, [])) if len(sha) >= 9 else False
        return None if ok or (seen[sha] and seen[sha] in keys.get(arch, ())) else \
            f"ungraded: {sha[:9]} ships no model bytes graded on {arch} (QUALITY.json graded_shas.{arch})"
    return g


def check(r, arch):
    """OpenDDE v2's rules on top of Mol-1's admission."""
    if r.get("msa") != "frozen":
        return f"msa {r.get('msa')}: run.py --frozen-msa keeps the frozen MSAs the only source"
    if r.get("work") != WORK:
        return f"work {r.get('work')}, protocol {WORK}"
    lo, hi = CLOCK.get(arch, (None, None))
    mhz = r.get("aiclk_mhz")
    if mhz is None or (lo and mhz < lo) or (hi and mhz > hi):
        return f"clock: AICLK {mhz} MHz outside {lo}-{hi}"
    return None


def host_lines(path):
    """M.jsonl with every run's `raw` qualified by its host: two Galaxies share the same out path (g401 ran on .107
    and on .103), and one session must never take the other's rounds or controls. A session moved aside when its gang
    re-queues (out/g601 -> out/g601-8a04e38cb) keeps the raw it was written with, so its raw takes the directory it
    sits in now: otherwise it merges with the new session of the old name and voids both (D-ko-346)."""
    here = Path(path).parent
    for r in M.jsonl(path):
        raw = r.get("raw")
        if raw and Path(raw).name == here.name and here.parent.name.startswith(Path(raw).parent.name + "-"):
            r["raw"] = raw = str(Path(raw).parent.parent / here.parent.name / here.name)
        if r.get("host") and raw and not raw.startswith(r["host"] + ":"):
            r["raw"] = f"{r['host']}:{raw}"
        yield r


def control_voids(paths, model=MODEL, control=("opendde", 512)):
    """(void, charge) for every run of `model` in a session with OpenDDE v1 512 controls (PROTOCOL section 10).

    A session is one output directory. A run counts only when a control ended before it started and another started
    after it ended; otherwise it is void. The box may drift between the two controls (a Galaxy serves users beside
    the gate, qb2 is shared), so the run is charged that drift against TT instead of voided: charge = faster control
    median / slower control median, and its rate is multiplied by it. A run cannot hand TT a quiet stretch the box
    did not keep, and a drift too small to matter no longer throws the session away (D-kft-03).
    """
    runs = {}
    for p in paths:
        for r in host_lines(p):
            if r.get("phase") == "measure" and r.get("raw"):
                runs.setdefault(r["raw"], []).append(r)
    ctl, void, charge = {}, {}, {}
    for raw, rs in runs.items():
        if (rs[0].get("model"), rs[0].get("size")) == control:
            ctl.setdefault(str(Path(raw).parent), []).append(
                (min(r["t"] for r in rs), max(r["t"] for r in rs), statistics.median(r["wall_s"] for r in rs)))
    for raw, rs in runs.items():
        if rs[0].get("model") != model:
            continue
        cs, t0, t1 = sorted(ctl.get(str(Path(raw).parent), [])), min(r["t"] for r in rs), max(r["t"] for r in rs)
        before = [c for c in cs if c[1] <= t0]
        after = [c for c in cs if c[0] >= t1]
        if not before or not after:
            void[raw] = "control: no OpenDDE v1 control on " + ("either side" if not (before or after) else
                                                               "the far side" if before else "the near side")
        else:
            a, b = before[-1][2], after[0][2]
            charge[raw] = {"before_s": round(a, 2), "after_s": round(b, 2), "factor": round(min(a, b) / max(a, b), 4)}
    return void, charge


POOL = "-pool"  # a run dir opendde-v2-<size>-pool is one short control-bracketed session of a pooled cell (D-ko-100)


def pool_lines(paths, void, charge, out):
    """Write every line to `out` with its session's control factor on it (`control_factor`); every measure round of a
    non-void `*-pool` run moves to one pooled run per host, box directory and size (`raw` = <host>:<out dir>/pool-<size>,
    the session's own raw kept as `session_raw`; two Galaxies share the same out path).

    A Galaxy that serves users lends 8 chips together for ~26 min, shorter than one 1024 session of 5 rounds, so a
    cell is pooled from short sessions instead: each one bracketed by its own two controls and charged its own drift,
    so a round can only come from a stretch both its controls saw. tt_side then judges the pool like any run: same
    sha, chip count and batch, at least MIN_ROUNDS rounds.
    """
    with open(out, "w") as f:
        for p in paths:
            for r in host_lines(p):
                raw = r.get("raw") or ""
                if raw in charge:
                    r["control_factor"] = charge[raw]["factor"]
                    if r.get("phase") == "measure" and raw.endswith(POOL) and raw not in void:
                        r |= {"session_raw": raw, "raw": f"{Path(raw).parent.parent}/pool-{r['size']}"}
                f.write(json.dumps(r) + "\n")
    return out


def _epoch(t):
    return datetime.fromisoformat(t.replace("Z", "+00:00")).timestamp()


def concurrent_lines(path, ok):
    """Append to `path` one cell summed from concurrent solo sessions on several WH boxes (D-ko-214).

    No WH Galaxy that serves users stays recall-free for a 1024 session on 8 chips, so the cell may instead run as solo
    sessions of fewer chips on several boxes at once. The cell is data-parallel single-chip folds, so eight chips on
    four loaded boxes measure the same per-chip throughput as eight on one. Sessions of one size and sha, one per box,
    are summed only when their OpenDDE v2 legs share a common stretch of wall time and their chips reach MIN_WH_CHIPS:
    round k of the cell is round k of every session, its rate the sum of their rates, each charged by its own
    controls (no control is pooled across boxes). `ok(r)` judges a session's round by every rule but the chip count.
    """
    sess = defaultdict(list)
    for r in M.jsonl(path):
        if r.get("part") == "wh" and r.get("session_raw") and r.get("chips", 0) < M.MIN_WH_CHIPS and ok(r) \
                and M.timing(r) == "lockstep":  # round k of every box is one barrier's worth; a streamed chip has none
            sess[(r["host"], r["session_raw"])].append(r)
    groups = defaultdict(list)
    for (host, raw), rs in sess.items():
        if len(rs) >= M.MIN_ROUNDS:
            rs.sort(key=lambda r: r["t"])
            groups[(rs[0]["size"], rs[0]["sha"])].append(
                (min(_epoch(r["t"]) - r["wall_s"] for r in rs), max(_epoch(r["t"]) for r in rs), host, rs))
    out = []
    for g in groups.values():
        best = None
        for p in sorted(s[0] for s in g):  # a common stretch starts at one session's start
            per_box = {}
            for s in g:
                if s[0] <= p < s[1] and len(s[3]) > len(per_box.get(s[2], (0, 0, 0, ()))[3]):
                    per_box[s[2]] = s
            pick = sorted(per_box.values(), key=lambda s: s[2])
            key = (sum(s[3][0]["chips"] for s in pick), min(len(s[3]) for s in pick))
            best = max(best or (key, pick), (key, pick), key=lambda b: b[0])
        (chips, n), pick = best
        if chips < M.MIN_WH_CHIPS:
            continue
        window = (max(s[0] for s in pick), min(s[1] for s in pick))
        raw = f"concurrent:{pick[0][3][0]['size']}:" + "+".join(f"{s[2]}:{s[3][0]['session_raw']}" for s in pick)
        for k in range(n):
            parts = [s[3][k] for s in pick]
            out.append({x: v for x, v in parts[0].items() if x not in ("control_factor", "session_raw")} | {
                "chips": chips, "predictions": sum(r["predictions"] for r in parts),
                "predictions_per_s": sum(r["predictions_per_s"] * r.get("control_factor", 1.0) for r in parts),
                "predictions_per_s_measured": sum(r["predictions_per_s"] for r in parts),
                "chip_ids": sorted(i for r in parts for i in r["chip_ids"]),  # ids repeat across boxes
                "host": "+".join(r["host"] for r in parts), "per_chip": [c for r in parts for c in r["per_chip"]],
                "aiclk_mhz": min(r["aiclk_mhz"] for r in parts), "aiclk_min_mhz": min(r["aiclk_min_mhz"] for r in parts),
                "foreign_cores_median": max(r.get("foreign_cores_median") or 0 for r in parts),
                "host_load_per_core_median": max(r.get("host_load_per_core_median") or 0 for r in parts),
                "wall_s": max(r["wall_s"] for r in parts), "t": max(r["t"] for r in parts), "raw": raw,
                "overlap_utc": [time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(x)) for x in window],
                "concurrent": [{"host": r["host"], "raw": r["session_raw"], "chips": r["chips"],
                                "chip_ids": r["chip_ids"], "sha": r["sha"], "aiclk_mhz": r["aiclk_mhz"],
                                "control_factor": r.get("control_factor", 1.0)} for r in parts]})
    with open(path, "a") as f:
        f.writelines(json.dumps(r) + "\n" for r in out)
    return path


def charged(t, charge):
    """Name the control charge already in a cell's rate (tt_side applied it per line) and the rate measured before it;
    a pooled cell lists its sessions, each with its own charge, and every chip it ran on; a concurrent cell lists its
    boxes, each with its sha, chips, clock per round and charge."""
    ls = t["lines"]
    if "concurrent" in ls[0]:
        boxes = [b | {"aiclk_mhz": [r["concurrent"][i]["aiclk_mhz"] for r in ls]}
                 for i, b in enumerate(ls[0]["concurrent"])]
        return t | {"predictions_per_s_measured": round(statistics.median(r["predictions_per_s_measured"]
                                                                           for r in ls), 6),
                    "concurrent": boxes, "overlap_utc": ls[0]["overlap_utc"]}
    if not any("control_factor" in r for r in ls):
        return t
    t = t | {"predictions_per_s_measured": round(statistics.median(r["predictions_per_s"] for r in ls), 6)}
    if "session_raw" not in ls[0]:
        return t | {"control": charge[t["raw"]]}
    sess = {}
    for r in ls:
        sess.setdefault(r["session_raw"], []).append(r)
    return t | {"chip_ids": sorted({i for r in ls for i in r["chip_ids"]}),
                "pool": [{"raw": k, "rounds": len(v), "chip_ids": v[0]["chip_ids"]} | charge[k]
                         for k, v in sorted(sess.items())]}


def user_sizes(paths, charge, floor=lambda r, arch: None):
    """Ungated sizes users submit (PROTOCOL section 10, inputs u<size>_<pdb>): one row per run, rate charged the same
    control drift as a gated cell. No ratio: the B200 side has no line at these sizes."""
    runs = {}
    for p in paths:
        for r in host_lines(p):
            if r.get("phase") == "measure" and r.get("model") == MODEL and str(r.get("input", "")).startswith("u"):
                runs.setdefault(r["raw"], []).append(r)
    out = []
    for raw, rs in sorted(runs.items()):
        arch = "bh" if rs[0].get("board_type") in BH_BOARDS else "wh"
        ok = [r for r in rs if check(r, arch) is None and floor(r, arch) is None]
        if not ok:
            continue
        f = charge.get(raw, {}).get("factor")
        rate = statistics.median(r["predictions_per_s"] for r in ok) * (f or 1.0)
        out.append({"size": rs[0]["size"], "input": rs[0]["input"], "predictions_per_s": round(rate, 6),
                    "s_per_prediction_per_chip": round((rs[0].get("chips") or 1) / rate, 2), "rounds": len(ok),
                    "control_factor": f, "aiclk_mhz": [r["aiclk_mhz"] for r in ok],
                    "foreign_cores_median": max(r.get("foreign_cores_median") or 0 for r in ok),
                    "host": rs[0].get("host"), "board_type": rs[0].get("board_type"), "chips": rs[0].get("chips"),
                    "sha": rs[0].get("sha"), "raw": raw, "t": max(r["t"] for r in ok)})
    best = {}  # one row per host and size: a control-bracketed run before an unbracketed one, then the newest
    for u in out:
        k = (u["host"] or "", u["size"])
        if k not in best or (u["control_factor"] is not None, u["t"]) > (best[k]["control_factor"] is not None,
                                                                         best[k]["t"]):
            best[k] = u
    return [best[k] for k in sorted(best)]


def prices(state, repo):
    """platform -> usd per accelerator, the way scripts/bringup_gate.py prices() reads it."""
    out = {}
    r = subprocess.run(["git", "show", "origin/main:site/data/perf-512aa.json"], cwd=repo, capture_output=True,
                       text=True)
    if r.returncode == 0:
        for p in json.loads(r.stdout).get("platforms", []):
            if p.get("price_usd") and p.get("accelerators"):
                out[p["id"]] = p["price_usd"] / p["accelerators"]
    for pid, p in json.loads((state / "PRICES.json").read_text()).items():
        if pid not in out and isinstance(p, dict) and p.get("price_usd") and p.get("accelerators") and p.get("source"):
            out[pid] = p["price_usd"] / p["accelerators"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--state", default="/home/moritz/.coworker/state/opendde-v2")
    ap.add_argument("--repo", required=True, help="a tt-bio clone that has origin/main and conf/opendde-v2 fetched")
    ap.add_argument("--gpu-ungraded", nargs="*", default=[],
                    help="raw B200 runs.jsonl of arms not yet graded into evidence; a faster one caps the claim "
                         "(GPU at its best) until fair-gpu grades it in or rejects it")
    ap.add_argument("--engine-floor", nargs="*", default=[], metavar="ARCH=SHA",
                    help=f"a TT line counts only if its sha contains its arch's floor (default {ENGINE_FLOOR})")
    ap.add_argument("--ref", default=REF, help=f"the branch a TT sha must be on (default {REF}); the graded stack branch "
                    "stands in while the land row has not moved it onto conf/opendde-v2 yet (D-ko-307)")
    ap.add_argument("--provisional", metavar="WHY", help="the TT tree is not graded or landed yet (D-wc-100): the verdict is "
                    "written but marked provisional, and the row stays running")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    floor = floor_check(a.repo, ENGINE_FLOOR | dict(x.split("=", 1) for x in a.engine_floor))
    state = Path(a.state)
    graded = grade_check(state / "QUALITY.json", a.repo)
    usd = prices(state, a.repo)
    void, charge = control_voids(a.runs)
    with tempfile.TemporaryDirectory() as d:
        rule = lambda r, arch: void.get(r.get("raw")) or check(r, arch) or floor(r, arch) or graded(r, arch)  # noqa: E731
        ok = lambda r: M.admit(r | {"chips": M.MIN_WH_CHIPS}, a.repo, MODEL, a.ref, rule, BH_BOARDS)[1] is None  # noqa
        runs = concurrent_lines(pool_lines(a.runs, void, charge, Path(d, "runs.jsonl")), ok)
        tt, rejected = M.tt_side([runs], a.repo, MODEL, a.ref, rule, BH_BOARDS,
                                 scale=lambda r: r.get("control_factor", 1.0))
    gpu, ungraded = gpu_reference(state / "evidence" / "gpu-b200.jsonl", state / "gpu" / "arm_grade-b200.json",
                                  a.gpu_ungraded)

    sizes = {}
    for s in SIZES:
        g = gpu.get(s)
        cell = {"b200": g and {k: g[k] for k in ("arm", "batch", "mode", "session", "gpu", "predictions_per_s",
                                                  "min", "max", "batches", "clock_mhz", "short")}}
        u = ungraded.get(s)
        u = u if u and g and u["predictions_per_s"] > g["predictions_per_s"] else None
        if u:
            cell["b200_ungraded"] = {k: u[k] for k in ("arm", "batch", "mode", "session", "predictions_per_s", "batches", "short")}
        for arch, plat in PLATFORM.items():
            t = tt.get(arch, {}).get(s)
            if not t:
                continue
            t = tt[arch][s] = charged(t, charge)
            c = {k: v for k, v in t.items() if k != "lines"}
            if g and not g["short"] and plat in usd and "dgx_b200" in usd:
                c["ratio"] = round((t["predictions_per_s"] / t["chips"] / usd[plat])
                                   / (g["predictions_per_s"] / usd["dgx_b200"]), 3)
                if u:
                    c["ratio_vs_ungraded"] = round(c["ratio"] * g["predictions_per_s"] / u["predictions_per_s"], 3)
            cell[plat] = c
        sizes[str(s)] = cell
    # a faster ungraded B200 arm caps the claim: PASS needs the bar against it too
    ratios = [min(c["ratio"], c.get("ratio_vs_ungraded", c["ratio"])) if c.get("ratio") is not None else None
              for c in (sizes[str(s)].get(p, {}) for s in SIZES for p in PLATFORM.values())]
    verdict = ("PASS" if min(ratios) >= BAR else "FAIL") if all(r is not None for r in ratios) else "INCOMPLETE"
    written = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    old = json.loads((state / "VERDICT.json").read_text()) if (state / "VERDICT.json").exists() else {}
    out = {"verdict": verdict, "bar": BAR, "sizes": sizes, "usd_per_chip": usd, "tt_rejected_measure_rounds": rejected,
           "tt_void_runs": void, "tt_control_charge": charge, "user_sizes": user_sizes(a.runs, charge, floor),
           "work": WORK, "main_ref": a.ref, "provisional": a.provisional,
           "formula": "(predictions_s_tt / chips / usd_per_tt_chip) / (predictions_s_b200 / usd_per_b200_in_dgx)",
           "protocol": "state/opendde-v2/PROTOCOL.md", "written": written}
    out |= {k: v for k, v in old.items() if k not in out}  # keys other rows own, e.g. the launch example
    per = {PLATFORM[x]: c for x, c in tt.items()}
    # done once the verdict is final and the sizes users submit are measured on the same engine floor
    row = {"status": "done" if verdict in ("PASS", "FAIL") and out["user_sizes"] and not a.provisional else "running",
           "platforms": sorted(per), "hosts": sorted({h for c in per.values() for t in c.values()
                                                      for h in t["host"].split("+")}),
           "cards": {p: sorted({i for t in c.values() for i in t["chip_ids"]}) for p, c in per.items()},
           "fw": {p: sorted({str(t["firmware"]) for t in c.values()}) for p, c in per.items()}, "sizes": list(SIZES),
           "rate_per_size": {p: {s: t["predictions_per_s"] for s, t in c.items()} for p, c in per.items()},
           "batch": {p: {s: t["batch"] for s, t in c.items()} for p, c in per.items()},
           "timing": {p: {s: t["timing"] for s, t in c.items()} for p, c in per.items()},
           "aiclk_mhz": {p: {s: t["aiclk_mhz"] for s, t in c.items()} for p, c in per.items()},
           "host_load": {p: {s: {"foreign_cores_median_max": t["foreign_cores_median"],
                                 "load_per_core_median_max": t["host_load_per_core_median"]} for s, t in c.items()}
                         for p, c in per.items()},
           "main_sha": {p: {s: t["sha"] for s, t in c.items()} for p, c in per.items()},
           "b200_reference": {s: c["b200"] for s, c in sizes.items()},
           "ratio": {s: {p: c.get(p, {}).get("ratio") for p in PLATFORM.values()} for s, c in sizes.items()},
           "user_sizes_measured": {f"{u['host']}:{u['size']}": u["predictions_per_s"]
                                   for u in out["user_sizes"]},
           "verdict": verdict, "updated": written}
    fair = fair_md(out)
    if a.dry:
        print(json.dumps(out, indent=1, default=str))
        print(fair)
        return
    for arch, plat in PLATFORM.items():
        lines = [M.evidence_line(r | {"raw": r.get("session_raw", r["raw"])})
                 for t in tt.get(arch, {}).values() for r in t["lines"]]
        (state / "evidence" / f"tt-{plat}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
    (state / "VERDICT.json").write_text(json.dumps(out, indent=1) + "\n")
    (state / "FAIR.md").write_text(M.carry_history(state / "FAIR.md", fair, written))
    prev = json.loads((state / "rows" / "opendde-v2-fair-tt.json").read_text()) \
        if (state / "rows" / "opendde-v2-fair-tt.json").exists() else {}
    (state / "rows" / "opendde-v2-fair-tt.json").write_text(json.dumps(prev | row, indent=1) + "\n")
    print(fair)


def grade_of(grade, r):
    """True/False when fair-gpu graded this arm at this size and batch (gpu/arm_grade-b200.json), None when not."""
    arms, b = grade.get("arms", {}), r.get("batch") or 1
    # K processes that each fold one complex run the arm's own kernels, so they carry its grade (PROTOCOL s4 climb)
    g = arms.get(r.get("arm")) if b == 1 or r.get("workers") == b else arms.get(f"{r.get('arm')}-k{b}")
    return (g or {}).get("sizes", {}).get(str(r.get("size")), {}).get("pass")


def gpu_reference(evidence, grade_path, raw_ungraded=()):
    """size -> B200 reference, size -> fastest arm nobody graded yet (D-ko-74).

    The reference is the fastest arm fair-gpu graded PASS at that size: the GPU at its best among the arms that keep
    its accuracy. An ungraded arm (raw run or evidence line) caps the claim when it is faster; a graded FAIL is
    neither. Without a grade file every evidence line is the reference, as before grading existed.
    """
    if not Path(grade_path).exists():
        return M.gpu_side(evidence), ungraded_gpu(raw_ungraded)
    grade = json.loads(Path(grade_path).read_text())
    lines, raw = M.jsonl(evidence), [r for path in raw_ungraded for r in protocol_lines(path)]
    with tempfile.TemporaryDirectory() as d:
        ok, open_ = Path(d, "pass.jsonl"), Path(d, "open.jsonl")
        ok.write_text("".join(json.dumps(r) + "\n" for r in lines if grade_of(grade, r) is True))  # evidence only
        open_.write_text("".join(json.dumps(r) + "\n" for r in lines + raw if grade_of(grade, r) is None))
        return M.gpu_side(ok), M.gpu_side(open_)


def protocol_lines(path):
    """Raw B200 lines carry the input name, not the size; only the protocol inputs k<size>_<pdb> count (show_* demo
    inputs share a token count, not the work)."""
    for line in Path(path).read_text().splitlines():
        r = json.loads(line) if line.strip() else {}
        m = re.fullmatch(r"k(\d+)_\w+", str(r.get("input", "")))
        if r.get("kind") == "warm" and m:
            yield r | {"size": int(m.group(1))}


def ungraded_gpu(paths):
    """Fastest warm rate per protocol size over raw B200 runs.jsonl files. Raw lines name the input, not the size;
    only the protocol inputs k<size>_<pdb> count (show_* demo inputs share a token count, not the work)."""
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl") as f:
        f.write("".join(json.dumps(r) + "\n" for path in paths for r in protocol_lines(path)))
        f.flush()
        return M.gpu_side(f.name)


def fair_md(v):
    u = v["usd_per_chip"]
    L = ["# OPENDDE_V2 fair number: Wormhole Galaxy and Blackhole against one B200", "",
         f"Written by `perf/opendde_v2/fair/verdict.py` at {v['written']}. Protocol {v['protocol']}; work "
         f"{v['work']}; TT sha must be on {v['main_ref']}.",
         f"Ratio per size = {v['formula']}; $ per chip: " + ", ".join(f"{k} {x:.2f}" for k, x in sorted(u.items())), "",
         f"**Verdict: {v['verdict']}** against the {v['bar']:.2f}x per-dollar bar on every size and platform."
         + (f" **PROVISIONAL**: {v['provisional']}" if v.get("provisional") else ""), "",
         "| size | side | predictions/s (min-max, n) | chips x batch, timing | AICLK MHz (per round) | foreign cores | host | "
         "board | sha | fw | ratio |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for s, c in v["sizes"].items():
        for plat in PLATFORM.values():
            t = c.get(plat)
            L.append(f"| {s} | {plat} | " + (" | ".join(str(x) for x in (
                f"{t['predictions_per_s']} ({t['min']}-{t['max']}, {t['rounds']})" + (
                    f" = {t['predictions_per_s_measured']} x {t['control']['factor']} control "
                    f"{t['control']['before_s']}->{t['control']['after_s']} s" if "control" in t else
                    f" = {t['predictions_per_s_measured']} measured, pooled from {len(t['pool'])} control-bracketed "
                    f"sessions charged x{min(p['factor'] for p in t['pool'])}-{max(p['factor'] for p in t['pool'])}"
                    if "pool" in t else
                    f" = {t['predictions_per_s_measured']} measured, summed over concurrent boxes "
                    f"{t['overlap_utc'][0]}-{t['overlap_utc'][1]}: " + "; ".join(
                        f"{b['host']} {b['sha'][:9]} chips {b['chip_ids']} AICLK {'/'.join(str(x) for x in b['aiclk_mhz'])}"
                        f" x{b['control_factor']}" for b in t["concurrent"]) if "concurrent" in t else ""),
                f"{t['chips']} x {t['batch']}, {t['timing']}" + (f" ({len(t['concurrent'])} boxes x "
                                                   f"{'/'.join(str(b['chips']) for b in t['concurrent'])} chips, "
                                                   "concurrent)" if "concurrent" in t else ""),
                "/".join(str(x) for x in t["aiclk_mhz"]), t["foreign_cores_median"], t["host"], t["board_type"] or "", t["sha"][:9],
                t["firmware"], f"{t.get('ratio', '')}" + (f" ({t['ratio_vs_ungraded']} vs ungraded)"
                                                          if "ratio_vs_ungraded" in t else ""))) if t else "not measured | | | | | | | |") + " |")
        g = c["b200"]
        L.append(f"| {s} | b200 | " + (f"{g['predictions_per_s']} ({g['min']}-{g['max']}, {g['batches']}"
                                       f"{', short' if g['short'] else ''}) | K={g['batch']}, {g['arm']} | "
                                       f"SM {g['clock_mhz']} | | {g['session']} | | | | |" if g else
                                       "not measured | | | | | | | | |"))
        u = c.get("b200_ungraded")
        if u:
            L.append(f"| {s} | b200 ungraded | {u['predictions_per_s']} ({u['batches']}{', short' if u['short'] else ''})"
                     f" | {u['arm']} | | | {u['session']} | | | | caps the claim until graded |")
    if v.get("user_sizes"):
        L += ["", "Sizes users submit (ungated; no B200 line at these sizes, so no ratio):", "",
              "| size | input | predictions/s (n) | s per prediction per chip | control | AICLK MHz | foreign cores | "
              "host | board | sha |", "|---|---|---|---|---|---|---|---|---|---|"]
        L += [f"| {u['size']} | {u['input']} | {u['predictions_per_s']} ({u['rounds']}) | "
              f"{u['s_per_prediction_per_chip']} | {u['control_factor'] or 'none'} | "
              f"{'/'.join(str(x) for x in u['aiclk_mhz'])} | {u['foreign_cores_median']} | {u['host']} | "
              f"{u['board_type'] or ''} | {(u['sha'] or '')[:9]} |" for u in v["user_sizes"]]
    L += ["", f"TT measure rounds rejected: {v['tt_rejected_measure_rounds'] or 'none'}."]
    L += [f"* `{Path(raw).parent.name}/{Path(raw).name}`: {why}" for raw, why in sorted(v.get("tt_void_runs", {}).items())]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
