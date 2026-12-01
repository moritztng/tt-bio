"""Card-free: perf/opendde_v2/fair/verdict.py turns runs into the VERDICT.json and evidence the bring-up gate reads."""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


def load():
    spec = importlib.util.spec_from_file_location("opendde_v2_verdict", REPO / "perf/opendde_v2/fair/verdict.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def tt_round(sha, size, wall, mhz, part="p150a", chips=1, **kw):
    return {"kind": "warm", "phase": "measure", "model": "opendde-v2", "part": part, "board_type": part if part in
            ("p150a", "p300c") else None, "chips": chips, "chip_ids": list(range(chips)), "batch": 1, "sha": sha,
            "size": size, "tokens": size, "predictions": chips, "wall_s": wall, "predictions_per_s": chips / wall,
            "work": {"recycling_steps": 10, "sampling_steps": 200, "diffusion_samples": 5}, "aiclk_mhz": mhz,
            "aiclk_min_mhz": mhz, "host": "box", "firmware": "fw", "raw": f"/r/{part}{size}", "t": "2026-11-11T01:00:00Z",
            "per_chip": [{"coords_sha256": "x"}] * chips, "msa": "frozen", **kw}


def controls(sha, a=60.0, b=60.5, spread=2.0):
    """OpenDDE v1 512 control runs at 00:00 and 02:00 around the 01:00 OpenDDE v2 rounds in /r."""
    return [tt_round(sha, 512, w, 1350, model="opendde", raw=f"/r/ctl-{n}", t=f"2026-11-11T0{h}:00:0{i}Z")
            for n, h, m in (("a", 0, a), ("b", 2, b)) for i, w in enumerate((m - spread / 2, m, m + spread / 2))]


def void(V, tmp_path, lines):
    p = tmp_path / "v.jsonl"
    p.write_text("".join(json.dumps(x) + "\n" for x in lines))
    return V.control_voids([str(p)])[0]


def charge(V, tmp_path, lines):
    p = tmp_path / "c.jsonl"
    p.write_text("".join(json.dumps(x) + "\n" for x in lines))
    return V.control_voids([str(p)])[1]


def test_ratio_and_gate_shape(tmp_path, monkeypatch):
    if subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True).returncode:
        pytest.skip("not a git checkout")
    sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
    V = load()
    monkeypatch.setattr(V, "REF", "HEAD")
    monkeypatch.setattr(V, "prices", lambda s, r: {"dgx_b200": 8750.0, "galaxy_bh": 5000.0, "galaxy_wh": 2000.0})
    st = tmp_path / "state"
    (st / "evidence").mkdir(parents=True)
    (st / "rows").mkdir()
    (st / "QUALITY.json").write_text(json.dumps({"graded_shas": {"bh": [sha], "wh": [sha]}}))
    runs = tmp_path / "runs.jsonl"
    lines = [tt_round(sha, s, 10.0, 1350) for s in V.SIZES for _ in range(5)]
    lines += [tt_round(sha, s, 20.0, 1000, part="wh", chips=8) for s in V.SIZES for _ in range(5)]
    lines += controls(sha)
    lines.append(tt_round(sha, 512, 1.0, 900))                                       # BH clock artifact
    lines.append(tt_round(sha, 512, 1.0, 1350, work={"recycling_steps": 3}))         # fewer recycles: a cheat
    lines.append(tt_round(sha, 512, 1.0, 1350, msa="cli"))                           # MSA searched, not frozen
    old = subprocess.run(["git", "rev-parse", "HEAD~1"], cwd=REPO, capture_output=True, text=True).stdout.strip()
    lines.append(tt_round(old, 512, 1.0, 1350))                                      # engine below the floor
    lines += [tt_round(sha, 384, 5.0, 1350, input="u384_x.json") for _ in range(5)]  # a size users submit
    runs.write_text("".join(json.dumps(x) + "\n" for x in lines))
    (st / "evidence/gpu-b200.jsonl").write_text("".join(json.dumps(
        {"kind": "warm", "size": s, "predictions": 1, "wall_s": 2.0, "arm": "a", "batch": 1, "session": "s",
         "gpu": "NVIDIA B200"}) + "\n" for s in V.SIZES for _ in range(5)))
    monkeypatch.setattr(sys, "argv", ["v", "--runs", str(runs), "--state", str(st), "--repo", str(REPO),
                                     "--engine-floor", f"bh={sha}", f"wh={sha}"])
    V.main()
    v = json.loads((st / "VERDICT.json").read_text())
    c = v["sizes"]["512"]
    # BH: 0.1 pred/s/chip at $5000 a chip vs 0.5 pred/s at $8750 a B200 -> (0.1/5000)/(0.5/8750) = 0.35, charged
    # the controls' 60.0 -> 60.5 s drift against TT
    f = round(60 / 60.5, 4)
    assert c["galaxy_bh"]["control"]["factor"] == f and c["galaxy_bh"]["predictions_per_s_measured"] == 0.1
    assert c["galaxy_bh"]["ratio"] == pytest.approx(0.35 * f, abs=1e-3) and c["galaxy_bh"]["rounds"] == 5
    assert c["galaxy_wh"]["ratio"] == pytest.approx((0.4 * f / 8 / 2000) / (0.5 / 8750), abs=1e-3)
    assert c["galaxy_bh"]["sha"] == sha and c["b200"]["gpu"] == "NVIDIA B200"
    assert v["tt_void_runs"] == {} and v["tt_rejected_measure_rounds"]["model opendde"] == 6
    assert sum(n for k, n in v["tt_rejected_measure_rounds"].items() if k != "model opendde") == 4
    assert v["tt_rejected_measure_rounds"]["engine"] == 1
    ev = [json.loads(x) for x in (st / "evidence/tt-galaxy_bh.jsonl").read_text().splitlines()]
    assert len(ev) == 15 and all(e["kind"] == "warm" and e["chips"] == 1 and e["sha"] == sha for e in ev)
    row = json.loads((st / "rows/opendde-v2-fair-tt.json").read_text())
    assert row["user_sizes_measured"] == {"box:384": pytest.approx(0.2 * f, abs=1e-5)}  # charged like a cell; done needs it
    assert row["verdict"] == "FAIL" and row["status"] == "done" and set(row["platforms"]) == {"galaxy_bh", "galaxy_wh"}


def test_bh_board_admission(monkeypatch):
    """OpenDDE v2 admits a qb2 p300c chip as galaxy_bh while qb1 is out (D-ko-19); Mol-1 still admits only p150a, and a
    line whose board is not the part it claims, or a dev line, is never evidence."""
    V = load()
    monkeypatch.setattr(V.M, "on_main", lambda sha, repo, ref: True)
    ok = tt_round("s", 512, 10.0, 1350, part="p300c")
    assert V.M.admit(ok, ".", "opendde-v2", "r", V.check, V.BH_BOARDS) == ("bh", None)
    assert V.M.admit(ok, ".", "opendde-v2", "r", V.check)[1] == "part p300c"
    assert V.M.admit(ok | {"board_type": "p150a"}, ".", "opendde-v2", "r", V.check, V.BH_BOARDS)[1] == "board p150a"
    assert V.M.admit(tt_round("s", 512, 10.0, 1350, part="dev"), ".", "opendde-v2", "r", V.check, V.BH_BOARDS)[0] is None


def test_control_voids(tmp_path):
    """PROTOCOL s10: a run counts only between two same-session v1 controls; their drift is charged against TT."""
    V = load()
    run, raw = [tt_round("s", 512, 10.0, 1350, part="p300c")], "/r/p300c512"
    assert void(V, tmp_path, run + controls("s")) == {}
    assert charge(V, tmp_path, run + controls("s", b=54.0))["box:" + raw]["factor"] == 0.9   # the host got quieter
    assert charge(V, tmp_path, run + controls("s", b=66.0))["box:" + raw]["factor"] == round(60 / 66, 4)  # or busier
    assert "either side" in void(V, tmp_path, run)["box:" + raw]
    assert "far side" in void(V, tmp_path, run + controls("s")[:3])["box:" + raw]
    other = [r | {"raw": "/q/" + r["raw"].rsplit("/", 1)[1]} for r in controls("s")]  # controls of another session
    assert "either side" in void(V, tmp_path, run + other)["box:" + raw]


def test_moved_aside_session_keeps_its_own_controls(tmp_path):
    """D-ko-346: a gang re-queue moves out/g6 to out/g6-old without rewriting raw; the old session must not merge with
    the new out/g6 (the merged span has no control on either side and voids the new, bracketed run)."""
    V = load()

    def session(d, h):
        run = [tt_round("s", 256, 55.0, 1000, part="wh", chips=8, raw="/o/g6/opendde-v2-256-pool",
                        t=f"2026-11-11T{h + 1:02d}:00:00Z")]
        ctl = [r | {"raw": "/o/g6/" + r["raw"].rsplit("/", 1)[1], "part": "wh", "board_type": None,
                    "t": r["t"].replace("T00", f"T{h:02d}").replace("T02", f"T{h + 2:02d}")} for r in controls("s")]
        for raw in {r["raw"] for r in run + ctl}:
            f = tmp_path / d / Path(raw).name / "runs.jsonl"
            f.parent.mkdir(parents=True)
            f.write_text("".join(json.dumps(x) + "\n" for x in run + ctl if x["raw"] == raw))
        return [str(f) for f in (tmp_path / d).glob("*/runs.jsonl")]

    void, charge = V.control_voids(session("g6-old", 0) + session("g6", 10))
    assert not void
    assert set(charge) == {"box:/o/g6/opendde-v2-256-pool", "box:/o/g6-old/opendde-v2-256-pool"}


def test_charge_picks_the_best_charged_run(tmp_path, monkeypatch):
    """Two runs of one size and sha: the faster raw run carries the bigger drift, so after the charge the other wins."""
    V = load()
    monkeypatch.setattr(V.M, "on_main", lambda sha, repo, ref: True)
    lines = []
    for sess, w, (a, b) in (("x", 10.0, (60.0, 80.0)), ("y", 10.5, (60.0, 60.5))):
        lines += [tt_round("s", 512, w, 1350, part="p300c", raw=f"/{sess}/k512", t=f"2026-11-11T01:00:0{i}Z")
                  for i in range(5)]
        lines += [r | {"raw": f"/{sess}/" + r["raw"].rsplit("/", 1)[1]} for r in controls("s", a=a, b=b)]
    p = tmp_path / "r.jsonl"
    p.write_text("".join(json.dumps(x) + "\n" for x in lines))
    void, charge = V.control_voids([str(p)])
    tt, _ = V.M.tt_side([str(V.pool_lines([str(p)], void, charge, tmp_path / "p.jsonl"))], ".", V.MODEL, V.REF,
                        lambda r, arch: void.get(r.get("raw")) or V.check(r, arch), V.BH_BOARDS,
                        scale=lambda r: r.get("control_factor", 1.0))
    c = V.charged(tt["bh"][512], charge)
    assert c["raw"] == "box:/y/k512" and c["predictions_per_s"] == round(1 / 10.5 * round(60 / 60.5, 4), 6)
    assert c["predictions_per_s_measured"] == round(1 / 10.5, 6) and c["control"]["after_s"] == 60.5


def test_ungraded_gpu_reads_protocol_inputs_only(tmp_path):
    """Raw B200 lines carry the input name, not the size; a show_* demo at the same token count is not the work."""
    m = load()
    warm = {"kind": "warm", "arm": "bf16-cueq", "batch": 1, "session": "s", "predictions": 1}
    raw = [warm | {"input": "k256_5sak", "wall_s": w} for w in (9.5, 9.6, 9.5, 9.5, 9.6)]
    raw += [warm | {"input": "show_5sak", "wall_s": 3.0, "n_tokens": 256}] * 5
    raw += [{"kind": "cold", "input": "k512_9fm7", "wall_s": 40.0, "predictions": 1}]
    f = tmp_path / "runs.jsonl"
    f.write_text("".join(json.dumps(r) + "\n" for r in raw))
    u = m.ungraded_gpu([f])
    assert set(u) == {256} and u[256]["arm"] == "bf16-cueq"
    assert u[256]["predictions_per_s"] == pytest.approx(1 / 9.5, rel=1e-4) and not u[256]["short"]


def test_gpu_clock_reads_sampled_sm_clock(tmp_path):
    # fair-gpu writes the SM clock sampled during the fold as sm_mhz_busy_median, not clock_mhz
    V = load()
    p = tmp_path / "gpu.jsonl"
    p.write_text("\n".join(json.dumps({"kind": "warm", "size": 256, "arm": "a", "batch": 1, "session": "s",
                                         "predictions": 1, "wall_s": 10.0, "sm_mhz_busy_median": m})
                             for m in (1965.0, 1950.0, 1965.0)) + "\n")
    assert V.M.gpu_side(p)[256]["clock_mhz"] == 1965.0


def test_b200_reference_is_fastest_graded_pass(tmp_path):
    """D-ko-74: the reference is the fastest arm fair-gpu graded PASS at that size; a graded FAIL never counts, a
    faster ungraded arm (evidence line or raw run) only caps the claim."""
    V = load()
    w = {"kind": "warm", "batch": 1, "session": "s", "predictions": 1}
    ev = [w | {"arm": a, "size": 256, "wall_s": s} for a, s in (("ref", 20.0), ("fast", 10.0), ("bad", 5.0),
                                                                 ("new", 8.0)) for _ in range(5)]
    ev += [w | {"arm": "fast", "size": 256, "batch": 4, "predictions": 4, "wall_s": 16.0}] * 5  # K=4 not graded
    (tmp_path / "ev.jsonl").write_text("".join(json.dumps(r) + "\n" for r in ev))
    (tmp_path / "raw.jsonl").write_text("".join(json.dumps(w | {"arm": "fast", "input": "k256_x", "wall_s": 1.0})
                                                 + "\n" for _ in range(5)))  # graded arm: its raw run is not a cap
    grade = {"arms": {a: {"sizes": {"256": {"pass": p}}} for a, p in (("ref", True), ("fast", True), ("bad", False))}}
    (tmp_path / "g.json").write_text(json.dumps(grade))
    ref, cap = V.gpu_reference(tmp_path / "ev.jsonl", tmp_path / "g.json", [tmp_path / "raw.jsonl"])
    assert ref[256]["arm"] == "fast" and ref[256]["batch"] == 1 and ref[256]["predictions_per_s"] == 0.1
    assert cap[256]["arm"] == "fast" and cap[256]["batch"] == 4 and cap[256]["predictions_per_s"] == 0.25
    ref, cap = V.gpu_reference(tmp_path / "ev.jsonl", tmp_path / "none.json")
    assert ref[256]["arm"] == "fast" and ref[256]["batch"] == 4 and cap == {}  # no grade: fastest line


def test_b200_k_process_rung_carries_arm_grade_and_mps_is_its_own_rung(tmp_path):
    """PROTOCOL s4 climb: K processes that each fold one complex keep the arm's grade, so the GPU at its best is the
    reference, not a cap. MPS and time-sliced runs at the same K in one session are two rungs, never one median."""
    V = load()
    w = {"kind": "warm", "arm": "fast", "size": 256, "session": "s"}
    ev = [w | {"batch": 1, "predictions": 1, "wall_s": 10.0}] * 5
    ev += [w | {"batch": 4, "workers": 4, "predictions": 4, "mode": "stream", "knobs": {"mps": m}, "wall_s": t}
           for m, t in ((True, 20.0), (False, 40.0)) for _ in range(5)]
    (tmp_path / "ev.jsonl").write_text("".join(json.dumps(r) + "\n" for r in ev))
    (tmp_path / "g.json").write_text(json.dumps({"arms": {"fast": {"sizes": {"256": {"pass": True}}}}}))
    ref, cap = V.gpu_reference(tmp_path / "ev.jsonl", tmp_path / "g.json")
    assert ref[256]["batch"] == 4 and ref[256]["mode"] == "mps" and ref[256]["predictions_per_s"] == 0.2
    assert ref[256]["batches"] == 5 and cap == {}


def test_user_sizes_prefer_bracketed_run(tmp_path):
    """One row per host and size: a control-bracketed run is charged its drift and beats a newer unbracketed one;
    a round under the BH clock floor is dropped."""
    V = load()
    run = lambda raw, t, wall, mhz=1350: tt_round("s", 320, wall, mhz, part="p300c", input="u320_x.json", raw=raw, t=t)
    lines = controls("s") + [run("/r/u320", "2026-11-11T01:00:00Z", 30.0) for _ in range(5)]
    lines += [run("/q/u320", "2026-11-11T05:00:00Z", 20.0) for _ in range(4)]
    lines += [run("/q/u320", "2026-11-11T05:00:00Z", 10.0, mhz=900)]
    p = tmp_path / "u.jsonl"
    p.write_text("".join(json.dumps(x) + "\n" for x in lines))
    c = V.control_voids([str(p)])[1]
    (u,) = V.user_sizes([str(p)], c)
    assert u["raw"] == "box:/r/u320" and u["control_factor"] == c["box:/r/u320"]["factor"] < 1
    assert u["predictions_per_s"] == round(c["box:/r/u320"]["factor"] / 30.0, 6)
    alone = V.user_sizes([str(p)], {})
    assert alone[0]["raw"] == "box:/q/u320" and alone[0]["rounds"] == 4  # newest wins without a control; 900 MHz dropped


def test_pooled_short_sessions(tmp_path, monkeypatch):
    """D-ko-100: short WH sessions (`opendde-v2-<size>-pool`), each between its own two controls, pool into one cell;
    each round keeps its own session's charge, a void session adds nothing, the evidence names the session."""
    V = load()
    monkeypatch.setattr(V.M, "on_main", lambda sha, repo, ref: True)
    lines = []
    for g, b, n in (("g1", 60.0, 2), ("g2", 66.0, 2), ("g3", 60.0, 1)):
        lines += [tt_round("s", 1024, 100.0, 1000, part="wh", chips=8, raw=f"/o/{g}/opendde-v2-1024-pool",
                           chip_ids=[int(g[1]) * 10 + i for i in range(8)], t=f"2026-11-11T01:00:0{i}Z")
                  for i in range(n)]
        lines += [r | {"raw": f"/o/{g}/" + r["raw"].rsplit("/", 1)[1], "part": "wh", "board_type": None,
                       "aiclk_mhz": 1000} for r in controls("s", b=b)]
    lines += [tt_round("s", 1024, 1.0, 1000, part="wh", chips=8, raw="/o/g4/opendde-v2-1024-pool")]  # no controls
    src = tmp_path / "r.jsonl"
    src.write_text("".join(json.dumps(x) + "\n" for x in lines))
    void, charge = V.control_voids([str(src)])
    assert set(void) == {"box:/o/g4/opendde-v2-1024-pool"}
    tt, _ = V.M.tt_side([str(V.pool_lines([str(src)], void, charge, tmp_path / "p.jsonl"))], ".", V.MODEL, V.REF,
                        lambda r, arch: void.get(r.get("raw")) or V.check(r, arch), V.BH_BOARDS,
                        scale=lambda r: r.get("control_factor", 1.0))
    c = V.charged(tt["wh"][1024], charge)
    f2 = round(60 / 66, 4)
    assert c["raw"] == "box:/o/pool-1024" and c["rounds"] == 5 and len(c["pool"]) == 3
    f1 = 1.0  # g1 and g3 controls agree
    assert c["predictions_per_s"] == round(0.08 * f1, 6)  # median of 0.08 x [f1, f1, f2, f2, f1] (8 chips, 100 s)
    assert sorted(r["predictions_per_s"] * r["control_factor"] for r in c["lines"])[0] == pytest.approx(0.08 * f2)
    assert c["chip_ids"] == sorted(g * 10 + i for g in (1, 2, 3) for i in range(8))
    assert [p["factor"] for p in c["pool"]] == [f1, f2, f1]



def test_concurrent_boxes(tmp_path, monkeypatch):
    """D-ko-214: four 2-chip solo sessions on four boxes sum to one 8-chip cell only while their OpenDDE v2 legs overlap;
    each keeps its own control charge, and a box whose leg misses the common stretch stays out."""
    V = load()
    monkeypatch.setattr(V.M, "on_main", lambda sha, repo, ref: True)
    lines = []
    for host, h, b in (("b1", 1, 60.0), ("b2", 1, 66.0), ("b3", 1, 60.0), ("b4", 1, 60.0), ("b5", 5, 60.0)):
        lines += [tt_round("s", 1024, 100.0, 1000, part="wh", chips=2, host=host, chip_ids=[6, 24],
                           raw=f"/o/g{host}/opendde-v2-1024-pool", t=f"2026-11-11T0{h}:0{i}:00Z") for i in range(6)]
        lines += [r | {"raw": f"/o/g{host}/" + r["raw"].rsplit("/", 1)[1], "part": "wh", "board_type": None,
                       "aiclk_mhz": 1000, "host": host,
                       "t": r["t"].replace("T00", f"T0{h - 1}").replace("T02", f"T0{h + 1}")} for r in controls("s", b=b)]
    src = tmp_path / "r.jsonl"
    src.write_text("".join(json.dumps(x) + "\n" for x in lines))
    void, charge = V.control_voids([str(src)])
    assert not void
    rule = lambda r, arch: void.get(r.get("raw")) or V.check(r, arch)  # noqa: E731
    ok = lambda r: V.M.admit(r | {"chips": 8}, ".", V.MODEL, V.REF, rule, V.BH_BOARDS)[1] is None  # noqa: E731
    runs = V.concurrent_lines(V.pool_lines([str(src)], void, charge, tmp_path / "p.jsonl"), ok)
    tt, rej = V.M.tt_side([str(runs)], ".", V.MODEL, V.REF, rule, V.BH_BOARDS,
                          scale=lambda r: r.get("control_factor", 1.0))
    c = V.charged(tt["wh"][1024], charge)
    f2 = round(60 / 66, 4)
    assert c["chips"] == 8 and c["rounds"] == 6 and c["host"] == "b1+b2+b3+b4"
    assert [b["control_factor"] for b in c["concurrent"]] == [1.0, f2, 1.0, 1.0]
    assert c["predictions_per_s_measured"] == 0.08 and c["predictions_per_s"] == round(0.02 * (3 + f2), 6)
    assert rej["2 WH chips"] == 30  # every 2-chip session round is still rejected on its own
    V.M.MIN_WH_CHIPS, old = 10, V.M.MIN_WH_CHIPS  # four boxes x 2 chips cannot make a 10-chip cell
    try:
        assert "concurrent" not in "".join(open(V.concurrent_lines(V.pool_lines([str(src)], void, charge,
                                                                                 tmp_path / "q.jsonl"), ok)))
    finally:
        V.M.MIN_WH_CHIPS = old


def stream_line(chip, chip_wall, folds=5, chips=8, **kw):
    """One free-running chip as run.py --stream writes it: folds back to back, rate = folds / its own wall."""
    rate = folds / chip_wall
    return tt_round("s", 512, round(1 / rate, 3), 1000, part="wh", chips=chips, timing="stream", folds=folds,
                    chip=chip, chip_wall_s=chip_wall, **kw) | {"predictions_per_s": chips * rate}


def test_stream_cell_is_the_median_chip_never_mixed(tmp_path, monkeypatch):
    """D-ko-327: a streamed WH session is one line per chip; the cell is the median chip, and a lockstep session
    pooled under the same pool raw stays its own run, so no cell mixes the two timings."""
    V = load()
    monkeypatch.setattr(V.M, "on_main", lambda sha, repo, ref: True)
    lines = [stream_line(c, 100.0 + 2 * c, raw="/o/g1/opendde-v2-512-pool", t=f"2026-11-11T01:00:0{c}Z") for c in range(8)]
    lines += [tt_round("s", 512, 10.0, 1000, part="wh", chips=8, raw="/o/g2/opendde-v2-512-pool",
                       t=f"2026-11-11T01:00:0{i}Z") for i in range(5)]  # lockstep: 8 chips per 10 s round, faster
    for g in ("g1", "g2"):
        lines += [r | {"raw": f"/o/{g}/" + r["raw"].rsplit("/", 1)[1], "part": "wh", "board_type": None,
                       "aiclk_mhz": 1000} for r in controls("s")]
    lines.append(stream_line(0, 10.0, folds=4, raw="/o/g3/opendde-v2-512"))  # 4 folds: under the protocol's 5
    src = tmp_path / "r.jsonl"
    src.write_text("".join(json.dumps(x) + "\n" for x in lines))
    void, charge = V.control_voids([str(src)])
    rule = lambda r, arch: void.get(r.get("raw")) or V.check(r, arch)  # noqa: E731
    pooled = V.pool_lines([str(src)], void, charge, tmp_path / "p.jsonl")
    runs = {(r["raw"], V.M.timing(r)) for r in V.M.jsonl(pooled) if r.get("phase") == "measure"}
    assert ("box:/o/pool-512", "stream") in runs and ("box:/o/pool-512", "lockstep") in runs
    # without the faster lockstep run the cell is the streamed one: median chip of 8 = (5/106 + 5/108) / 2
    only = tmp_path / "s.jsonl"
    only.write_text("".join(json.dumps(r) + "\n" for r in V.M.jsonl(pooled) if V.M.timing(r) == "stream"
                            or r.get("model") == "opendde"))
    tt, _ = V.M.tt_side([str(only)], ".", V.MODEL, V.REF, rule, V.BH_BOARDS)
    c = tt["wh"][512]
    assert c["timing"] == "stream" and c["rounds"] == 8 and {r["timing"] for r in c["lines"]} == {"stream"}
    assert c["predictions_per_s"] / c["chips"] == pytest.approx((5 / 106 + 5 / 108) / 2, abs=1e-6)
    assert c["min"] / 8 == pytest.approx(5 / 114, abs=1e-6)
    tt, _ = V.M.tt_side([str(pooled)], ".", V.MODEL, V.REF, rule, V.BH_BOARDS)
    c = tt["wh"][512]  # both runs full: the faster one is the cell, alone
    assert c["timing"] == "lockstep" and {V.M.timing(r) for r in c["lines"]} == {"lockstep"}
    assert V.M.evidence_line(c["lines"][0])["timing"] == "lockstep"
    assert "concurrent" not in "".join(open(V.concurrent_lines(pooled, lambda r: True)))  # stream never sums boxes


def test_run_stream_one_line_per_chip(monkeypatch):
    """run.py --stream: one start, each chip's folds back to back, its rate = folds / (its last output - start), its
    clock read only inside its own stretch; a chip with a failed fold is discarded alone."""
    sys.path.insert(0, str(REPO / "perf"))
    spec = importlib.util.spec_from_file_location("fair_run", REPO / "perf/mol1/fair/run.py")
    R = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(R)
    import queue
    import types

    t0 = 1000.0
    q = queue.Queue()
    for c, per in ((3, 20.0), (7, 25.0)):
        for i in range(5):
            q.put({"chip": c, "seed": i, "t0": t0 + per * i, "t1": t0 + per * (i + 1), "tokens": 512,
                   "err": "boom" if (c, i) == (7, 2) else None, "finite": True, "samples": 5, "coords_sha256": "x",
                   "plddt": 0.9, "ptm": None, "iptm": None, "struct_dir": "d", "finish": "overlap"})

    class Clk:
        load = [0.5]

        def __enter__(self):
            return self

        def __exit__(self, *e):
            return False

        def summary(self, windows=None):
            assert windows == {0: (t0, t0 + 100), 1: (t0, t0 + 125)}
            return {0: {"median": 1000, "min": 990, "n": 100}, 1: {"median": 1000, "min": 980, "n": 125}}

    class Con(Clk):
        holders = set()

        def summary(self):
            return {"foreign_cores_median": 3.0}

    monkeypatch.setattr(R.clocksample, "during", lambda period: Clk())
    monkeypatch.setattr(R, "Contention", Con)
    monkeypatch.setattr(R.time, "time", lambda: t0)
    out = []
    a = types.SimpleNamespace(chips=[7, 3], rounds=5, part="wh", max_foreign_cores=1.0, quiet_timeout=1,
                              stream=True, hang_s=900)
    barrier = types.SimpleNamespace(wait=lambda: None)

    def judge(rec, rs, aiclk, con, waited, loud):
        bad = [r for r in rs if r["err"]]
        if bad:
            rec["discard"] = "error"
        return not bad

    good = R.stream(a, barrier, q, out.append, judge, 512, {"w": 1}, ("chip", "seed", "err"), [])
    assert good == 1 and [r["chip"] for r in out] == [7, 3]
    r7, r3 = out
    assert r3["chip_predictions_per_s"] == 0.05 and r3["predictions_per_s"] == 0.1 and r3["wall_s"] == 20.0
    assert r7["chip_predictions_per_s"] == 0.04 and r7["discard"] == "error" and r7["aiclk_min_mhz"] == 980
    assert r3["aiclk_per_chip"] == {3: 1000} and r3["stream_wall_s"] == 125.0 and len(r3["per_chip"]) == 5


def test_run_collect_stops_a_round_on_silent_chips():
    """run.py collect(): after the first result, a chip silent for --hang-s is named, every chip process is killed and
    the run exits rc 6 (g401 waited 2 h on 4 hung chips)."""
    sys.path.insert(0, str(REPO / "perf"))
    spec = importlib.util.spec_from_file_location("fair_run", REPO / "perf/mol1/fair/run.py")
    R = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(R)
    import queue
    import types

    q = queue.Queue()
    q.put({"chip": 3, "t0": 0.0, "t1": 10.0})
    killed, out = [], []
    procs = [types.SimpleNamespace(kill=lambda c=c: killed.append(c)) for c in (3, 7)]
    a = types.SimpleNamespace(chips=[3, 7], hang_s=0.05, stream=False)
    with pytest.raises(SystemExit) as e:
        R.collect(a, q, 2, procs, out.append, 1)
    assert e.value.code == 6 and killed == [3, 7]
    assert out[-1]["phase"] == "hang" and out[-1]["chips_silent"] == [7] and out[-1]["results"] == 1


def test_grade_check(tmp_path):
    """D-ko-342: a run may precede its grade, but its lines count only once QUALITY.json grades its sha on that arch."""
    V = load()
    q = tmp_path / "QUALITY.json"
    q.write_text(json.dumps({"graded_shas": {"wh": ["8da4144a85c281e05391a6779d365814fa6ad06a"], "bh": ["842d384edcd9"]}}))
    g = V.grade_check(q, tmp_path)                                   # no git here: sha prefix only
    assert g({"sha": "8da4144a85c281e05391a6779d365814fa6ad06a"}, "wh") is None
    assert g({"sha": "8da4144a8"}, "wh") is None                     # short sha on the line
    assert g({"sha": "842d384edcd90c79f564eab49af5121c3e15edd0"}, "bh") is None
    assert g({"sha": "8da4144a8"}, "bh").startswith("ungraded")      # graded on WH only
    assert g({"sha": "65bc940b1"}, "wh").startswith("ungraded") and g({"sha": ""}, "wh").startswith("ungraded")


def test_grade_check_keys_model_bytes(tmp_path):
    """A perf/ or tests/ commit or a version bump on a graded head keeps the grade; a tt_bio or dependency change
    voids it (D-ko-345)."""
    V = load()
    git = lambda *a: subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *a], cwd=tmp_path,
                                    check=True, capture_output=True, text=True).stdout.strip()  # noqa: E731
    git("init", "-q")
    for d, f in (("tt_bio", "m.py"), ("perf", "p.py"), (".", "pyproject.toml")):
        (tmp_path / d).mkdir(exist_ok=True)
        (tmp_path / d / f).write_text('[project]\nversion = "0.42.0"\ndependencies = ["torch"]\n' if d == "." else "0")
    git("add", "."); git("commit", "-qm", "graded")
    graded = git("rev-parse", "HEAD")
    shas = {}
    edits = {"harness": ("perf/p.py", "harness"), "model": ("tt_bio/m.py", "model"),
             "bump": ("pyproject.toml", '[project]\nversion = "0.43.0"\ndependencies = ["torch"]\n'),
             "deps": ("pyproject.toml", '[project]\nversion = "0.42.0"\ndependencies = ["torch", "jax"]\n')}
    for name, (path, text) in edits.items():
        git("checkout", "-q", graded)
        (tmp_path / path).write_text(text)
        git("commit", "-qam", name)
        shas[name] = git("rev-parse", "HEAD")
    q = tmp_path / "QUALITY.json"
    q.write_text(json.dumps({"graded_shas": {"wh": [graded]}}))
    g = V.grade_check(q, tmp_path)
    assert g({"sha": shas["harness"]}, "wh") is None
    assert g({"sha": shas["harness"][:9]}, "wh") is None
    assert g({"sha": shas["bump"]}, "wh") is None
    assert g({"sha": shas["model"]}, "wh").startswith("ungraded")
    assert g({"sha": shas["deps"]}, "wh").startswith("ungraded")
    assert g({"sha": shas["harness"]}, "bh").startswith("ungraded")
    assert g({"sha": "deadbeef0123"}, "wh").startswith("ungraded")   # unknown sha
