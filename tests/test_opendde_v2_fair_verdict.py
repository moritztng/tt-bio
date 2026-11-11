"""Card-free: perf/opendde-v2/fair/verdict.py turns runs into the VERDICT.json and evidence the bring-up gate reads."""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


def load():
    spec = importlib.util.spec_from_file_location("opendde-v2_verdict", REPO / "perf/opendde-v2/fair/verdict.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def tt_round(sha, size, wall, mhz, part="p150a", chips=1, **kw):
    return {"kind": "warm", "phase": "measure", "model": "opendde-v2", "part": part, "board_type": part if part in
            ("p150a", "p300c") else None, "chips": chips, "chip_ids": list(range(chips)), "batch": 1, "sha": sha,
            "size": size, "tokens": size, "predictions": chips, "wall_s": wall, "predictions_per_s": chips / wall,
            "work": {"recycling_steps": 10, "sampling_steps": 200, "diffusion_samples": 5}, "aiclk_mhz": mhz,
            "aiclk_min_mhz": mhz, "host": "box", "firmware": "fw", "raw": f"/r/{part}{size}", "t": "2026-11-11T00:00:00Z",
            "per_chip": [{"coords_sha256": "x"}] * chips, "msa": "frozen", **kw}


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
    runs = tmp_path / "runs.jsonl"
    lines = [tt_round(sha, s, 10.0, 1350) for s in V.SIZES for _ in range(5)]
    lines += [tt_round(sha, s, 20.0, 1000, part="wh", chips=8) for s in V.SIZES for _ in range(5)]
    lines.append(tt_round(sha, 512, 1.0, 900))                                       # BH clock artifact
    lines.append(tt_round(sha, 512, 1.0, 1350, work={"recycling_steps": 3}))         # fewer recycles: a cheat
    lines.append(tt_round(sha, 512, 1.0, 1350, msa="cli"))                           # MSA searched, not frozen
    runs.write_text("".join(json.dumps(x) + "\n" for x in lines))
    (st / "evidence/gpu-b200.jsonl").write_text("".join(json.dumps(
        {"kind": "warm", "size": s, "predictions": 1, "wall_s": 2.0, "arm": "a", "batch": 1, "session": "s",
         "gpu": "NVIDIA B200"}) + "\n" for s in V.SIZES for _ in range(5)))
    monkeypatch.setattr(sys, "argv", ["v", "--runs", str(runs), "--state", str(st), "--repo", str(REPO)])
    V.main()
    v = json.loads((st / "VERDICT.json").read_text())
    c = v["sizes"]["512"]
    # BH: 0.1 pred/s/chip at $5000 a chip vs 0.5 pred/s at $8750 a B200 -> (0.1/5000)/(0.5/8750) = 0.35
    assert c["galaxy_bh"]["ratio"] == pytest.approx(0.35) and c["galaxy_bh"]["rounds"] == 5
    assert c["galaxy_wh"]["ratio"] == pytest.approx((0.4 / 8 / 2000) / (0.5 / 8750), abs=1e-3)
    assert c["galaxy_bh"]["sha"] == sha and c["b200"]["gpu"] == "NVIDIA B200"
    assert sum(v["tt_rejected_measure_rounds"].values()) == 3
    ev = [json.loads(x) for x in (st / "evidence/tt-galaxy_bh.jsonl").read_text().splitlines()]
    assert len(ev) == 15 and all(e["kind"] == "warm" and e["chips"] == 1 and e["sha"] == sha for e in ev)
    row = json.loads((st / "rows/opendde-v2-fair-tt.json").read_text())
    assert row["verdict"] == "FAIL" and row["status"] == "done" and set(row["platforms"]) == {"galaxy_bh", "galaxy_wh"}


def test_bh_board_admission(monkeypatch):
    """OpenDDE-v2 admits a qb2 p300c chip as galaxy_bh while qb1 is out (D-ko-19); Mol-1 still admits only p150a, and a
    line whose board is not the part it claims, or a dev line, is never evidence."""
    V = load()
    monkeypatch.setattr(V.M, "on_main", lambda sha, repo, ref: True)
    ok = tt_round("s", 512, 10.0, 1350, part="p300c")
    assert V.M.admit(ok, ".", "opendde-v2", "r", V.check, V.BH_BOARDS) == ("bh", None)
    assert V.M.admit(ok, ".", "opendde-v2", "r", V.check)[1] == "part p300c"
    assert V.M.admit(ok | {"board_type": "p150a"}, ".", "opendde-v2", "r", V.check, V.BH_BOARDS)[1] == "board p150a"
    assert V.M.admit(tt_round("s", 512, 10.0, 1350, part="dev"), ".", "opendde-v2", "r", V.check, V.BH_BOARDS)[0] is None
