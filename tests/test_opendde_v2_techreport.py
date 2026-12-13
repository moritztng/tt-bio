"""Card-free test of perf/opendde_v2/techreport/build.py on a synthetic state tree."""
import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "techreport_build", Path(__file__).resolve().parents[1] / "perf/opendde_v2/techreport/build.py")
build = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build)

WORK = {"recycling_steps": 10, "sampling_steps": 200, "diffusion_samples": 5}


def state(tmp_path, wh_pps=(0.10, 0.12, 0.11), gpu_wall=(10.0, 10.0, 10.0)):
    s = tmp_path / "opendde-v2"
    (s / "evidence").mkdir(parents=True)
    raw = "/x/opendde-v2-256"
    wh = [{"kind": "warm", "size": 256, "predictions_per_s": p, "raw": raw, "sha": "a" * 40, "part": "wh",
           "chips": 8} for p in wh_pps]
    gpu = [{"kind": "warm", "size": 256, "arm": "fp32-tf32-cueq", "session": "s1", "predictions": 1, "wall_s": w,
            "raw": "/g/k1", "sm_mhz_busy_median": 1965.0, "util_pct_median": 100.0,
            "knobs": {"dtype": "fp32", "tf32": True, "fusion": True}} for w in gpu_wall]
    (s / "evidence/tt-galaxy_wh.jsonl").write_text("".join(json.dumps(x) + "\n" for x in wh))
    (s / "evidence/gpu-b200.jsonl").write_text("".join(json.dumps(x) + "\n" for x in gpu))
    usd = {"galaxy_wh": 2187.5, "galaxy_bh": 5000.0, "dgx_b200": 70269.26125}
    ratio = (0.11 / 8 / usd["galaxy_wh"]) / (0.1 / usd["dgx_b200"])
    verdict = {"verdict": "INCOMPLETE", "written": "2026-11-11T00:00:00Z", "work": WORK, "usd_per_chip": usd,
               "sizes": {"256": {
                   "b200": {"arm": "fp32-tf32-cueq", "session": "s1", "gpu": "B200", "predictions_per_s": 0.1,
                            "min": 0.1, "max": 0.1},
                   "galaxy_wh": {"predictions_per_s": 0.11, "min": 0.10, "max": 0.12, "chips": 8, "sha": "a" * 40,
                                 "host": "gwh", "arm": "normal", "raw": raw, "aiclk_mhz": [1000.0] * 3,
                                 "aiclk_min_mhz": 950, "firmware": "19.10.0.0", "ratio": round(ratio, 3)}},
                   "512": {"b200": {"arm": "fp32-tf32-cueq", "session": "s1", "gpu": "B200",
                                    "predictions_per_s": 0.1, "min": 0.1, "max": 0.1}}}}
    gpu512 = [dict(g, size=512) for g in gpu]
    with open(s / "evidence/gpu-b200.jsonl", "a") as f:
        f.write("".join(json.dumps(x) + "\n" for x in gpu512))
    (s / "VERDICT.json").write_text(json.dumps(verdict))
    (s / "PROTOCOL.md").write_text("# fair protocol (FROZEN 2026-11-11)\n")
    (s / "PRICES.json").write_text(json.dumps({
        "galaxy_wh": {"price_usd": 70000, "accelerators": 32, "price_kind": "vendor list", "source": "u (x)",
                      "accessed": "2026-11-11"},
        "_from_tt_bio_main": {"dgx_b200": {"price_usd": 562154.09, "accelerators": 8, "price_kind": "reseller"},
                              "galaxy_bh": {"price_usd": 160000, "accelerators": 32, "price_kind": "vendor list"}}}))
    return s, ratio


def test_builds_admitted_cells_only(tmp_path):
    s, ratio = state(tmp_path)
    out = tmp_path / "out"
    r = build.build(s, out)
    for f in ("TABLE.md", "table.csv", "figure.png", "figure.pdf", "METHODS.md", "EVIDENCE.md"):
        assert (out / f).stat().st_size > 100, f
    assert r["platforms"] == ["b200", "galaxy_wh"] and not r["final"]
    table = (out / "TABLE.md").read_text()
    assert f"{ratio:.2f}x" in table and "DRAFT" in table
    assert "512 Wormhole Galaxy" in r["missing"] and "| 512 | Wormhole" not in table  # absent, never zero
    assert "lines 1, 2, 3" in (out / "EVIDENCE.md").read_text()
    assert "AICLK median 1000 MHz" in (out / "METHODS.md").read_text()
    assert "re-time is owed" not in table  # WH at its 1000 MHz nominal is never flagged by the Blackhole floor


def test_blackhole_dip_below_floor_is_flagged():
    bh = {"platform": "galaxy_bh", "size": 512, "clock_min": 1062}
    ok = {"platform": "galaxy_bh", "size": 256, "clock_min": 1200}
    wh = {"platform": "galaxy_wh", "size": 512, "clock_min": 878}
    assert build.clamped(bh) and not build.clamped(ok) and not build.clamped(wh)
    assert "Blackhole at 512 tokens" in build.clamp_note([bh, ok, wh])
    assert build.clamp_note([ok, wh]) == ""


def test_refuses_verdict_that_disagrees_with_evidence(tmp_path):
    s, _ = state(tmp_path, wh_pps=(0.2, 0.2, 0.2))
    with pytest.raises(SystemExit, match="refusing"):
        build.build(s, tmp_path / "out")


def test_refuses_a_real_name(tmp_path, monkeypatch):
    monkeypatch.setattr(build, "FORBIDDEN", ("secret-model",))
    s, _ = state(tmp_path)
    v = json.loads((s / "VERDICT.json").read_text())
    v["sizes"]["256"]["b200"]["arm"] = "secret-model-arm"
    for f in ("gpu-b200.jsonl",):
        p = s / "evidence" / f
        p.write_text(p.read_text().replace("fp32-tf32-cueq", "secret-model-arm"))
    (s / "VERDICT.json").write_text(json.dumps(v).replace("fp32-tf32-cueq", "secret-model-arm"))
    with pytest.raises(SystemExit, match="codename"):
        build.build(s, tmp_path / "out")


def charge(s, factor_seen, before=100.0, after=125.0):
    v = json.loads((s / "VERDICT.json").read_text())
    c = v["sizes"]["256"]["galaxy_wh"]
    ctl = {"before_s": before, "after_s": after, "factor": factor_seen}
    c |= {"control": ctl, "predictions_per_s_measured": 0.11, "predictions_per_s": round(0.11 * factor_seen, 6),
          "ratio": round((0.11 * factor_seen / 8 / 2187.5) / (0.1 / 70269.26125), 3)}
    v["tt_control_charge"] = {c["raw"]: ctl}
    (s / "VERDICT.json").write_text(json.dumps(v))


def test_control_charge_is_rederived_and_named(tmp_path):
    s, _ = state(tmp_path)
    charge(s, 0.8)
    out = tmp_path / "out"
    build.build(s, out)
    assert "factors 0.800 to 0.800" in (out / "METHODS.md").read_text()
    assert "control charge 0.8" in (out / "EVIDENCE.md").read_text()


def test_control_factor_from_rounded_seconds_is_accepted(tmp_path):
    s, _ = state(tmp_path)
    charge(s, 0.9671, before=62.66, after=60.59)  # 60.59/62.66 = 0.96696; the verdict's unrounded times gave 0.9671
    build.build(s, tmp_path / "out")


def test_refuses_a_control_factor_its_controls_do_not_give(tmp_path):
    s, _ = state(tmp_path)
    charge(s, 0.9)  # controls 100 s / 125 s give 0.8
    with pytest.raises(SystemExit, match="control factor"):
        build.build(s, tmp_path / "out")


def test_pooled_cell_charges_each_round_its_own_session(tmp_path):
    """D-ko-100: a cell pooled from short sessions; each round is charged its session's control drift and the cell
    rate is the median of the charged rounds."""
    s, _ = state(tmp_path)
    ctl = {"/o/g1/opendde-v2-256-pool": {"before_s": 100.0, "after_s": 125.0, "factor": 0.8},
           "/o/g2/opendde-v2-256-pool": {"before_s": 100.0, "after_s": 100.0, "factor": 1.0}}
    rounds = [("/o/g1/opendde-v2-256-pool", 0.10), ("/o/g1/opendde-v2-256-pool", 0.12), ("/o/g2/opendde-v2-256-pool", 0.11)]
    (s / "evidence/tt-galaxy_wh.jsonl").write_text("".join(json.dumps(
        {"kind": "warm", "size": 256, "predictions_per_s": p, "raw": r, "sha": "a" * 40, "part": "wh", "chips": 8})
        + "\n" for r, p in rounds))
    v = json.loads((s / "VERDICT.json").read_text())
    c = v["sizes"]["256"]["galaxy_wh"]
    rate = 0.096  # charged rounds 0.08, 0.096, 0.11
    c |= {"raw": "/o/pool-256", "predictions_per_s": rate, "predictions_per_s_measured": 0.11,
          "pool": [{"raw": r, "rounds": 1, "chip_ids": [0]} | x for r, x in ctl.items()],
          "ratio": round((rate / 8 / 2187.5) / (0.1 / 70269.26125), 3)}
    v["tt_control_charge"] = ctl
    (s / "VERDICT.json").write_text(json.dumps(v))
    out = tmp_path / "out"
    r = build.build(s, out)
    assert set(ctl) <= set(r["evidence_paths"])
    assert "pools the rounds" in (out / "METHODS.md").read_text()
    assert "session `/o/g1/opendde-v2-256-pool`" in (out / "EVIDENCE.md").read_text()
    v["tt_control_charge"]["/o/g2/opendde-v2-256-pool"]["factor"] = 0.9  # ledger disagrees with the cell
    (s / "VERDICT.json").write_text(json.dumps(v))
    with pytest.raises(SystemExit, match="control factor"):
        build.build(s, tmp_path / "out2")


def test_b200_cell_is_its_batch_and_mps_rung(tmp_path):
    """A batched MPS verdict cell is re-derived from that rung's lines only, not from the same arm's K=1 lines, and
    the reference arm is still shown at one complex per GPU from the session that ran it."""
    s, _ = state(tmp_path)
    v = json.loads((s / "VERDICT.json").read_text())
    fast = {"kind": "warm", "size": 256, "arm": "bf16-cueq-fastln", "session": "s2", "raw": "/g/f",
            "sm_mhz_busy_median": 1965.0, "util_pct_median": 100.0, "knobs": {"dtype": "bf16", "mps": False},
            "predictions": 1, "wall_s": 8.0}
    lines = [fast] * 3 + [dict(fast, batch=4, workers=4, predictions=4, wall_s=20.0,
                               knobs={"dtype": "bf16", "mps": True}, raw="/g/f-mps")] * 3
    with open(s / "evidence/gpu-b200.jsonl", "a") as f:
        f.write("".join(json.dumps(x) + "\n" for x in lines))
    v["sizes"]["256"]["b200"] = {"arm": "bf16-cueq-fastln", "session": "s2", "batch": 4, "mode": "mps",
                                 "predictions_per_s": 0.2, "min": 0.2, "max": 0.2}
    v["sizes"]["256"]["galaxy_wh"].pop("ratio")
    (s / "VERDICT.json").write_text(json.dumps(v))
    out = tmp_path / "out"
    build.build(s, out)
    table = (out / "TABLE.md").read_text()
    assert "| 256 | DGX B200 | bf16-cueq-fastln | 4 (MPS) | s2 | 5.0 |" in table
    assert "| 256 | DGX B200 (reference arm) | fp32-tf32-cueq | 1 | s1 | 10.0 |" in table
    assert "one complex per chip at 256" in table
    assert "4 at 256" in (out / "METHODS.md").read_text()
    v["sizes"]["256"]["b200"]["predictions_per_s"] = 0.125  # the K=1 lines' rate: must not be accepted
    (s / "VERDICT.json").write_text(json.dumps(v))
    with pytest.raises(SystemExit, match="refusing"):
        build.build(s, out)
