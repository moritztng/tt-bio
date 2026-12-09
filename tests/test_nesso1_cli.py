"""Host-only contract tests for the `tt-bio affinity` CLI wiring.

Pins: the command exists and accepts nesso1; nesso1 is deliberately NOT a predict
--model choice (it folds nothing, so it must not ride the structure-writing scheduler
path the seven fold models share); the seed default is on, because upstream is not
reproducible run to run. No device, no checkpoint, no network.
"""
from __future__ import annotations

from click.testing import CliRunner


def test_affinity_command_accepts_nesso1():
    from tt_bio.main import AFFINITY_MODELS, affinity_cmd

    assert "nesso1" in AFFINITY_MODELS
    model_opt = next(p for p in affinity_cmd.params if p.name == "model")
    assert list(model_opt.type.choices) == list(AFFINITY_MODELS)


def test_nesso1_is_not_a_predict_model():
    """predict writes structures, PAE/PDE and confidence and fans jobs across a
    scheduler built for that. Nesso-1 returns a scalar. Keeping it out of
    PREDICT_MODELS also keeps release_gate/perf_regression from deriving coverage
    for a model they cannot fold."""
    from tt_bio.main import PREDICT_MODELS, predict

    assert "nesso1" not in PREDICT_MODELS
    model_opt = next(p for p in predict.params if p.name == "model")
    assert "nesso1" not in model_opt.type.choices


def test_seed_defaults_to_repeatable():
    """The featurizer roto-translates every conformer off the global torch RNG, so
    upstream differs run to run (64/64 affinity values, max 0.058). Our default pins
    it; -1 is the opt-out."""
    from tt_bio.main import affinity_cmd
    from tt_bio.nesso1 import DEFAULT_SEED

    seed_opt = next(p for p in affinity_cmd.params if p.name == "seed")
    assert seed_opt.default is None  # resolved to DEFAULT_SEED in the body
    assert isinstance(DEFAULT_SEED, int)


def test_help_lists_the_outputs():
    from tt_bio.main import affinity_cmd

    out = CliRunner().invoke(affinity_cmd, ["--help"])
    assert out.exit_code == 0
    for token in ("affinity.csv", "_affinity.json", "--trunk", "--num_workers"):
        assert token in out.output, token


def test_a_screen_spreads_across_cards(tmp_path, monkeypatch):
    """--devices 0,1 runs one process per card, each on every other input, and merges them
    into one out_dir: one affinity.csv in input order, every <id>_affinity.json beside it."""
    import csv
    import subprocess

    from tt_bio import main as M

    data = tmp_path / "in"
    data.mkdir()
    for stem in ("a", "b", "c"):
        (data / f"{stem}.yaml").write_text("version: 1\n")
    monkeypatch.setattr(M, "_local_cards", lambda devices, n: [5, 7])
    calls = []

    class FakeProc:
        def __init__(self, argv):
            calls.append(argv)
            i, n = map(int, argv[argv.index("--shard") + 1].split("/"))
            out = __import__("pathlib").Path(argv[argv.index("--out_dir") + 1])
            out.mkdir(parents=True)
            stems = ["a", "b", "c"][i::n]
            with (out / "affinity.csv").open("w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["id", "n_tokens", "seconds", "error"])
                for s in reversed(stems):
                    w.writerow([s, 10, 1.0, ""])
                    (out / f"{s}_affinity.json").write_text("{}")
            (out / "processed").mkdir()

        def wait(self):
            return 0

    monkeypatch.setattr(subprocess, "Popen", FakeProc)
    out_dir = tmp_path / "out"
    res = CliRunner().invoke(M.affinity_cmd, [str(data), "--devices", "5,7", "--trunk", "fp32",
                                              "--out_dir", str(out_dir)])
    assert res.exit_code == 0, res.output
    assert [c[c.index("--devices") + 1] for c in calls] == ["5", "7"]
    assert all("--trunk" in c and c[c.index("--trunk") + 1] == "fp32" for c in calls)
    with (out_dir / "affinity.csv").open() as fh:
        assert [r["id"] for r in csv.DictReader(fh)] == ["a", "b", "c"]
    assert sorted(p.name for p in out_dir.glob("*_affinity.json")) == [
        "a_affinity.json", "b_affinity.json", "c_affinity.json"]
    assert sorted(p.name for p in (out_dir / "processed").iterdir()) == ["card5", "card7"]
    assert not list(out_dir.glob(".card*"))


def test_second_multi_card_run_into_same_out_dir_replaces_processed(tmp_path, monkeypatch):
    """Re-running multi-card affinity into the same --out_dir replaces non-empty
    processed/card* directories instead of failing with OSError ENOTEMPTY (#41),
    clears stale .card* scratch dirs, and avoids half-merging if a card fails."""
    import csv
    import json
    import subprocess

    from tt_bio import main as M

    data = tmp_path / "in"
    data.mkdir()
    for stem in ("lig1", "lig2", "lig3"):
        (data / f"{stem}.yaml").write_text("version: 1\n")
    monkeypatch.setattr(M, "_local_cards", lambda devices, n: [0, 1, 2])
    run_idx = [0]
    fail_card = [None]

    class FakeProc:
        def __init__(self, argv):
            i, n = map(int, argv[argv.index("--shard") + 1].split("/"))
            card = int(argv[argv.index("--devices") + 1])
            out = __import__("pathlib").Path(argv[argv.index("--out_dir") + 1])
            out.mkdir(parents=True, exist_ok=True)
            if fail_card[0] == card:
                self._rc = 2
                return
            self._rc = 0
            stems = ["lig1", "lig2", "lig3"][i::n]
            tag = f"run{run_idx[0]}"
            with (out / "affinity.csv").open("w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["id", "n_tokens", "seconds", "affinity_pred_value", "error"])
                for s in stems:
                    w.writerow([s, 10, 1.0, float(run_idx[0]), ""])
                    (out / f"{s}_affinity.json").write_text(json.dumps({"run": tag}))
            proc = out / "processed"
            proc.mkdir(exist_ok=True)
            (proc / "manifest.json").write_text(json.dumps({"run": tag, "card": card}))

        def wait(self):
            return self._rc

    monkeypatch.setattr(subprocess, "Popen", FakeProc)
    out_dir = tmp_path / "affinity"

    # First run populates non-empty affinity/processed/card{0,1,2}.
    run_idx[0] = 1
    res1 = CliRunner().invoke(M.affinity_cmd, [str(data), "--devices", "0,1,2,3",
                                               "--out_dir", str(out_dir)])
    assert res1.exit_code == 0, res1.output
    assert json.loads((out_dir / "processed" / "card0" / "manifest.json").read_text())["run"] == "run1"

    # Seed a stale .card0 file from a hypothetical crashed run to confirm pre-clean.
    stale = out_dir / ".card0"
    stale.mkdir(parents=True, exist_ok=True)
    (stale / "stale_affinity.json").write_text("{}")

    # Second run into the same --out_dir must overwrite processed/card* cleanly.
    run_idx[0] = 2
    res2 = CliRunner().invoke(M.affinity_cmd, [str(data), "--devices", "0,1,2,3",
                                               "--out_dir", str(out_dir)])
    assert res2.exit_code == 0, (res2.output, res2.exception)
    for c in (0, 1, 2):
        assert json.loads((out_dir / "processed" / f"card{c}" / "manifest.json").read_text())["run"] == "run2"
    for stem in ("lig1", "lig2", "lig3"):
        assert json.loads((out_dir / f"{stem}_affinity.json").read_text())["run"] == "run2"
    with (out_dir / "affinity.csv").open() as fh:
        rows = list(csv.DictReader(fh))
    assert [r["id"] for r in rows] == ["lig1", "lig2", "lig3"]
    assert all(r["affinity_pred_value"] == "2.0" for r in rows)
    assert not (out_dir / "stale_affinity.json").exists()
    assert not list(out_dir.glob(".card*"))

    # Third run where card 1 fails before scoring: must not half-merge card 0's run3 files.
    run_idx[0] = 3
    fail_card[0] = 1
    res3 = CliRunner().invoke(M.affinity_cmd, [str(data), "--devices", "0,1,2,3",
                                               "--out_dir", str(out_dir)])
    assert res3.exit_code != 0
    assert json.loads((out_dir / "lig1_affinity.json").read_text())["run"] == "run2"
    assert json.loads((out_dir / "processed" / "card0" / "manifest.json").read_text())["run"] == "run2"


def test_one_record_that_raises_does_not_end_the_screen(tmp_path, monkeypatch):
    """A device failure on one ligand is that ligand's error row; the rest still score."""
    import types

    import torch

    import tt_bio.nesso1 as n1
    import tt_bio.nesso1_input as inp

    ids = ["a", "big", "c"]
    manifest = types.SimpleNamespace(records=[types.SimpleNamespace(id=i) for i in ids])
    dataset = [{"id": i} for i in ids]
    monkeypatch.setattr(inp, "prepare", lambda *a, **k: (dataset, manifest, ["x_bad"]))
    monkeypatch.setattr(inp, "collate", lambda item: {"id": item["id"], "token_pad_mask": torch.ones(1, 8)})

    class Model:
        predict_args: dict = {}

        def predict(self, feats):
            if feats["id"] == "big":
                raise RuntimeError("TT_FATAL @ bank_manager.cpp:439: false\nOut of Memory")
            return {"affinity_pred_value": torch.tensor([0.5]),
                    "affinity_probability_binary": torch.tensor([0.25])}

    monkeypatch.setattr(n1.Nesso1, "from_pretrained", classmethod(lambda cls, *a, **k: Model()))
    seen = []
    rows = n1.screen(tmp_path, tmp_path / "out", use_tenstorrent=False, progress=seen.append)
    by_id = {r["id"]: r for r in rows}
    assert by_id["a"]["affinity_pred_value"] == 0.5 and by_id["c"]["affinity_pred_value"] == 0.5
    assert by_id["big"]["error"].startswith("RuntimeError: ")
    assert by_id["x_bad"]["error"] == "could not be parsed"
    assert [r["id"] for r in seen] == ["a", "big", "c"]
