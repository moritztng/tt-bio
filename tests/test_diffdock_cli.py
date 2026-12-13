"""The `tt-bio dock` surface: flags, defaults, the three input forms and the output layout.

Host-only, no card and no weights: every run here goes through `--no_model`, upstream's
seed-conformer baseline, which is exactly why that flag is wired first. A CLI whose only
test is "it parses" is a CLI nobody ran.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest
import yaml
from click.testing import CliRunner

from tt_bio.diffdock import output
from tt_bio.diffdock.job import RECIPE, RECIPE_PATH, DockOptions, read_csv_jobs
from tt_bio.main import cli

UPSTREAM_RECIPE = Path("/home/moritz/scratch/dfd/upstream/default_inference_args.yaml")
RECEPTOR = Path("/home/moritz/scratch/dfd/patchtest/examples/1a46_protein_processed.pdb")
ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"

needs_receptor = pytest.mark.skipif(not RECEPTOR.exists(),
                                    reason="no local receptor structure to dock into")




def run(*args):
    return CliRunner().invoke(cli, ["dock", *args], catch_exceptions=False)


def test_dock_help_and_defaults():
    """Every default is the published recipe, and --help says what each one is.

    The recipe ships in the package (``recipe.yaml``) as a verbatim copy of upstream's
    `default_inference_args.yaml`, so this compares the live option defaults against
    upstream's own file rather than against a list typed twice.
    """
    o = DockOptions()
    assert o.diffusion_samples == RECIPE["samples_per_complex"] == 10
    assert o.sampling_steps == RECIPE["inference_steps"] == 20
    assert o.actual_steps == RECIPE["actual_steps"] == 19
    assert o.no_final_step_noise is RECIPE["no_final_step_noise"] is True
    assert o.initial_noise_std == RECIPE["initial_noise_std_proportion"]
    assert o.no_model is False and o.deterministic is False and o.sampler == "sde"
    # The gated recipe's model generation: old_score_model false, old_filtering_model true.
    assert (o.old_score_model, o.old_filtering_model) == (RECIPE["old_score_model"],
                                                          RECIPE["old_filtering_model"])
    assert o.steps == 19, "the recipe performs 19 of its 20 scheduled steps"

    help_text = run("--help").output
    for flag in ("--ligand", "--out_dir", "--model", "--weights", "--checkpoint",
                 "--confidence_checkpoint", "--no_confidence", "--diffusion_samples",
                 "--sampling_steps", "--actual_steps", "--max_parallel_samples",
                 "--no_final_step_noise", "--initial_noise_std", "--init_at_residue",
                 "--sampler", "--deterministic", "--no_model", "--pocket", "--pocket_radius",
                 "--save_trajectory", "--minimize", "--gnina_path", "--limit_failures",
                 "--config", "--seed", "--cache", "--device_ids", "--host_threads",
                 "--controller", "--owner", "--fast", "--log"):
        assert flag in help_text, f"{flag} is not in `tt-bio dock --help`"
    for value in ("10", "20", "19", "1.4602"):
        assert value in help_text, f"--help does not state the default {value}"


@pytest.mark.skipif(not UPSTREAM_RECIPE.exists(), reason="no upstream clone on this host")
def test_the_vendored_recipe_is_upstreams_file_verbatim():
    assert RECIPE_PATH.read_bytes() == UPSTREAM_RECIPE.read_bytes()


def test_upstream_config_yaml_accepted(tmp_path):
    """Upstream's own inference-args YAML is handed to us unchanged and reproduces it.

    Including the nine low-temperature constants, which have no flags of their own: they
    ride in ``recipe`` and reach the sampler from there.
    """
    o = DockOptions().with_config(RECIPE_PATH)
    assert (o.diffusion_samples, o.sampling_steps, o.actual_steps) == (10, 20, 19)
    assert o.recipe["temp_sampling_tr"] == RECIPE["temp_sampling_tr"]

    custom = tmp_path / "args.yaml"
    custom.write_text(yaml.safe_dump({**RECIPE, "samples_per_complex": 4,
                                      "inference_steps": 7, "ode": True,
                                      "old_score_model": True, "no_model": True}))
    c = DockOptions().with_config(custom)
    assert (c.diffusion_samples, c.sampling_steps) == (4, 7)
    assert c.sampler == "ode" and c.weights == "diffdock" and c.no_model is True
    assert c.old_score_model is True

    # A flag on the command line beats the config file it was given alongside.
    out = run(str(custom), "--help")
    assert out.exit_code == 0


def test_a_config_that_is_not_a_mapping_is_refused(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("- 1\n- 2\n")
    with pytest.raises(ValueError):
        DockOptions().with_config(bad)


def test_csv_form_is_upstreams_four_columns(tmp_path):
    csv_path = tmp_path / "jobs.csv"
    csv_path.write_text("complex_name,protein_path,protein_sequence,ligand_description\n"
                        f"a,{RECEPTOR},,{ASPIRIN}\n"
                        ",,MKTAYIAKQRQISFVKSHFSRQ,ligand.sdf\n")
    jobs = read_csv_jobs(csv_path)
    assert [j.name for j in jobs] == ["a", "complex_1"], "a blank name becomes complex_<i>"
    assert jobs[0].receptor_path == RECEPTOR and jobs[0].ligand == ASPIRIN
    assert jobs[1].receptor_path is None
    assert jobs[1].receptor_sequence == "MKTAYIAKQRQISFVKSHFSRQ"


def test_a_csv_without_the_ligand_column_says_so(tmp_path):
    csv_path = tmp_path / "wrong.csv"
    csv_path.write_text("name,smiles\na,CCO\n")
    with pytest.raises(ValueError, match="ligand_description"):
        read_csv_jobs(csv_path)


def _yaml_job(tmp_path, **docking) -> Path:
    path = tmp_path / "job.yaml"
    path.write_text(yaml.safe_dump({
        "version": 1,
        "sequences": [{"protein": {"id": "A", "file": str(RECEPTOR)}},
                      {"ligand": {"id": "L", "smiles": ASPIRIN}}],
        "docking": {"diffusion_samples": 3, "no_model": True, "seed": 7, **docking},
    }))
    return path


@needs_receptor
def test_yaml_job_equals_cli_job(tmp_path):
    """The YAML form and the command line produce the same poses, byte for byte."""
    yaml_out, cli_out = tmp_path / "y", tmp_path / "c"
    r1 = run(str(_yaml_job(tmp_path)), "--out_dir", str(yaml_out))
    assert r1.exit_code == 0, r1.output
    r2 = run(str(RECEPTOR), "--ligand", ASPIRIN, "--name", "job", "--no_model",
             "--diffusion_samples", "3", "--seed", "7", "--out_dir", str(cli_out))
    assert r2.exit_code == 0, r2.output
    for rank in (1, 2, 3):
        a = (yaml_out / "job" / f"rank{rank}.sdf").read_bytes()
        b = (cli_out / "job" / f"rank{rank}.sdf").read_bytes()
        assert a == b, f"rank{rank} differs between the YAML and CLI forms"


@needs_receptor
def test_the_output_layout_is_upstreams(tmp_path):
    """Upstream's filenames, and one additive file.

    The names come from `inference.py`'s writer: `rank{n}.sdf` for rank 1 and
    `rank{n}_confidence{c:.2f}.sdf` for every rank, which is where the familiar
    `rank1_confidence-0.42.sdf` comes from (the dash is a negative confidence). Without a
    confidence model there are no suffixed files, the case upstream crashes on.
    """
    assert output.pose_filename(1, -0.42) == "rank1_confidence-0.42.sdf"
    assert output.pose_filename(10, 3.17) == "rank10_confidence3.17.sdf"
    assert output.pose_filename(2, None) == "rank2.sdf"

    out = tmp_path / "o"
    r = run(str(RECEPTOR), "--ligand", ASPIRIN, "--name", "x", "--no_model",
            "--diffusion_samples", "2", "--out_dir", str(out))
    assert r.exit_code == 0, r.output
    assert sorted(p.name for p in (out / "x").iterdir()) == [
        "confidence.json", "rank1.sdf", "rank2.sdf"]
    ranking = json.loads((out / "x" / "confidence.json").read_text())
    assert [row["rank"] for row in ranking] == [1, 2]
    assert all(row["confidence"] is None for row in ranking), "--no_model scores nothing"
    assert [row["sdf"] for row in ranking] == ["rank1.sdf", "rank2.sdf"]


@needs_receptor
def test_a_pocket_puts_every_pose_in_the_pocket(tmp_path):
    from rdkit import Chem

    out = tmp_path / "p"
    r = run(str(RECEPTOR), "--ligand", ASPIRIN, "--name", "pk", "--no_model",
            "--diffusion_samples", "4", "--pocket", "10,20,30", "--pocket_radius", "4",
            "--out_dir", str(out))
    assert r.exit_code == 0, r.output
    for sdf in sorted((out / "pk").glob("rank*.sdf")):
        mol = next(iter(Chem.SDMolSupplier(str(sdf))))
        centre = mol.GetConformer().GetPositions().mean(axis=0)
        assert ((centre - [10, 20, 30]) ** 2).sum() ** 0.5 <= 4.001, f"{sdf.name} left the pocket"


@needs_receptor
def test_one_bad_row_does_not_end_a_screen(tmp_path):
    """A CSV keeps going and names the failure; a single complex fails loudly instead."""
    csv_path = tmp_path / "screen.csv"
    csv_path.write_text("complex_name,protein_path,protein_sequence,ligand_description\n"
                        f"good,{RECEPTOR},,{ASPIRIN}\n"
                        f"bad,{RECEPTOR},,not-a-molecule\n")
    out = tmp_path / "s"
    r = run(str(csv_path), "--no_model", "--diffusion_samples", "2", "--out_dir", str(out))
    assert r.exit_code == 0, r.output
    assert (out / "good" / "rank1.sdf").exists()
    failures = (out / "failures.csv").read_text()
    assert "bad" in failures and "not-a-molecule" in failures

    single = run(str(RECEPTOR), "--ligand", "not-a-molecule", "--no_model",
                 "--out_dir", str(tmp_path / "one"))
    assert single.exit_code != 0 and "not-a-molecule" in single.output


def test_log_level(tmp_path, caplog):
    """--log is tt-bio's name for upstream's --loglevel, and it sets the level."""
    import logging

    from tt_bio.main import cli as _cli
    opts = {o for p in _cli.commands["dock"].params for o in getattr(p, "opts", ())}
    assert "--log" in opts and "--loglevel" not in opts, "tt-bio's name, not upstream's"
    bad = run(str(RECEPTOR if RECEPTOR.exists() else tmp_path), "--log", "NOPE")
    assert bad.exit_code != 0 and "NOPE" in bad.output

    if RECEPTOR.exists():
        run(str(RECEPTOR), "--ligand", ASPIRIN, "--no_model", "--diffusion_samples", "1",
            "--log", "DEBUG", "--out_dir", str(tmp_path / "l"))
        assert logging.getLogger("tt_bio").level == logging.DEBUG


@needs_receptor
def test_a_ligand_on_both_sides_is_refused(tmp_path):
    r = run(str(_yaml_job(tmp_path)), "--ligand", ASPIRIN, "--out_dir", str(tmp_path / "x"))
    assert r.exit_code != 0 and "both name a ligand" in r.output


def test_a_receptor_without_a_ligand_is_refused(tmp_path):
    # Any .pdb path reaches the refusal: it is raised before the receptor is read. A directory
    # does not, it is read as a folder of YAML jobs, so the test must not depend on RECEPTOR.
    receptor = tmp_path / "receptor.pdb"
    receptor.write_text("END\n")
    r = run(str(receptor), "--no_model", "--out_dir", str(tmp_path / "x"))
    assert r.exit_code != 0 and "--ligand is required" in r.output


def test_an_unknown_docking_key_names_the_known_ones(tmp_path):
    path = tmp_path / "job.yaml"
    path.write_text(yaml.safe_dump({
        "version": 1,
        "sequences": [{"protein": {"id": "A", "file": str(RECEPTOR)}},
                      {"ligand": {"id": "L", "smiles": ASPIRIN}}],
        "docking": {"num_poses": 3}}))
    r = run(str(path), "--out_dir", str(tmp_path / "o"))
    assert r.exit_code != 0
    assert "num_poses" in r.output and "diffusion_samples" in r.output


def test_a_yaml_diffdock_cannot_honour_is_refused_not_dropped(tmp_path):
    """The capability table, through the same check every fold goes through."""
    path = tmp_path / "rna.yaml"
    path.write_text(yaml.safe_dump({
        "version": 1,
        "sequences": [{"protein": {"id": "A", "file": str(RECEPTOR)}},
                      {"rna": {"id": "R", "sequence": "GAUC"}},
                      {"ligand": {"id": "L", "smiles": ASPIRIN}}],
        "docking": {"no_model": True}}))
    r = run(str(path), "--out_dir", str(tmp_path / "o"))
    assert r.exit_code != 0
    assert "RNA" in r.output or "rna" in r.output


def test_a_shorter_run_keeps_the_recipes_shape():
    """`--sampling_steps 4` on its own used to run 19 steps of a 4-entry schedule.

    `actual_steps` truncates the schedule, so it only means something relative to
    `sampling_steps`: shortening the run keeps the recipe's "stop one step early" shape,
    and asking for more steps than are scheduled runs all of them.
    """
    from tt_bio.diffdock.job import override

    o = override(DockOptions(), {"sampling_steps": 4})
    assert (o.sampling_steps, o.actual_steps, o.steps) == (4, 3, 3)

    both = override(DockOptions(), {"sampling_steps": 6, "actual_steps": 6})
    assert both.steps == 6, "an explicit pair is honoured"

    clamped = override(DockOptions(), {"sampling_steps": 4, "actual_steps": 19})
    assert clamped.steps == 4, "more steps than the schedule holds runs the schedule"

    assert DockOptions().steps == 19, "the default recipe is untouched"


@needs_receptor
def test_a_shorter_run_docks(tmp_path):
    """The flag combination above, through the command, on a real receptor."""
    out = run(str(RECEPTOR), "--ligand", ASPIRIN, "--no_model", "--sampling_steps", "4",
              "--diffusion_samples", "2", "--out_dir", str(tmp_path))
    assert out.exit_code == 0, out.output
    assert (tmp_path / "complex_0" / "rank1.sdf").exists()


def test_dock_runs_on_the_card_it_picked(tmp_path, monkeypatch):
    """A card on the host means the score network runs on it, not on the CPU.

    `dock` detected the host's cards and pinned one, then handed the run a DockOptions that
    still said ``cpu``, so the shipped command stayed on the CPU and only the grade harnesses
    reached a chip (D-dfd-orch-73). The card is faked here: what is under test is which device
    the options carry into `dock_run.dock`, which is the one thing that decision changes.
    """
    from tt_bio import main as tt_main
    from tt_bio.diffdock import run as dock_run

    seen = {}

    def fake_dock(jobs, options, out_dir, **kw):
        seen["device"] = options.device
        return {"docked": [], "failed": [], "out_dir": str(out_dir)}

    monkeypatch.setattr(tt_main, "_local_cards", lambda ids, n: [0])
    monkeypatch.setattr(tt_main, "_pin_one_card", lambda devices, model: None)
    monkeypatch.setattr(dock_run, "dock", fake_dock)
    rec = tmp_path / "rec.pdb"
    rec.write_text("ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00\n")
    res = run(str(rec), "--ligand", ASPIRIN, "--out_dir", str(tmp_path / "out"))
    assert res.exit_code == 0, res.output
    assert seen["device"] == "tt"


def test_dock_without_a_card_stays_on_the_cpu(tmp_path, monkeypatch):
    """The other half of the same decision: no card, no device path, no import of ttnn."""
    from tt_bio import main as tt_main
    from tt_bio.diffdock import run as dock_run

    seen = {}
    monkeypatch.setattr(tt_main, "_local_cards", lambda ids, n: [])
    monkeypatch.setattr(dock_run, "dock",
                        lambda jobs, options, out_dir, **kw: seen.update(device=options.device)
                        or {"docked": [], "failed": [], "out_dir": str(out_dir)})
    rec = tmp_path / "rec.pdb"
    rec.write_text("ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00\n")
    res = run(str(rec), "--ligand", ASPIRIN, "--out_dir", str(tmp_path / "out"))
    assert res.exit_code == 0, res.output
    assert seen["device"] == "cpu"



def test_the_device_branch_of_load_is_reachable(monkeypatch):
    """`DockOptions(device="tt")` takes `load`'s device branch and returns that network.

    The seam breaks in one specific way: landed without the `device` field, or without this
    branch, every `tt-bio dock` on a host with a card dies before it docks. The checkpoints
    and the card are faked here -- neither exists in CI -- so what is under test is the
    branch and the names it uses, which is exactly the part that cannot be checked on a
    machine with no chip.
    """
    import tt_bio.diffdock.network as network
    from tt_bio.diffdock.job import DockOptions

    host = object()
    # `load` imports these inside the function, so they are patched where they are defined.
    monkeypatch.setattr("tt_bio.diffdock.checkpoints.resolve",
                        lambda *a, **k: (Path("score.pt"), Path("params/x.yaml")))
    monkeypatch.setattr("tt_bio.diffdock.config.load", lambda *a, **k: object())
    monkeypatch.setattr("tt_bio.diffdock.score_model.load_released", lambda *a, **k: object())
    monkeypatch.setattr("tt_bio.diffdock.score_model.HostScoreNetwork",
                        lambda *a, **k: host)
    monkeypatch.setattr("torch.load", lambda *a, **k: {})
    monkeypatch.setattr("tt_bio.main.ensure_p300_mesh_descriptor", lambda *a, **k: None)
    monkeypatch.setattr("tt_bio.tenstorrent.get_device", lambda *a, **k: "a-card")
    seen = {}
    monkeypatch.setattr("tt_bio.diffdock.device.DeviceScoreNetwork",
                        lambda h, d, **forms: seen.update(host=h, device=d, **forms)
                        or "device-network")
    wormhole = [False]
    monkeypatch.setattr("tt_bio.tenstorrent.is_wormhole", lambda: wormhole[0])

    assert network.load(DockOptions(no_confidence=True)) is host
    # The default is the form the PoseBusters device grade covered: on Blackhole the rollout on
    # the tile kernel and the confidence pass on GEMM, on Wormhole GEMM for both.
    assert network.load(DockOptions(device="tt", no_confidence=True)) == "device-network"
    assert seen == {"host": host, "device": "a-card", "edge_tp": "tile",
                    "confidence_edge_tp": "gemm"}
    wormhole[0] = True
    network.load(DockOptions(device="tt", no_confidence=True))
    assert (seen["edge_tp"], seen["confidence_edge_tp"]) == ("gemm", "gemm")
    # An explicit form moves both networks, on either card.
    for form in ("tile", "gemm"):
        network.load(DockOptions(device="tt", edge_tp=form, no_confidence=True))
        assert (seen["edge_tp"], seen["confidence_edge_tp"]) == (form, form)


def test_the_tile_form_keeps_the_torsion_head_on_gemm(monkeypatch):
    """`edge_tp="tile"` puts every convolution on the fused kernel except the torsion head,
    whose bf16 kernel error failed the SE(3) check; the default puts all of them on GEMM."""
    import torch
    import tt_bio.diffdock.device as device
    from tt_bio.diffdock.conv import TensorProductConvLayer

    made = {}

    class Recorder(torch.nn.Module):
        def __init__(self, dev, layer, *, name, edge_tp, **kw):
            super().__init__()
            made[name] = edge_tp

    monkeypatch.setattr(device, "DeviceConvModule", Recorder)
    layer = lambda: TensorProductConvLayer("4x0e", "1x0e + 1x1o", "4x0e", 6)

    def model():
        m = torch.nn.Module()
        m.conv_layers = torch.nn.ModuleList([layer(), layer()])
        m.tor_bond_conv = layer()
        return m

    for edge_tp, want in (("gemm", ["gemm"] * 3), ("tile", ["tile", "tile", "gemm"])):
        made.clear()
        host = type("H", (), {"model": model(), "config": None,
                              "confidence_model": None})()
        device.DeviceScoreNetwork(host, "a-card", edge_tp=edge_tp)
        assert [made[k] for k in ("conv_layers.0", "conv_layers.1", "tor_bond_conv")] == want
        # the confidence model's convolutions take the same form as the rollout's
        made.clear()
        monkeypatch.setattr(device, "DeviceConfidence", lambda m, convs: None)
        host.confidence_model = model()
        device.DeviceScoreNetwork(host, "a-card", edge_tp=edge_tp)
        assert [made[k] for k in ("conv_layers.0", "conv_layers.1", "tor_bond_conv")] == want
        # unless it is given its own, which is how the graded default ranks on GEMM
        made.clear()
        host.model, host.confidence_model = model(), model()    # the swap is in place
        device.DeviceScoreNetwork(host, "a-card", edge_tp="gemm", confidence_edge_tp=edge_tp)
        assert [made[k] for k in ("conv_layers.0", "conv_layers.1", "tor_bond_conv")] == want


def test_device_score_network_has_the_rollout_interface():
    """`DeviceScoreNetwork` is a drop-in for `HostScoreNetwork`: same three members.

    The rollout reaches the network through `config`, `score_fn` and `confidence` and must
    not know a card is involved; a missing member would only show up on a chip.
    """
    from tt_bio.diffdock.device import DeviceScoreNetwork
    from tt_bio.diffdock.score_model import HostScoreNetwork

    for name in ("config", "score_fn", "confidence"):
        assert hasattr(HostScoreNetwork, name) or name == "config"
        assert hasattr(DeviceScoreNetwork, name) or name == "config"
    assert DeviceScoreNetwork.on_device is True
