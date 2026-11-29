"""Shared test helpers."""
import glob
import logging
import os
import subprocess
import sys
from pathlib import Path

import pytest


def git_tracked(repo, *args):
    """Paths git tracks under *repo*, or None when *repo* is not a work tree.

    Three test files ask git what is tracked. All three used `check=True`, and
    `git ls-files` exits 128 outside a work tree, so each of them turned a
    perfectly ordinary environment into a CalledProcessError. Two of the three
    raise it at collection time, which takes down the whole session rather than
    one test. That environment is not exotic: a release gate runs the suite
    against a `git archive` export, and so does anyone testing an unpacked
    sdist. Returning None lets each caller decide -- skip, if the question only
    means something in a checkout, or fall back to walking the tree.
    """
    try:
        out = subprocess.run(["git", "ls-files", *args], cwd=repo,
                             capture_output=True, check=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None
    sep = "\0" if "-z" in args else "\n"
    return [x for x in out.stdout.decode().split(sep) if x]

# The pinned Hugging Face snapshot the BoltzGen guards used to hardcode. Kept as a
# fallback for machines provisioned before tt-bio downloaded its own weights.
_HF_SNAPSHOT = (
    Path.home()
    / ".cache/huggingface/hub/models--boltzgen--boltzgen-1"
    / "snapshots/c1be29e1f82ffcc72264f64b993c43fb4e0d17f0"
)


def boltzgen_checkpoint(filename: str, env_var: str | None = None) -> Path:
    """Resolve a BoltzGen checkpoint the way the shipped CLI does.

    tt_bio/boltzgen/cli/boltzgen.py fetches `huggingface:moritztng/boltzgen:<file>`
    into `$BOLTZ_CACHE/boltzgen/` (default `~/.boltz/boltzgen/`). The guards here
    used to point at a pinned snapshot of a different repo (`boltzgen/boltzgen-1`),
    which nothing populates, so every BoltzGen device test skipped on a machine
    tt-bio had set up for itself.
    """
    if env_var and os.environ.get(env_var):
        return Path(os.environ[env_var])
    cache = Path(os.environ.get("BOLTZ_CACHE", str(Path.home() / ".boltz")))
    shipped = cache / "boltzgen" / filename
    return shipped if shipped.exists() else _HF_SNAPSHOT / filename


# The device-selection environment is process-global, and tt_bio.device_lease reads it
# live on every open. A test that sets TT_VISIBLE_DEVICES and then *pops* it instead of
# putting the caller's value back leaves the rest of the session unpinned, and an unpinned
# open brings up every card on the box -- which the card grant then refuses.
#
# On a one-card host that is invisible: unpinned and granted are the same set. On qb1
# (four cards) under the one-card grant a gate leg actually gets, it is 78 failures in
# test_tenstorrent.py and test_esmc.py, all of them the leak rather than the code, and all
# of them a long way from the test that caused it. Restoring here rather than in each test
# keeps a new test from reintroducing it.
_DEVICE_ENV = ("TT_VISIBLE_DEVICES", "TT_BIO_LEASE_CARDS", "TT_BIO_LEASE_HOLDER",
               "TT_BIO_LOGICAL_DEVICE_ID")


# get_device() caches a module-global handle and holds an EXCLUSIVE flock on the card for the
# life of the process that opened it. A test that folds in-process therefore makes the pytest
# parent the lease holder, and every later test that shells out to run a device fold blocks on
# that lease until it times out -- test_protenix_confidence opening the device in process is
# enough to take the four protenix fold legs after it down with it, each one reported as a
# failure a long way from the test that caused it.
#
# Per TEST, not per module: a module holds both kinds. In test_token_axis_bucketing_hw.py,
# test_bucket_lives_at_the_op_boundary_not_in_the_caller folds in process and
# test_of3_trunk_bucket_padding_is_inert shells out, in that order, in the same file -- so a
# module-scoped release came two tests too late and both of the latter's legs failed on the
# parent's own lease (DeviceInUseError after a 120 s wait, "the same holder identity in a
# DIFFERENT process"). Measured cost of the tighter scope: one device open per in-process
# device test, 0.35-1.0 s each. Cheap enough not to trade an order-independent suite for.
#
# cleanup() closes the chip, hands it back, releases the lease, and bumps device_generation(),
# which every module-level device-tensor cache is already required to key on. No fixture holds a
# device handle across tests, so the next test that wants a card opens a fresh one and pays only
# the open.
@pytest.fixture(autouse=True)
def _release_device_after_test():
    yield
    tt = sys.modules.get("tt_bio.tenstorrent")
    if tt is not None and getattr(tt, "_device", None) is not None:
        tt.cleanup()


@pytest.fixture(autouse=True)
def _private_host_claims(monkeypatch, tmp_path):
    # `auto` records its host plan where every campaign on the box reads it. A test's plan is not a
    # campaign, and a real campaign's plan must not move a test's count.
    monkeypatch.setattr("tt_bio.duotraj.HOST_CLAIMS_DIR", str(tmp_path / "host-claims"))


@pytest.fixture(autouse=True)
def _private_dispatch_probe_records(monkeypatch, tmp_path):
    # The bring-up probe's record is what tells a host's guard a chip opened and would not
    # dispatch. A test that fakes a wedge must not say that about a real chip on this box.
    monkeypatch.setattr("tt_bio.device_lease.DISPATCH_PROBE_RECORD", str(tmp_path / "dispatch-probe.{node}"))


@pytest.fixture(autouse=True)
def _restore_device_env():
    before = {k: os.environ.get(k) for k in _DEVICE_ENV}
    try:
        yield
    finally:
        for k, v in before.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


# --- tests that need a physical TT card ---------------------------------------------
#
# Mark them `@pytest.mark.device`, or `pytestmark = pytest.mark.device` for a whole file.
#
# The guard answers THREE questions, not two. "A card is present" and "this process may
# open one" are different, and the helper this replaced conflated them: it required
# TT_VISIBLE_DEVICES to be set and non-empty, so on a host that HAS a card but runs pytest
# unpinned every device test skipped silently while the card sat right there. A quiet
# no-run is worse than a loud failure, so that case is not a skip:
#
#   no card on this host                   -> skip.  Nothing to open.
#   TT_VISIBLE_DEVICES set but empty       -> skip.  The caller declared a CPU-only run.
#   card present, TT_VISIBLE_DEVICES pinned-> run.
#   card present, TT_VISIBLE_DEVICES unset -> refuse the session, loudly.
#
# The last line is the point. ttnn brings up every chip it can SEE, not just the one it
# computes on (tt_bio/device_lease.py), so an unpinned pytest on a QuietBox takes all four
# cards out from under whoever else is using them -- which happened twice in two days on
# the fleet. pytest will not guess which of those two the caller meant; it says what to type.
RUN, SKIP, REFUSE = "run", "skip", "refuse"

#: Present cards, not the driver directory: with the module loaded and no card seated,
#: /dev/tenstorrent exists and is empty. Same expression device_lease.physical_cards uses.
_CARD_NODES = "/dev/tenstorrent/[0-9]*"


def device_verdict(env=None):
    """``(verdict, reason)`` for a test that opens a TT card. See the note above."""
    env = os.environ if env is None else env
    pin = env.get("TT_VISIBLE_DEVICES")
    if pin is not None and not pin.strip():
        return SKIP, "TT_VISIBLE_DEVICES is set empty: a deliberate CPU-only run"
    if not glob.glob(_CARD_NODES):
        return SKIP, "no TT card on this host (/dev/tenstorrent/ has no card node)"
    if pin is None:
        return REFUSE, (
            "this host has TT cards and TT_VISIBLE_DEVICES is unset, so pytest would open "
            "EVERY card on the box -- ttnn brings up the whole visible set, not just the "
            "chip it computes on. Say which you meant:\n"
            "  TT_VISIBLE_DEVICES=<card> python3 -m pytest ...   run the device tests on that card\n"
            "  TT_VISIBLE_DEVICES= python3 -m pytest ...         skip them and run the rest"
        )
    return RUN, None


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "device: needs a physical TT card; skipped or refused by device_verdict()")


def pytest_collection_modifyitems(config, items):
    verdict, reason = device_verdict()
    if verdict == RUN:
        return
    marked = [i for i in items if i.get_closest_marker("device")]
    if not marked:
        return                      # nothing selected wants a card, so the pin is nobody's business
    if verdict == REFUSE:
        raise pytest.UsageError(reason)
    skip = pytest.mark.skip(reason=reason)
    for item in marked:
        item.add_marker(skip)


#: ttnn's aborts when the cluster comes up with no chips. This is what a device test that
#: nobody marked dies of on a card-free host. tt-metal has two of these and reports whichever
#: assert it reaches first, so both belong here: keying on one alone made three unmarked
#: protenix tests read as FAIL under the pinned ttnn 0.68.0 where they had read as skips.
_NO_CHIPS = ("num_chips > 0", "No chips detected in the cluster")


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    """Backstop: an UNMARKED device test reads as a skip on a card-free host, not a failure.

    The marker is what makes a device test skip early, before it takes a card lease or forks
    a child, so marking is still the job. But a test file is added to this repo most weeks and
    a device test is not always obvious from its imports -- `tt_bio.tenstorrent.PairformerModule`
    opens a card without the word `get_device` appearing anywhere. Left alone, one unmarked file
    puts the whole suite back to unreadable, which is the thing this exists to stop.

    Narrow on purpose: it fires only on ttnn's own no-chips abort, and only when the verdict
    above already says there is no card to open. In that state a death inside the cluster
    bring-up cannot be a defect in the code under test. On a card host the hook is inert, so a
    real device failure stays a failure.
    """
    out = yield
    rep = out.get_result()
    if rep.when not in ("setup", "call") or not rep.failed:
        return
    if item.get_closest_marker("device") is not None:
        return
    # A failure in the guard FOR this backstop must not be converted BY it. That guard asserts
    # on ttnn's own abort text, so its failure message carries the signature and the hook below
    # would turn a red sentinel into a silent skip -- which is what it did when the set was
    # narrowed back to one string as a control.
    if item.path.name == "test_device_guard.py":
        return
    if device_verdict()[0] != SKIP:
        return
    if not any(abort in str(rep.longrepr) for abort in _NO_CHIPS):
        return
    rep.outcome = "skipped"
    rep.longrepr = (str(item.path), (item.location[1] or 0) + 1,
                    "Skipped: opened a TT card with none present -- mark it @pytest.mark.device "
                    "so it skips before it takes a lease")


# ---------------------------------------------------------------------------
# A test may not leave torch's global autograd switch changed.
#
# Added 2026-09-18 (train-orchestrator pass 34) after this cost a day of invisible coverage.
# `torch.set_grad_enabled(False)` is process-wide and nothing restores it, so one leak silently
# changes the meaning of every test that runs afterwards. The casualties were
# tests/test_train_interface.py's two gradcheck invariants -- the ones that check a reference is
# verified before the device is blamed, and that a kinked op needs a gate mask. They need
# requires_grad to build a graph, so they failed in every full-suite run and passed in isolation.
#
# Four test modules were doing it at import; those are fixed by scoping the flag to a fixture.
# The leak that survived that fix is more interesting and is NOT test hygiene: the shipped
# `tt_bio/main.py` calls torch.set_grad_enabled(False) inside its CLI verb bodies, so
# tests/test_predict_exit_code.py leaks it merely by invoking `predict` through CliRunner. That
# makes it a library defect rather than a test defect -- any program that calls a tt-bio verb
# in-process loses autograd for the rest of its life, which matters a great deal more now that
# the same package is becoming a training framework.
#
# So this check is DYNAMIC rather than a grep: it catches the leak whatever produced it --
# module level, test body, or shipped code reached through a CLI runner. It restores the flag so
# the damage stops at the test that caused it, and fails that test so the cause is named at the
# source instead of surfacing as someone else's broken gradient three files later.
@pytest.fixture(autouse=True)
def _autograd_flag_is_not_a_shared_global(request):
    try:
        import torch
    except Exception:
        yield
        return
    before = torch.is_grad_enabled()
    yield
    after = torch.is_grad_enabled()
    if before == after:
        return
    torch.set_grad_enabled(before)   # stop it here, so downstream tests are not collateral
    raise AssertionError(
        f"this test left torch's global autograd switch {after} (it was {before}). That is "
        f"process-wide and nothing restores it, so every test after this one runs with a "
        f"different meaning -- which is exactly how tests/test_train_interface.py's gradcheck "
        f"invariants came to fail only in full-suite runs. Scope it instead:\n\n"
        f"    with torch.no_grad():\n        ...\n\n"
        f"If the change comes from shipped code rather than from this test (tt_bio/main.py's "
        f"CLI verbs call torch.set_grad_enabled(False) in their bodies), the fix belongs there: "
        f"a library must not mutate a caller's global autograd state.")


# `tt-bio dock` sets the tt_bio logger's level, which is right for a process and wrong for a test
# session: every file that runs it in-process (test_diffdock_cli, test_diffdock_distributed) left
# it at WARNING, and a later file's caplog then read nothing (test_tfg_features' 1a14 pocket test,
# gates rel-4eddd643f and rel-7a6bc8e27). Restored per test, here, so a new caller needs no copy.
@pytest.fixture(autouse=True)
def _restore_tt_bio_log_level():
    log = logging.getLogger("tt_bio")
    level = log.level
    yield
    log.setLevel(level)

# -- DiffDock: one docking run on host torch, shared by the confidence and layout tests ----

DIFFDOCK_CKPT = Path.home() / "scratch/dfd/ckpt/extracted"
DIFFDOCK_RECEPTOR = Path("/home/moritz/scratch/dfd/patchtest/examples/1a46_protein_processed.pdb")
DIFFDOCK_LIGAND = "CC(=O)Oc1ccccc1C(=O)O"          # aspirin


def _stub_receptor_embeddings(chains, **kw):
    """Stand in for the ESM-2 650M pass with a draw that varies per residue.

    The shape is all the graph builder reads, so for a test that grades filenames or
    ordering the encoder itself decides nothing -- but the VALUES still have to be in
    range. A constant column is not: with `torch.zeros`, `heads.CenterHead`'s node_attr
    on 1a46 + aspirin reaches 8.1e11 to 1.8e18 at step 0, the score head's
    `v / |v| * mlp([|v|, emb])` returns NaN on most poses, the ligand lands at ~1.6e20 A,
    fp32 collapses every rotatable-bond axis to exactly 0 and Kabsch dies in
    `linalg.svd`. Unmodified upstream DiffDock-L does the same thing on the same input
    (state/dfd/NAN-2026-11-27.md), so it is the stub that is illegal, not the port.
    `0.02` is no better: constant is the problem, not the magnitude. With a per-residue
    draw the same node_attr sits in the hundreds and the rollout is finite.

    0.272 is the measured std of a real ESM-2 650M final hidden state: the leading 1280
    columns of the receptor node features in dfd-ref's golden
    `8G43_ZU6__mod_f64/8G43_ZU6__conf__rec_node_embedding__lm_embedding_layer__c0.npz`
    are mean -0.0005, std 0.2718. Seeded per call, so the fixture is a pure function of
    the chains and stays deterministic across runs, processes and torch versions.
    """
    import torch

    g = torch.Generator().manual_seed(0)
    return [torch.randn(len(c), 1280, generator=g) * 0.272 for c in chains]


def dock_on_host_torch(out_dir, monkeypatch, *, samples=4, actual_steps=3, seed=0,
                       confidence=True, save_trajectory=False, rollout=None, extra=()):
    """Run `tt-bio dock` end to end on the CPU and return the output directory.

    Only the ESM-2 pass is stubbed: a 650 MB encoder download decides nothing about where
    files land or in what order poses are written, and the stub keeps the embedding's shape,
    which is all the graph builder reads from it. The score network, the all-atom graph, the
    released checkpoints and the confidence head are the real ones.

    The rollout is deliberately short. Callers grade filenames, ordering and frames with it,
    never pose accuracy -- a truncated rollout is not a cheap stand-in for a full one
    (D-dfd-orch-10).

    Pass a list as *rollout* to collect the sampler's own output, in its own frame and its
    own order, so a caller can grade what the writer did to it.
    """
    import torch
    from click.testing import CliRunner

    for path, what in ((DIFFDOCK_RECEPTOR, "receptor structure"),
                       (DIFFDOCK_CKPT / "score_model", "score checkpoint"),
                       (DIFFDOCK_CKPT / "confidence_model", "confidence checkpoint")):
        if not path.exists():
            pytest.skip(f"no {what} at {path}")

    from tt_bio.diffdock import esm, sampling
    from tt_bio.main import cli

    monkeypatch.setattr(esm, "receptor_embeddings", _stub_receptor_embeddings)
    if rollout is not None:
        real = sampling.sample

        def spy(*a, **kw):
            result = real(*a, **kw)
            rollout.append(result.poses.detach().clone().numpy())
            return result

        # `run._sample_one` imports the module, not the function, so this one patch is seen.
        monkeypatch.setattr(sampling, "sample", spy)

    out_dir = Path(out_dir)
    argv = ["dock", str(DIFFDOCK_RECEPTOR), "--ligand", DIFFDOCK_LIGAND, "--name", "cx",
            "--diffusion_samples", str(samples), "--sampling_steps", str(actual_steps + 1),
            "--actual_steps", str(actual_steps), "--seed", str(seed),
            "--checkpoint", str(DIFFDOCK_CKPT / "score_model"), "--out_dir", str(out_dir)]
    argv += (["--confidence_checkpoint", str(DIFFDOCK_CKPT / "confidence_model")]
             if confidence else ["--no_confidence"])
    if save_trajectory:
        argv.append("--save_trajectory")
    argv += list(extra)

    result = CliRunner().invoke(cli, argv, catch_exceptions=False)
    assert result.exit_code == 0, result.output
    return out_dir


def sdf_coords(path):
    """``(mol, [(x, y, z), ...])`` read back out of a written pose file."""
    from rdkit import Chem

    mol = Chem.MolFromMolFile(str(path), sanitize=False, removeHs=False)
    assert mol is not None, f"{path} is not readable as an SDF"
    conf = mol.GetConformer()
    return mol, [tuple(conf.GetAtomPosition(i)) for i in range(mol.GetNumAtoms())]
