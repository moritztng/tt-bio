"""Every model's answer to every input feature, driven off the one capability table.

The bug class this exists to stop is not a crash. It is a fold that accepts an input, drops
it, and reports success: ESMFold2 folded a ligand-bearing YAML as bare protein, `cyclic:
true` folded linear on four models, and `modifications:` still reaches Protenix, OpenDDE and
the OF3 family only to be discarded by a featurizer that has no argument for it. Those were
found one at a time because the enforcement was one validator per model.

So the enforcement is one function over one table now, and this test is the full cross
product: for every shipped --model and every feature the reader can express, the table's
verdict has to be what the check actually does. A model added without a row fails
test_every_shipped_model_has_a_row; a predict path that skips the check fails
test_every_predict_path_calls_check_input. Host-only, no card: reading YAML and raising.
"""
from __future__ import annotations

import inspect
from pathlib import Path

import pytest

from tt_bio.capabilities import (CAPABILITY, CHAIN_FEATURES, CHAINS_ELSEWHERE, FEATURES,
                                 FLAG_READERS, FLAG_WHY, HONOURED, NOTED, REFUSED,
                                 check_capabilities, detect, honoured_by, how, unread_flags)
from tt_bio.main import AFFINITY_MODELS, DOCK_MODELS, PREDICT_MODELS, _read_bio_chains

SEQ = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ"
_HEAD = f"version: 1\nsequences:\n  - protein:\n      id: A\n      sequence: {SEQ}\n"

#: feature -> a YAML that expresses THAT feature and nothing else in the table. Kept minimal
#: on purpose: a fixture that also carried a ligand would make a ligand refusal look like a
#: constraint refusal.
INPUTS: dict[str, str] = {
    "ligand": _HEAD + "  - ligand:\n      id: B\n      ccd: ATP\n",
    "ligand_file": _HEAD + "  - ligand:\n      id: B\n      file: /nonexistent/lig.sdf\n",
    "rna": _HEAD + "  - rna:\n      id: R\n      sequence: GAUC\n",
    "dna": _HEAD + "  - dna:\n      id: D\n      sequence: GATC\n",
    "cyclic": _HEAD + "      cyclic: true\n",
    "modifications": _HEAD + "      modifications:\n        - position: 5\n          ccd: TPO\n",
    "templates": _HEAD + "      templates: /nonexistent/tmpl.npz\n",
    "template_structure": _HEAD + "templates:\n  - cif: /nonexistent/t.cif\n    chain_id: A\n",
    # A bond to a modified residue, the case every AF3-family upstream atomizes and reads.
    "bond": _HEAD + ("      modifications:\n        - position: 5\n          ccd: TPO\n"
                     "constraints:\n  - bond:\n      atom1: [A, 5, OG1]\n"
                     "      atom2: [A, 8, NZ]\n"),
    "polymer_bond": _HEAD + ("constraints:\n  - bond:\n      atom1: [A, 5, SG]\n"
                             "      atom2: [A, 9, SG]\n"),
    "pocket": _HEAD + ("constraints:\n  - pocket:\n      binder: A\n"
                       "      contacts: [[A, 5]]\n"),
    "affinity": _HEAD + "properties:\n  - affinity:\n      binder: A\n",
    "constraint": _HEAD + ("constraint:\n  contact:\n    - {entity1: 1, position1: 5, "
                           "entity2: 1, position2: 9}\n"),
}

PLAIN = _HEAD

#: A protein-free input has to carry some other molecule, so its fixture is the first kind the
#: model folds; otherwise an OpenDDE RNA refusal would read as the protein-free verdict.
_NO_PROTEIN = {"rna": "version: 1\nsequences:\n  - rna:\n      id: R\n      sequence: GAUC\n",
               "ligand": "version: 1\nsequences:\n  - ligand:\n      id: L\n      ccd: ATP\n"}


def _fixture(feature, model):
    if feature != "protein_free":
        return INPUTS[feature]
    return next((t for kind, t in _NO_PROTEIN.items() if CAPABILITY[model][kind] != REFUSED),
                _NO_PROTEIN["rna"])


def _yaml(tmp_path, text, name="q.yaml"):
    p = tmp_path / name
    p.write_text(text)
    return p


def _check(tmp_path, text, model, notes=None):
    """Run the real reader and the real check, collecting NOTED messages."""
    p = _yaml(tmp_path, text)
    return check_capabilities(p, _read_bio_chains(p), model,
                       echo=(notes.append if notes is not None else None))


def test_every_shipped_model_has_a_row():
    """A new port with no row is invisible: nothing would tell you it drops `modifications:`."""
    shipped = set(PREDICT_MODELS) | set(AFFINITY_MODELS) | set(DOCK_MODELS)
    assert shipped <= set(CAPABILITY), \
        f"no capability row for {sorted(shipped - set(CAPABILITY))}"
    for model, caps in CAPABILITY.items():
        assert set(caps) == set(FEATURES), \
            f"{model} row does not cover {sorted(set(FEATURES) ^ set(caps))}"
        assert set(caps.values()) <= {HONOURED, REFUSED, NOTED}


def test_boltz2_honours_the_whole_input_language():
    """The negative control for the table: if every row were REFUSED the cross product below
    would still pass. Boltz-2 has the upstream parser, the constraint embedder, the template
    pipeline and the affinity head. It refuses the per-chain template npz, which its parser
    never reads (it takes the same template as a structure file), and OpenDDE's guided
    `constraint:` block; its own binding constraints are `constraints: pocket/contact`, not Mol-1-constraint's
    `site`/`contact`/`exclusion` conditions. A ligand from a 3D file is upstream Protenix's `FILE_` input, which
    only that featurizer reads."""
    assert {f for f, v in CAPABILITY["boltz2"].items() if v != HONOURED} == \
        {"templates", "constraint", "ligand_file", "condition"}


@pytest.mark.parametrize("model", sorted(CAPABILITY))
@pytest.mark.parametrize("feature", sorted(INPUTS) + ["protein_free"])
def test_the_table_verdict_is_what_the_check_does(tmp_path, model, feature, capsys):
    if model in CHAINS_ELSEWHERE and feature in CHAIN_FEATURES:
        pytest.skip(f"{model} has its own reader; the chain columns record its verdict, they "
                    f"are not applied here (see CHAINS_ELSEWHERE)")
    verdict = CAPABILITY[model][feature]
    label = FEATURES[feature][0]
    notes: list[str] = []
    if verdict == REFUSED:
        with pytest.raises(RuntimeError) as e:
            _check(tmp_path, _fixture(feature, model), model, notes)
        msg = str(e.value)
        assert how(model) in msg and label in msg
        # A refusal that names nowhere else to go leaves the user stuck.
        others = [m for m in honoured_by(feature) if m != model]
        if others:
            assert any(how(m) in msg for m in others), msg
        return
    assert _check(tmp_path, _fixture(feature, model), model, notes), "the feature was not even detected"
    if verdict == NOTED:
        assert any(label in n for n in notes), notes
    else:
        assert not any(label in n for n in notes), notes


@pytest.mark.parametrize("model", sorted(CAPABILITY))
def test_a_plain_protein_input_is_accepted_by_every_model(tmp_path, model):
    """The control for the whole file: a check that refused everything would pass the arms
    above."""
    notes: list[str] = []
    assert _check(tmp_path, PLAIN, model, notes) == {}
    assert notes == []


@pytest.mark.parametrize("model", sorted(CAPABILITY))
def test_cyclic_false_is_not_a_refusal(tmp_path, model):
    _check(tmp_path, _HEAD + "      cyclic: false\n", model)


def test_every_refused_feature_is_named_at_once(tmp_path):
    """A user fixing one key should not have to run again to find the next."""
    text = (_HEAD + "      templates: /nonexistent/tmpl.npz\n"
            + "constraints:\n  - pocket:\n      binder: A\n      contacts: [[A, 5]]\n")
    with pytest.raises(RuntimeError) as e:
        _check(tmp_path, text, "esmfold2")
    msg = str(e.value)
    assert "templates" in msg and "pocket" in msg


def test_an_rna_only_input_is_refused_by_esmfold2_before_any_model_load(tmp_path):
    """ESMFold2 used to load its weights and then die with "needs at least one protein chain",
    naming nowhere else to go. The refusal is a check-time one now, and it names the models
    that fold RNA with no protein, read off the table."""
    from tt_bio.worker import _WorkerState

    state = object.__new__(_WorkerState)
    with pytest.raises(RuntimeError) as e:
        state.predict_one(_yaml(tmp_path, _NO_PROTEIN["rna"]), {"model": "esmfold2"})
    msg = str(e.value)
    assert "no protein chain" in msg
    expected = [m for m in honoured_by("protein_free")
                if CAPABILITY[m]["rna"] == HONOURED and not m.startswith("esmfold2")]
    assert expected and all(how(m) in msg for m in expected), msg


def test_every_offending_chain_id_is_named_and_no_other(tmp_path):
    text = (f"version: 1\nsequences:\n  - protein:\n      id: [A, B]\n      sequence: {SEQ}\n"
            f"      templates: /nonexistent/tmpl.npz\n  - protein:\n      id: C\n"
            f"      sequence: {SEQ}\n")
    with pytest.raises(RuntimeError) as e:
        _check(tmp_path, text, "esmfold2")
    msg = str(e.value)
    assert "A" in msg and "B" in msg
    assert "C" not in msg.split("Honoured by")[0]


def test_a_fasta_input_still_sees_its_molecule_types(tmp_path):
    """The keyed features are YAML-only, but a FASTA expresses molecule types, so a ligand
    record in a FASTA has to reach the same refusal a YAML ligand does."""
    p = tmp_path / "q.fasta"
    p.write_text(f">A|protein\n{SEQ}\n>B|ccd\nATP\n")
    chains = _read_bio_chains(p)
    assert detect(p, chains) == {"ligand": "chain(s) B"}
    with pytest.raises(RuntimeError, match="polymer-only"):
        check_capabilities(p, chains, "openfold3", echo=None)
    check_capabilities(p, chains, "openbind", echo=None)


def test_an_empty_or_odd_yaml_does_not_raise_by_accident(tmp_path):
    for text in ("", "sequences:\n  - notadict\n", "version: 1\n"):
        p = _yaml(tmp_path, text)
        assert detect(p, []) == {}


@pytest.mark.parametrize("model", sorted(PREDICT_MODELS))
def test_the_committed_cyclic_example_is_accepted(model):
    p = Path(__file__).resolve().parent.parent / "examples" / "cyclic_prot.yaml"
    if not p.exists():
        pytest.skip("examples/cyclic_prot.yaml not in this checkout")
    if CAPABILITY[model]["cyclic"] != HONOURED:
        with pytest.raises(RuntimeError, match="cyclic"):
            check_capabilities(p, _read_bio_chains(p), model, echo=None)
        return
    assert "cyclic" in check_capabilities(p, _read_bio_chains(p), model, echo=None)


def test_a_cyclic_refusal_says_what_was_measured():
    """Each model that READS the closing bond and refuses `cyclic: true` reached it and did
    not form it (perf/mgx_constraints), so the refusal carries that reason rather than a
    workaround: the head-to-tail `bond` is the very route that failed on protenix-v1.

    A model whose own reader never takes a constraints block (CHAINS_ELSEWHERE: af2ig takes a
    structure plus a binder sequence) has no such measurement to quote and must not invent
    one; what it owes is a reason, which the loop below still requires."""
    from tt_bio.capabilities import WHY
    for m in CAPABILITY:
        if CAPABILITY[m]["cyclic"] != REFUSED:
            continue
        why = WHY.get((m, "cyclic"), "")
        assert why, m
        if m not in CHAINS_ELSEWHERE and m != "bioemu2":
            assert "1.33 A" in why, m


def _path_source(name):
    """Source of a predict path. OF3's host featurization lives in `openfold3_host_inputs`,
    which `_predict_openfold3_one` calls and RFD4's beam-search oracle shares, so that is
    where its input handling is read."""
    from tt_bio import worker

    if name == "_predict_openfold3_one":
        assert "self._host_inputs(path, cfg, openfold3_host_inputs" in inspect.getsource(
            worker._WorkerState._predict_openfold3_one), "OF3 stopped featurizing through the helper"
        return inspect.getsource(worker.openfold3_host_inputs)
    if name == "_predict_esmfold2_one":
        assert "self._esmfold2_inputs(path, cfg)" in inspect.getsource(
            worker._WorkerState._predict_esmfold2_one), "ESMFold2 stopped featurizing through the helper"
        return inspect.getsource(worker._WorkerState._esmfold2_inputs)
    if name == "_fold_opendde":
        assert "self._host_inputs(path, cfg, opendde_host_inputs)" in inspect.getsource(
            worker._WorkerState._fold_opendde), "OpenDDE stopped featurizing through the helper"
        return inspect.getsource(worker.opendde_host_inputs)
    if name == "_protenix_inputs":
        assert "protenix_host_inputs(path, cfg)" in inspect.getsource(
            worker._WorkerState._protenix_inputs), "Protenix stopped featurizing through the helper"
        return inspect.getsource(worker.protenix_host_inputs)
    return inspect.getsource(getattr(worker._WorkerState, name))


def test_every_predict_path_calls_check_capabilities():
    """A check a path does not call is not a guard, and a missing call is exactly how the
    ESMFold2 cyclic hole sat unnoticed."""
    from tt_bio.worker import _WorkerState

    for method in ("_predict_esmfold2_one", "_fold_opendde", "_protenix_inputs",
                   "_predict_rf3_one", "_predict_openfold3_one", "_predict_af2ig_one"):
        src = _path_source(method)
        assert "check_capabilities(path, chains," in src, f"{method} does not call check_input"
    # protenix-v1/v2 reach it one level down, through the shared input builder.
    assert "self._host_inputs(path, cfg, protenix_host_inputs)" in inspect.getsource(_WorkerState._fold_protenix)


@pytest.mark.parametrize("model", ["esmfold2", "esmfold2-fast"])
def test_the_dispatch_path_refuses_before_any_device_work(tmp_path, model):
    """Proves a real job reaches the check through predict_one, not just that the function
    raises. A bare instance with no loaded model is enough because the check runs first."""
    from tt_bio.worker import _WorkerState

    state = object.__new__(_WorkerState)
    with pytest.raises(RuntimeError) as e:
        state.predict_one(_yaml(tmp_path, INPUTS["pocket"]), {"model": model})
    assert model in str(e.value) and "pocket" in str(e.value)


def test_a_plain_job_still_gets_past_the_dispatch_guard(tmp_path):
    """Control for the test above: a linear chain must fail on the missing config, not the
    guard."""
    from tt_bio.worker import _WorkerState

    state = object.__new__(_WorkerState)
    with pytest.raises(KeyError, match="msa_dir"):
        state.predict_one(_yaml(tmp_path, PLAIN), {"model": "esmfold2"})


def test_cyclic_and_bond_reach_every_path_that_honours_them():
    """A row that says `yes` over a door that never reads the key is the silent drop this
    table exists to stop. Each predict path must read `cyclic` and `bond` itself:
    `_read_bio_bonds` for the token-bond models (Protenix, OpenDDE, ESMFold2, which get a
    ring as its closing amide), the constraints for RF3, and `_read_cyclic` plus the
    constraints for the OF3 family, which has its own ring encoding."""
    from tt_bio.worker import _WorkerState

    reads = {"_predict_esmfold2_one": ("_read_bio_bonds(path, chains)",),
             "_fold_opendde": ("_read_bio_bonds(path, chains)",),
             "_protenix_inputs": ("_read_bio_bonds(path, chains)",),
             "_predict_rf3_one": ("_rf3_bonds(components, _read_bio_constraints(path))",),
             "_predict_openfold3_one": ("bonds=_read_bio_constraints(path), "
                                        "cyclic=_read_cyclic(path)",)}
    for method, needles in reads.items():
        src = _path_source(method)
        for needle in needles:
            assert needle in src, f"{method} no longer reads {needle}"
    # af2ig is here for a different reason than the other two: it has no constraints reader
    # at all, so there is no door for `cyclic:` to be read through (see CHAINS_ELSEWHERE).
    assert [m for m in PREDICT_MODELS if CAPABILITY[m]["cyclic"] != HONOURED] == [
        "protenix-v1", "rf3", "af2ig", "bioemu2"]


def test_modifications_reach_every_featurizer_that_honours_them():
    """The other half of the same guard, now that the key is wired: a model whose row says
    `yes` has to have a path from `modifications:` into its features."""
    from tt_bio.protenix_data import build_complex_features
    from tt_bio.worker import _WorkerState

    assert "modifications" in inspect.signature(build_complex_features).parameters
    for name in ("_fold_opendde", "_protenix_inputs"):
        assert "modifications=[mods" in _path_source(name), \
            f"{name} builds features without the chain's modifications"
    of3 = _path_source("_predict_openfold3_one")
    assert '"non_canonical_residues": ({m["position"]' in of3, \
        "the OF3 query stopped carrying non_canonical_residues"
    assert '"seq": _rf3_sequence(cseq, mods)' in inspect.getsource(
        _WorkerState._predict_rf3_one), "the RF3 spec stopped carrying (CCD) residues"
    for model in ("protenix-v1", "protenix-v2", "opendde", "opendde-abag", "openfold3",
                  "openbind", "esmfold2", "rf3"):
        assert CAPABILITY[model]["modifications"] == HONOURED


def test_the_nesso1_row_covers_the_command_that_is_not_predict():
    """Nesso-1 reads the same Boltz-2 affinity yaml through its own parser, so it needs a row
    in the same table: its `constraints:` block used to go by in silence while its protein
    keys were already warned about. It answers `properties: affinity`, which is why the
    affinity hint now points at `tt-bio affinity --model nesso1` and not only at boltz2."""
    from tt_bio.capabilities import COMMAND

    assert CAPABILITY["nesso1"]["affinity"] == HONOURED
    assert "nesso1" in honoured_by("affinity")
    assert COMMAND["nesso1"].startswith("tt-bio affinity")
    assert CAPABILITY["nesso1"]["bond"] == NOTED


def test_the_affinity_command_runs_the_check():
    import inspect

    from tt_bio.main import affinity_cmd

    src = inspect.getsource(affinity_cmd.callback)
    assert "check_capabilities(yp, None, model)" in src


# --- output flags a model does not read --------------------------------------------------
# Same failure as the yaml keys, one layer out: --write_pae was accepted and written by
# nobody on esmfold2 and rf3, --write_pde did nothing on protenix (--write_pae writes both),
# and --max_msa_seqs did nothing on protenix/opendde/rf3.

ALL_FLAGS = {f: True for f in FLAG_READERS}


@pytest.mark.parametrize("model", sorted(CAPABILITY))
def test_a_flag_is_either_read_or_reported(model):
    notes = unread_flags(model, ALL_FLAGS)
    for flag, readers in FLAG_READERS.items():
        # match the flag in its own slot: a reason may name another flag
        named = [n for n in notes if f"ignores {flag}:" in n]
        if model in readers:
            assert not named, f"{model} reads {flag} but is warned about it"
        else:
            assert len(named) == 1, f"{model} does not read {flag} and says nothing"
            assert model in named[0]


def test_no_flag_is_reported_when_none_was_passed():
    """The control: a warning that always fires is noise, not information."""
    for model in CAPABILITY:
        assert unread_flags(model, {f: False for f in FLAG_READERS}) == []


def test_boltz2_reads_every_output_flag():
    # --diffusion_precision is a Protenix build option and the TFG flags are OpenDDE sampler
    # options, not output flags.
    sampler = {"--diffusion_precision": False, "--use_tfg_guidance": False, "--trunk_cache": False}
    assert unread_flags("boltz2", {**ALL_FLAGS, **sampler}) == []


def test_every_reason_names_a_model_that_exists():
    for (flag, model) in FLAG_WHY:
        assert flag in FLAG_READERS, f"{flag} has a reason but no reader list"
        assert model in CAPABILITY, f"{flag}/{model}: no such model"
        assert model not in FLAG_READERS[flag], f"{flag}/{model} both reads it and explains why not"


def test_predict_reports_them():
    import inspect

    from tt_bio.main import predict

    src = inspect.getsource(predict.callback)
    assert "unread_flags(model," in src


# --- --max_msa_seqs actually caps depth ---------------------------------------------------
# It was listed as read by boltz2/esmfold2/openfold3/openbind and unread by protenix/opendde/
# rf3. Two of those were wrong: the OF3 family read OF3_MAX_MSA_SEQS, never the flag. All of
# them cap now, through one truncation function, and only when the user asks -- protenix,
# opendde, rf3 and the OF3 family fold the resolved alignment whole by default, so inheriting
# boltz2's 8192 would silently change every fold they have already produced.

A3M = ">q\nMKTA\n>h1\nMKTS\n>h2\nMKSA\n>h3\nMATA\n"


def test_cap_a3m_text_counts_records_from_the_top():
    from tt_bio.main import cap_a3m_text

    assert cap_a3m_text(A3M, 2) == ">q\nMKTA\n>h1\nMKTS\n"
    assert cap_a3m_text(A3M, 1) == ">q\nMKTA\n"


def test_an_uncapped_a3m_is_returned_untouched():
    """The control: no cap, or a cap the file already fits under, must not rewrite the input."""
    from tt_bio.main import cap_a3m_text

    for cap in (None, 0, 4, 99):
        assert cap_a3m_text(A3M, cap) is A3M


def test_cap_a3m_file_only_writes_a_copy_when_it_has_to(tmp_path):
    from tt_bio.main import cap_a3m_file

    src = tmp_path / "aln.a3m"
    src.write_text(A3M)
    assert cap_a3m_file(src, None, tmp_path) == src
    assert cap_a3m_file(src, 99, tmp_path) == src
    out = cap_a3m_file(src, 2, tmp_path)
    assert out != src and out.read_text().count(">") == 2


def test_the_cap_reaches_every_msa_path():
    """Each model's MSA loading path reads the cap the CLI put in the config. Without this
    the flag is accepted and dropped, which is exactly what it did on protenix/opendde/rf3."""
    from tt_bio import worker
    from tt_bio.worker import _WorkerState

    assert 'cfg.get("msa_cap")' in inspect.getsource(worker._build_chain_specs), \
        "protenix/opendde chain specs no longer apply the cap"
    for name in ("_predict_rf3_one", "_predict_openfold3_one"):
        assert 'cfg.get("msa_cap")' in _path_source(name), \
            f"{name} no longer applies the cap"
    assert 'cfg.get("msa_cap")' in inspect.getsource(worker._paired_a3ms), \
        "the protenix/opendde paired MSA is no longer capped"


def test_the_default_does_not_travel():
    """8192 is boltz2's and esmfold2's shipped default, not a cap the other models ever had.
    predict must pass the cap on only when the flag was set, or every protenix/opendde/rf3/
    OF3 fold silently changes depth."""
    from tt_bio.main import predict

    src = inspect.getsource(predict.callback)
    assert "ParameterSource.DEFAULT" in src and '"msa_cap": msa_cap' in src


@pytest.mark.parametrize("model", sorted(CAPABILITY))
def test_every_folding_model_reports_the_depth_it_used(model):
    """`msa: true` says an alignment was used, not how deep. --max_msa_seqs is only checkable
    from the outside if the depth is in the row."""
    from tt_bio.worker import _WorkerState

    paths = {"protenix-v1": "_protenix_emit", "protenix-v2": "_protenix_emit",
             "opendde": "_protenix_emit", "opendde-abag": "_protenix_emit",
             "openfold3": "_predict_openfold3_one", "openbind": "_predict_openfold3_one",
             "rf3": "_predict_rf3_one"}
    if model not in paths:
        pytest.skip(f"{model} has no MSA depth of its own to report")
    assert '"msa_depth"' in inspect.getsource(getattr(_WorkerState, paths[model]))
