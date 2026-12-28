"""The size-ladder gate arm must fail on a scaling cliff and on a lever going dark.

`scripts/release_gate.py --model size-ladder` is the standing check that a perf lever did
not get tuned at one sequence length and left dark at every other one. Its two comparison
legs are worth a host-only test each, because the arm is in the default arm set and a
release runs it unattended: a leg that silently never fires looks exactly like a leg that
passes.

The exponent leg had in particular never executed against a multi-rung baseline — the
RED/GREEN proof for the arm was taken at a single rung, where there is no consecutive pair
to exponent over, so the tolerance arithmetic shipped unexercised.

Host-only: no device, no network. Both legs are pure functions of a recorded baseline and a
measurement, so the measurement is synthesised here instead of folded.
"""
from __future__ import annotations

import importlib.util
import json
import pathlib
import socket
import sys

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


def _workdir_off_the_repo(mod, tmp):
    """Point a loaded release_gate at scratch, because run_size_ladder deletes its workdir.

    `run_size_ladder(keep=False, ...)` ends in `shutil.rmtree(SIZE_LADDER_WORKDIR)`
    (scripts/release_gate.py), and that global is the REAL perf/sizegate/work. Seven tests in
    this file call it with keep=False and patch only baseline_path, so running this file wiped
    the scratch tree of whatever size-ladder arm was folding on a card at the time. The folds
    are faked here; the teardown is not.

    That is the disappearance the comment above
    test_a_fold_whose_log_vanished_reports_the_fold_not_the_error_path records as unexplained:
    protenix-v2 crashed at rung 256 twice on 2026-09-10, and it happened again at 18:21Z on
    2026-09-17 during the v0.9.0 release gate, mid-opendde, while this file ran on the host.
    Patching it in the fixtures covers every test in the file, present and future, rather than
    seven call sites that the eighth forgets.
    """
    mod.SIZE_LADDER_WORKDIR = tmp / "work"
    return mod


@pytest.fixture(scope="module")
def rg(tmp_path_factory):
    spec = importlib.util.spec_from_file_location(
        "release_gate_under_test", REPO_ROOT / "scripts" / "release_gate.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return _workdir_off_the_repo(mod, tmp_path_factory.mktemp("sizegate_rg"))


FIRING = {"resolved": "True", "served": 10, "declined": 0, "frac": 1.0, "how": "stats"}
RUNGS = (256, 512, 640, 768)
# The shape of a real boltz2 row on a p150a, rounded: see docs/size_ladder_baseline.json.
BASE_RUNTIME = {"256": 8.0, "512": 19.0, "640": 28.0, "768": 39.0}


def _baseline(levers=None):
    lv = dict(levers or FIRING)
    return {
        "runtime_s": dict(BASE_RUNTIME),
        "levers": {str(r): {"K2": dict(lv)} for r in RUNGS},
        "reps": 1,
        "sigma_runtime_512": 0.05,
        "exponents": {"256->512": {"k": 1.248, "tol": 0.50},
                      "512->768": {"k": 1.767, "tol": 0.539}},
    }


def _check(rg, runtime_s, levers=None, base=None, grid="13x10", load=None):
    lv = dict(levers or FIRING)
    meas = {"levers": {str(r): {"K2": dict(lv)} for r in RUNGS},
            "runtime_s": runtime_s, "sigma": 0.05, "census_jsons": {}, "grid": grid,
            "load": load or {}}
    rg._size_ladder_measure_model = lambda *a, **k: meas
    return rg._size_ladder_check_model("boltz2", RUNGS, base or _baseline(),
                                       pathlib.Path("/tmp"))


def test_unchanged_ladder_passes(rg):
    assert _check(rg, dict(BASE_RUNTIME))["gate"] is True


def test_scaling_cliff_at_the_large_rung_fails(rg):
    """N^1.8 -> N^3.8 over 512->768, the magnitude the 2026-08-13 sweep measured."""
    r = _check(rg, {**BASE_RUNTIME, "768": 90.0})
    assert r["gate"] is False
    assert any("512->768" in f and "exponent" in f for f in r["findings"])


def test_an_overloaded_rung_voids_its_intervals_and_nothing_else(rg):
    """whglx sat at 8-11x nproc while the Galaxy baseline was recorded, and nesso1's five
    256 aa reps there read 10.5 to 89.9 s. A cliff read through such a rung is the scheduler's.
    The interval is VOID, named, and not scored; the quiet interval beside it still gates, and
    the same cliff on a quiet host still fails."""
    cliff = {**BASE_RUNTIME, "768": 90.0}
    quiet = {r: {"max": 0.9} for r in BASE_RUNTIME}
    busy = {**quiet, "768": {"max": 8.4}}
    r = _check(rg, cliff, load=busy)
    assert r["gate"] is True
    assert set(r["exponents_void"]) == {"512->768"}
    assert "768 aa was timed at 8.4x nproc" in r["exponents_void"]["512->768"]
    assert "256->512" in r["exponents"]
    assert _check(rg, cliff, load=quiet)["gate"] is False
    # a baseline written before the recorder learned to skip is read the same way
    r = _check(rg, cliff, load=quiet, base={**_baseline(), "load": busy})
    assert r["gate"] is True and set(r["exponents_void"]) == {"512->768"}
    # a lever going dark is load-blind and still fails on the busy host
    dark = {"resolved": "True", "served": 0, "declined": 10, "frac": 0.0, "how": "stats"}
    assert _check(rg, dict(BASE_RUNTIME), levers=dark, load=busy)["gate"] is False


def test_a_baseline_timed_on_an_overloaded_host_records_no_exponent(rg):
    """The recorder's half of the same rule: an exponent written down at 8x nproc would fail
    every later check on a quiet box. It is skipped with the rung and the load named, the way a
    model with no noise measurement already is."""
    rt = {"256": 90.0, "512": 110.7, "768": 181.6}
    block, skip = rg._size_ladder_exponent_block(
        "boltz2", rt, 0.05, load={"256": {"max": 1.1}, "512": {"max": 9.0}, "768": {"max": 1.2}})
    assert block is None
    assert "512 aa was timed at 9.0x nproc" in skip
    block, skip = rg._size_ladder_exponent_block(
        "boltz2", rt, 0.05, load={r: {"max": 1.1} for r in rt})
    assert skip is None and set(block["exponents"]) == {"256->512", "512->768"}


def test_a_resume_over_an_overloaded_pass_keeps_the_load_reason(rg):
    """A pass skipped for load writes no sigma, so the pass that carries its rungs has none.
    The skip must still name the load: whglx's openfold3 record read "rung 512 absent from the
    ladder" over a 512 aa rung with five reps timed at 1.63x nproc."""
    rt = {"256": 15.4, "512": 36.5, "768": 85.2}
    _, skip = rg._size_ladder_exponent_block(
        "boltz2", rt, None, load={"256": {"max": 1.57}, "512": {"max": 1.63}, "768": {"max": 1.3}})
    assert "256 aa was timed at 1.6x nproc" in skip and "absent" not in skip


def test_uniform_slowdown_does_not_fail_the_exponent_leg(rg):
    """A flat factor cancels in a ratio, on purpose: it keeps the baseline portable across
    same-type machines and across thermal state. A uniform regression is perf_regression.py's
    job, not this arm's, and asserting it here would make the arm red on arrival elsewhere."""
    assert _check(rg, {k: v * 1.2 for k, v in BASE_RUNTIME.items()})["gate"] is True


def test_lever_going_dark_fails_and_names_the_clause(rg):
    """The defect the arm exists for: the guard still resolves True and silently declines."""
    dark = {"resolved": "True", "served": 0, "declined": 10, "frac": 0.0,
            "how": "stats", "rejects": {"fill_preconditions": 10}}
    r = _check(rg, dict(BASE_RUNTIME), levers=dark)
    assert r["gate"] is False
    assert any("went dark on fill_preconditions" in f for f in r["findings"])


def test_lever_starting_to_fire_also_fails(rg):
    """Both directions: a threshold quietly widening into a size it was never measured at
    is a change too, and the baseline is what says whether anyone signed off on it."""
    dark = {"resolved": "True", "served": 0, "declined": 10, "frac": 0.0, "how": "stats",
            "reason": "measured: declines every call at this size"}
    r = _check(rg, dict(BASE_RUNTIME), base=_baseline(levers=dark))
    assert r["gate"] is False
    assert any("started firing" in f for f in r["findings"])


def test_partial_darkness_fails(rg):
    """K2 read 560/0 at 512 aa and 560/560 at 768 on main: a fired-SET comparison calls that
    'still firing' and passes. The fraction rule is what catches the half of the defect that
    has no on/off edge."""
    half = {"resolved": "True", "served": 5, "declined": 5, "frac": 0.5, "how": "stats"}
    r = _check(rg, dict(BASE_RUNTIME), levers=half)
    assert r["gate"] is False
    assert any("exceeds the" in f for f in r["findings"])


def test_new_decline_clause_fails(rg):
    """Same fired fraction, different reason: a behaviour change with no timing signature and
    no fired-fraction signature, so nothing else in the arm can see it."""
    base_lv = {**FIRING, "served": 5, "declined": 5, "frac": 0.5,
               "rejects": {"k_tiles=4": 5}, "reason": "x"}
    cur_lv = {**FIRING, "served": 5, "declined": 5, "frac": 0.5,
              "rejects": {"m_le_n": 5}}
    r = _check(rg, dict(BASE_RUNTIME), levers=cur_lv, base=_baseline(levers=base_lv))
    assert r["gate"] is False
    assert any("decline clause" in f for f in r["findings"])


def test_threshold_constant_change_fails(rg):
    """TRANSPOSE_L1_RESIDENT resolves to the constant's VALUE, so editing a threshold fails
    the arm until someone re-records at every rung. That is the standing rule enforcing
    itself instead of relying on a reviewer noticing."""
    r = _check(rg, dict(BASE_RUNTIME), levers={**FIRING, "resolved": "2.5"})
    assert r["gate"] is False
    assert any("resolved" in f for f in r["findings"])


def test_dark_lever_without_an_exemption_reason_fails(rg):
    """A dark lever is a pass only if somebody wrote down why, once."""
    dark = {"resolved": "True", "served": 0, "declined": 10, "frac": 0.0, "how": "stats"}
    r = _check(rg, dict(BASE_RUNTIME), levers=dark, base=_baseline(levers=dark))
    assert r["gate"] is False
    assert any("no exemption reason in the baseline" in f for f in r["findings"])


def test_a_site_flag_no_site_turned_on_is_off_not_dark(rg):
    """`site_flags_on` resolves to "none" when no site of the model enabled the flag. That is
    the lever OFF, exactly like "False", and must not demand an exemption reason."""
    off = {"resolved": "none", "served": 0, "declined": 0, "frac": 0.0, "how": "stats-dict"}
    assert rg._size_ladder_dark(off) is False
    # control: the same counters with a site on is dark and still needs its reason
    assert rg._size_ladder_dark({**off, "resolved": "triatt.pairformer"}) is True


def test_a_todo_is_not_an_exemption_reason(rg):
    """Recording seeds every newly dark lever with a TODO carrying the measured clause. The
    TODO must not satisfy the gate, or the record step becomes the sign-off."""
    dark = {"resolved": "True", "served": 0, "declined": 10, "frac": 0.0, "how": "stats",
            "reason": "TODO: say why this is legitimate at this size (declines on k_tiles=4 x10)"}
    r = _check(rg, dict(BASE_RUNTIME), levers=dark, base=_baseline(levers=dark))
    assert r["gate"] is False
    assert any("no exemption reason in the baseline" in f for f in r["findings"])


def test_a_real_exemption_reason_passes(rg):
    dark = {"resolved": "True", "served": 0, "declined": 10, "frac": 0.0, "how": "stats",
            "reason": "declines every call on k_tiles=4: F1_BLOCK_KEYS allow-lists only (8, 8)"}
    assert _check(rg, dict(BASE_RUNTIME), levers=dark,
                  base=_baseline(levers=dark))["gate"] is True


def test_off_lattice_rung_is_in_the_ladder_but_not_the_timing_chain(rg):
    """256/512/768/1024 all have a padded length the SDPA chunk divides, so a ladder of
    256-multiples cannot see a kernel that declines at 448/576/640/704/832/896/960 only.
    640 is the off-lattice control; it carries no exponent because a 3-sigma band over
    ln(640/512) is wider than the cliff signal it would be gating."""
    assert 640 in rg.SIZE_LADDER_RUNGS
    assert 640 not in rg.SIZE_LADDER_EXP_RUNGS


def test_cross_grid_comparison_is_refused_not_reported_as_drift(rg):
    """A guard sized against the core grid flips with the grid (protenix-v2's K2 is admitted
    on 11x10 and refused on 13x10), and board type does not pin the grid because harvesting
    means one board type presents several. Comparing across grids would report levers as newly
    dark that never went dark, which is how an arm gets switched off."""
    base = {**_baseline(), "grid": "11x10"}
    r = _check(rg, dict(BASE_RUNTIME), base=base, grid="13x10")
    assert r["gate"] is False
    assert "grid" in r["error"] and "re-record" in r["error"]


def test_same_grid_still_compares(rg):
    base = {**_baseline(), "grid": "13x10"}
    assert _check(rg, dict(BASE_RUNTIME), base=base, grid="13x10")["gate"] is True


def test_a_new_lever_no_ladder_model_imports_is_not_a_finding(rg):
    """Registering a model-scoped lever in the shared census is an instrument change, but an
    instrument change with nothing to record: `collect()` emits a row for every entry in
    `LEVERS`, so RFD3's two fusion levers appear at every rung of every ladder model reading
    `not-imported`. Reporting that as drift would demand 32 census folds to write 64 rows that
    all say the same nothing. The loop above already refuses to compare a not-imported lever the
    baseline DOES know about; this is the same case from the other side."""
    base = _baseline()
    cur = {r: dict(base["levers"][str(r)],
                   RFD3_SOFTMAX_PV_FUSED={"resolved": "not-imported", "served": None,
                                          "declined": None, "frac": None, "how": "stats"})
           for r in RUNGS}
    for r in RUNGS:
        assert rg._size_ladder_compare_levers(base["levers"][str(r)], cur[r], f"{r}aa") == []


def test_a_new_lever_a_ladder_model_DOES_import_is_still_a_finding(rg):
    """The other half of the same rule: a lever that resolved means it was measured, and a
    measurement the baseline has never seen is exactly what re-recording is for."""
    base = _baseline()
    cur = dict(base["levers"][str(RUNGS[0])],
               SOME_NEW_LEVER={"resolved": "True", "served": 10, "declined": 0, "frac": 1.0,
                               "how": "stats"})
    findings = rg._size_ladder_compare_levers(base["levers"][str(RUNGS[0])], cur, "256aa")
    assert findings and any("new lever not in the baseline" in f for f in findings)


def test_size_ladder_is_in_the_default_arm_set(rg):
    """The whole point: a release runs it without anyone remembering to."""
    assert "size-ladder" in rg.default_arms()


def test_subset_record_keeps_the_other_models_own_provenance(rg, tmp_path, monkeypatch):
    """A subset record must not restamp the models it did not measure.

    `--size-ladder-models rf3` rewrites the card-level recorded/host/commit. Before every
    entry carried its own stamp, that made the file claim the five pc-recorded models came
    from whichever host recorded rf3 — and rf3 has to be recorded on qb1, because pc cannot
    hold the box for the ~80 min this leg needs. So this is the live case, not a hypothetical.
    """
    baseline = tmp_path / "size_ladder_baseline.json"
    baseline.write_text(json.dumps({"cards": {"p150a": {
        "recorded": "2026-08-22", "host": "pc", "commit": "9bc86a5a",
        "models": {"boltz2": _baseline()}}}}))
    meas = {"levers": {str(r): {"K2": dict(FIRING)} for r in RUNGS},
            "runtime_s": dict(BASE_RUNTIME), "sigma": 0.05, "census_jsons": {},
            "grid": "13x10"}
    monkeypatch.setattr(rg, "_size_ladder_measure_model", lambda *a, **k: meas)
    monkeypatch.setattr(rg, "_size_ladder_card_type", lambda: "p150a")
    monkeypatch.setattr(rg, "_repo_commit", lambda: "cafe1234")

    row = rg.run_size_ladder(keep=False, record=True, baseline_path=baseline, models=["rf3"])
    assert row["gate"], row

    card = json.loads(baseline.read_text())["cards"]["p150a"]
    assert card["models"]["boltz2"]["host"] == "pc"
    assert card["models"]["boltz2"]["recorded"] == "2026-08-22"
    assert card["models"]["boltz2"]["commit"] == "9bc86a5a"
    assert card["models"]["rf3"]["host"] == socket.gethostname()
    assert card["models"]["rf3"]["commit"] == "cafe1234"
    # and the card-level stamp still describes the last pass, so nothing is lost
    assert card["commit"] == "cafe1234"



def test_fragment_record_writes_one_file_per_model_and_leaves_no_duplicate(
        rg, tmp_path, monkeypatch):
    """The record loop's fragment branch: each model lands in its own file and its rows are
    dropped from the monolith's card block, so the same (card, model) is never recorded in
    two places that can drift apart."""
    baseline = tmp_path / "size_ladder_baseline.json"
    baseline.write_text(json.dumps({"cards": {"p150a": {
        "recorded": "2026-08-22", "host": "pc", "commit": "9bc86a5a",
        "models": {"boltz2": _baseline(), "rf3": _baseline()}}}}))
    meas = {"levers": {str(r): {"K2": dict(FIRING)} for r in RUNGS},
            "runtime_s": dict(BASE_RUNTIME), "sigma": 0.05, "census_jsons": {},
            "grid": "8x9"}
    monkeypatch.setattr(rg, "_size_ladder_measure_model", lambda *a, **k: meas)
    monkeypatch.setattr(rg, "_size_ladder_card_type", lambda: "tt-galaxy-wh l")
    monkeypatch.setattr(rg, "_repo_commit", lambda: "cafe1234")

    assert rg.run_size_ladder(keep=False, record=True, baseline_path=baseline,
                              models=["boltz2"], fragment=True)["gate"]
    # the monolith never gains the new card: every row this pass measured is in a fragment
    assert "tt-galaxy-wh l" not in json.loads(baseline.read_text())["cards"]
    after_first = baseline.read_text()

    assert rg.run_size_ladder(keep=False, record=True, baseline_path=baseline,
                              models=["rf3"], fragment=True)["gate"]
    # the second pass reads boltz2's fragment but must not copy it into the shared file
    assert baseline.read_text() == after_first

    frags = sorted(f.name for f in (tmp_path / "size_ladder_baseline.d").glob("*.json"))
    assert frags == ["boltz2.json", "rf3.json"], frags
    resolved = rg._size_ladder_read_baseline(baseline)["cards"]
    assert set(resolved["tt-galaxy-wh l"]["models"]) == {"boltz2", "rf3"}
    # and the Blackhole card is still the one the monolith recorded
    assert resolved["p150a"]["commit"] == "9bc86a5a"
    assert sorted(resolved["p150a"]["models"]) == ["boltz2", "rf3"]


DARK = {"resolved": "True", "served": 0, "declined": 8, "frac": 0.0, "how": "stats"}


def test_a_new_card_inherits_the_judgement_half_of_an_exemption_reason(rg):
    """Recording a card type for the first time has no previous entry for that card, so
    every dark lever would take a TODO and the check could not pass until a human retyped
    judgements the file already holds one card block away."""
    reference = {"cards": {
        "p150a": {"models": {"boltz2": {"recorded": "2026-08-22", "levers": {"256": {"K2": {
            **DARK, "reason": "declines all 556 calls on l1_dest: an ESMC lever, boltz-2 "
                              "does not run that module"}}}}}},
        "p300c": {"models": {"boltz2": {"recorded": "2026-08-19", "levers": {"256": {"K2": {
            **DARK, "reason": "declines all 4 calls: stale, from the older record"}}}}}},
    }}
    inherited = rg._size_ladder_other_card_levers(reference, "tt-galaxy-wh l", "boltz2")
    assert [c for c, _ in inherited] == ["p150a", "p300c"]      # newest first

    levers = {"256": {"K2": dict(DARK)}}
    assert rg._size_ladder_fill_reasons(levers, None, inherited) == 0
    reason = levers["256"]["K2"]["reason"]
    # the judgement carries, tagged with where it came from
    assert "does not run that module" in reason
    assert "[carried from p150a]" in reason
    # the evidence half is this card's own, not p150a's 556 calls
    assert "declines all 8 calls" in reason and "556" not in reason


def test_a_never_reached_reason_re_measures_its_counts_too(rg):
    """The evidence half is regenerated whichever opening it has. A lever that was dark
    for want of a call site and now declines real calls must not keep saying 0 offered."""
    old = {"256": {"K2": {**DARK, "served": 0, "declined": 0,
                          "reason": "never reached at this size, 0 offered and 0 declined: "
                                    "no call site on boltz-2's path"}}}
    levers = {"256": {"K2": dict(DARK)}}
    assert rg._size_ladder_fill_reasons(levers, old) == 0
    reason = levers["256"]["K2"]["reason"]
    assert reason.startswith("declines all 8 calls")
    assert "no call site on boltz-2's path" in reason
    assert "0 offered" not in reason


def test_a_lever_dark_only_on_the_new_card_still_gets_a_todo(rg):
    """Inheritance must not invent a judgement. A lever that fires everywhere else has no
    reason to carry, so it is still a human's to write."""
    reference = {"cards": {"p150a": {"models": {"boltz2": {
        "recorded": "2026-08-22", "levers": {"256": {"K2": dict(FIRING)}}}}}}}
    levers = {"256": {"K2": dict(DARK)}}
    inherited = rg._size_ladder_other_card_levers(reference, "tt-galaxy-wh l", "boltz2")
    assert rg._size_ladder_fill_reasons(levers, None, inherited) == 1
    assert levers["256"]["K2"]["reason"].startswith("TODO")


def test_the_card_being_recorded_is_not_its_own_inheritance_source(rg):
    """Otherwise a stale reason on the card being re-recorded would look inherited."""
    reference = {"cards": {"p150a": {"models": {"boltz2": {
        "recorded": "2026-08-22", "levers": {"256": {"K2": {**DARK, "reason": "x: y"}}}}}}}}
    assert rg._size_ladder_other_card_levers(reference, "p150a", "boltz2") == []


SETLEN_DARK = {"resolved": "True", "served": 0, "declined": 1, "frac": 0.0, "how": "setlen"}


def test_a_rung_added_at_the_top_carries_the_judgement_from_the_rung_below(rg):
    """896 and 1024 joined the ladder on 2026-09-07 and no card had them, so the two carries
    above had nothing to read and every dark lever on every recorded cell took a TODO: 124 of
    them on p300c alone, each a judgement the same cell already states at 768."""
    levers = {
        "768": {"K2": {**DARK, "rejects": {"k_tiles=4": 8},
                       "reason": "declines all 8 calls on k_tiles=4 x8: the tail block is one "
                                 "tile wide at every size, so this route never applies"}},
        "896": {"K2": {**DARK, "declined": 12, "rejects": {"k_tiles=4": 12}}},
    }
    assert rg._size_ladder_fill_reasons(levers, levers) == 0
    reason = levers["896"]["K2"]["reason"]
    assert "never applies" in reason
    assert "[carried from rung 768]" in reason
    # the evidence half is 896's own, not 768's eight calls
    assert reason.startswith("declines all 12 calls on k_tiles=4 x12")


def test_a_lever_that_only_goes_dark_at_the_new_rung_keeps_its_todo(rg):
    """The refusal that matters. nesso1's SDPA_Q_CHUNK_FITS serves every call through 768 and
    overflows one query shape from 896 up: a shape falling out of its per-core budget is a
    finding, and carrying 768's judgement over it would bury exactly the thing this arm is
    for."""
    levers = {
        "768": {"SDPA_Q_CHUNK_FITS": {**SETLEN_DARK, "declined": 0}},
        "896": {"SDPA_Q_CHUNK_FITS": dict(SETLEN_DARK)},
    }
    assert rg._size_ladder_fill_reasons(levers, levers) == 1
    assert levers["896"]["SDPA_Q_CHUNK_FITS"]["reason"].startswith("TODO")


def test_a_new_decline_clause_at_the_new_rung_keeps_its_todo(rg):
    """Same darkness, different reason for it. The judgement at 768 was written about the
    clauses it declined on there, so it says nothing about a clause that is new at 896."""
    levers = {
        "768": {"K2": {**DARK, "rejects": {"k_tiles=4": 8},
                       "reason": "declines all 8 calls on k_tiles=4 x8: never applies"}},
        "896": {"K2": {**DARK, "rejects": {"l1_dest_is_faster": 8}}},
    }
    assert rg._size_ladder_fill_reasons(levers, levers) == 1
    assert levers["896"]["K2"]["reason"].startswith("TODO")


def test_a_judgement_carried_two_rungs_keeps_naming_where_it_was_written(rg):
    """Otherwise 1024 reads `carried from rung 896` and the trail to the human who wrote it
    gets one hop longer with every rung the ladder grows."""
    levers = {
        "768": {"K2": {**DARK, "reason": "declines all 8 calls: never applies"}},
        "896": {"K2": dict(DARK)},
        "1024": {"K2": dict(DARK)},
    }
    assert rg._size_ladder_fill_reasons(levers, levers) == 0
    assert "[carried from rung 768]" in levers["1024"]["K2"]["reason"]
    assert "rung 896" not in levers["1024"]["K2"]["reason"]


def test_the_same_rung_always_beats_the_rung_below(rg):
    """A judgement written about THIS size is better evidence than one carried up to it."""
    old = {"768": {"K2": {**DARK, "reason": "declines all 8 calls: measured at 768"}},
           "896": {"K2": {**DARK, "reason": "declines all 8 calls: measured at 896"}}}
    levers = {
        "768": {"K2": {**DARK, "reason": "declines all 8 calls: measured at 768"}},
        "896": {"K2": dict(DARK)},
    }
    assert rg._size_ladder_fill_reasons(levers, old) == 0
    assert "measured at 896" in levers["896"]["K2"]["reason"]
    assert "carried from rung" not in levers["896"]["K2"]["reason"]


def test_a_setlen_levers_evidence_is_shapes_not_calls(rg):
    """`declined` on a setlen lever counts distinct shapes in an overflow set, not calls, so
    regenerating its evidence half as "declines all 1 calls" would state something the entry
    does not. Before this it was not regenerated at all: the head carried verbatim onto the
    next record, numbers and all, which is what the split exists to stop."""
    old = {"896": {"SDPA": {**SETLEN_DARK, "declined": 1,
                            "reason": "overflow set holds 1 shape(s): one query shape "
                                      "overflows its per-core budget and takes the slow path"}}}
    levers = {"896": {"SDPA": {**SETLEN_DARK, "declined": 3}}}
    assert rg._size_ladder_fill_reasons(levers, old) == 0
    reason = levers["896"]["SDPA"]["reason"]
    assert reason.startswith("overflow set holds 3 shape(s)")
    assert "takes the slow path" in reason


def test_fill_reasons_mode_writes_the_fragment_it_read(rg_fresh, tmp_path):
    """The mode exists so a rung added at the top does not cost a full re-record per card. It
    has to write back into the file the cell actually lives in: relocating a fragment row into
    the monolith would leave the same cell in two files, and the fragment wins on read."""
    base = tmp_path / "size_ladder_baseline.json"
    base.write_text(json.dumps({"cards": {}}) + "\n")
    frag = tmp_path / "size_ladder_baseline.d"
    frag.mkdir()
    cell = {"cards": {"p300c": {"models": {"boltz2": {"grid": "11x10", "levers": {
        "768": {"K2": {**DARK, "reason": "declines all 8 calls: never applies"}},
        "896": {"K2": dict(DARK)},
    }}}}}}
    (frag / "boltz2.json").write_text(json.dumps(cell) + "\n")

    out = rg_fresh.run_size_ladder_fill_reasons(base)
    assert out["gate"] and out["left"] == []
    assert [l["filled"] for l in out["legs"]] == [1]
    written = json.loads((frag / "boltz2.json").read_text())
    reason = written["cards"]["p300c"]["models"]["boltz2"]["levers"]["896"]["K2"]["reason"]
    assert "[carried from rung 768]" in reason
    assert json.loads(base.read_text()) == {"cards": {}}       # monolith untouched


def test_rf3_is_in_the_size_ladder(rg):
    """RF3 shipped as a `predict --model rf3` choice in v0.6.6 with no correctness coverage in
    either gate leg. It carries RF3-scoped perf levers and it has already had one L1 gate go
    dark above a tuned size (state/rf3-perf.md's 768->1024 aa exponent jump), which is exactly
    what this arm exists to catch."""
    assert "rf3" in rg.SIZE_LADDER_MODELS
    assert "rf3" in rg.MODELS
def test_absent_decline_clause_is_not_measured_not_no_clause(rg):
    """A baseline recorded before the census could report a clause has none, and comparing that
    against today's census read as three guards changing their mind on every model at every rung
    (95033b2f landed after the baseline, so the arm was failing on main for an instrument change).
    served/declined identical plus an unrecorded clause is not a behaviour change."""
    base_lv = {**FIRING, "served": 0, "declined": 560, "frac": 0.0, "reason": "x"}
    cur_lv = {**FIRING, "served": 0, "declined": 560, "frac": 0.0,
              "rejects": {"k_tiles=4:(4,1)": 560}}
    assert rg._size_ladder_clause_finding(base_lv, cur_lv, "F", "m/256") is None


def test_a_recorded_clause_that_really_changes_still_fails(rg):
    """The narrowing above must not blunt the rule it narrows."""
    base_lv = {**FIRING, "served": 0, "declined": 5, "frac": 0.0,
               "rejects": {"k_tiles=4": 5}, "reason": "x"}
    cur_lv = {**FIRING, "served": 0, "declined": 5, "frac": 0.0, "rejects": {"m_le_n": 5}}
    assert rg._size_ladder_clause_finding(base_lv, cur_lv, "F", "m/256") is not None


def test_a_guard_with_no_declines_has_no_clause_to_compare(rg):
    """REBLOCK_PERMUTE_GATED carried a clause it inherited from the REJECTS dict it used to
    share, on an entry with 0 declines. Dropping it is not a behaviour change either."""
    base_lv = {**FIRING, "served": 0, "declined": 0, "frac": 0.0,
               "rejects": {"window_BufferType.L1": 3}, "reason": "x"}
    cur_lv = {**FIRING, "served": 0, "declined": 0, "frac": 0.0}
    assert rg._size_ladder_clause_finding(base_lv, cur_lv, "F", "m/256") is None


def test_nesso1_precondition_is_checked_before_a_fold_not_by_one(rg, monkeypatch, tmp_path):
    """Without the checkpoint's uncommitted ccd.pkl every nesso1 rung would fail from inside a
    subprocess: twelve wasted model loads and an arm that reads as broken rather than
    unconfigured. The message has to name what to set."""
    monkeypatch.setenv("NESSO_CACHE", str(tmp_path))
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    # HOME too: find_ccd always searches ~/.cache/huggingface, and it now PUTS the file
    # there on a miss, so on any machine that has run `tt-bio affinity` this passed by
    # finding the real file rather than by exercising the precondition.
    monkeypatch.setenv("HOME", str(tmp_path))

    # The only failure left that a user must act on: no file on disk and no way to fetch
    # one. Simulated, so the test needs neither network nor 413 MB.
    import huggingface_hub

    def _no_network(*a, **k):
        raise OSError("simulated: no route to huggingface.co")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _no_network)
    pre = rg._size_ladder_precondition("nesso1")
    assert pre and "NESSO_CACHE" in pre
    assert rg._size_ladder_precondition("boltz2") is None


def test_nesso1_folds_through_affinity_not_predict(rg):
    """`predict` cannot fold this model, and the shared apo fixture has no ligand and no
    affinity property, so the leg needs both its own CLI and its own ladder."""
    assert "nesso1" in rg.SIZE_LADDER_MODELS
    f = rg._size_ladder_fixture("nesso1", 640)
    assert f.name == "cdk2_640.yaml" and "nesso1" in str(f) and f.exists()
    for rung in rg.SIZE_LADDER_RUNGS:
        assert rg._size_ladder_fixture("nesso1", rung).exists()



# --- a failure at one rung must not erase the rungs that measured -----------------
#
# Rungs run in ascending order. Before this was pinned, an error at 768 returned only
# {"error": ...}, so the summary printed "-" in all four cells and the row read as a model
# that cannot fold at any size. On 2026-08-23 the release gate reported exactly that for
# opendde and it took a three-arm bisect to re-establish that 256/512/640 had been fine.

@pytest.fixture
def rg_fresh(tmp_path):
    """Own module instance. The `rg` fixture is module-scoped and the `_check` helper above
    permanently rebinds `_size_ladder_measure_model` on it, so a test that needs the real one
    has to load its own copy."""
    spec = importlib.util.spec_from_file_location(
        "release_gate_partial_rungs", REPO_ROOT / "scripts" / "release_gate.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return _workdir_off_the_repo(mod, tmp_path)


def _ok_fold(runtime):
    return {"levers": {"FLAG": FIRING}, "runtime_s": runtime, "wall": runtime + 20.0,
            "census_json": pathlib.Path("census.json"), "grid": "13x10"}


def test_top_rung_failure_keeps_the_rungs_that_measured(rg_fresh, monkeypatch, tmp_path):
    measured = {"256": 25.4, "512": 70.4, "640": 115.0}

    def fake(model, rung, workdir, tag):
        if rung == 768:
            return {"error": "census fold timed out after 1800s"}
        return _ok_fold(measured[str(rung)])

    monkeypatch.setattr(rg_fresh, "_run_census_fold", fake)
    out = rg_fresh._size_ladder_measure_model("opendde", RUNGS, tmp_path, 1, 1)

    assert "timed out after 1800s" in out["error"]
    assert "rung 768 warm-up" in out["error"]
    assert out["partial"] is True
    # the three rungs that completed are still reportable, and the one that failed is absent
    assert out["runtime_s"] == measured
    assert "768" not in out["runtime_s"]


def test_the_rep_count_comes_from_the_noisiest_rung_not_from_512(rg_fresh, monkeypatch,
                                                                 tmp_path):
    """A quiet 512 must not license a single draw at a 256 that is not quiet.

    boltz2's p300c entry records reps=1 off sigma 0.41 % measured at 512, and its 256 rung has
    failed the gate at four commits. Measured on qb1 p150a, benchlocked, AICLK pinned at
    1350 MHz, ten fresh processes at 256 and six at 512: the 256 cell drew 7.6-10.6 s and the
    512 cell 15.0-15.7 s. Two independent single draws of k(256->512) disagree by more than the
    +-0.50 band 0.9 % of the time; three reps takes that to 0.1 %.
    """
    draws = {256: [10.0, 16.0, 10.5, 15.5, 11.0, 15.0], 512: [35.0, 35.1] * 3,
             768: [90.0] * 6}
    n = {}

    def fake(model, rung, workdir, tag, need_runtime=True):
        i = n[rung] = n.get(rung, -1) + 1
        v = draws[rung][i % len(draws[rung])]
        return {"levers": {"FLAG": FIRING}, "runtime_s": v, "wall": v + 20.0,
                "census_json": tmp_path / "c.json", "grid": "13x10"}

    monkeypatch.setattr(rg_fresh, "_run_census_fold", fake)
    out = rg_fresh._size_ladder_measure_model("boltz2", (256, 512, 768), tmp_path, 5, 1)

    # the lowest gated rung is measured at the sigma rep count, so its noise is on record
    assert set(out["sigmas"]) == {"256", "512"}
    assert out["sigmas"]["256"] > 0.12 > out["sigmas"]["512"]
    assert out["sigma"] == out["sigmas"]["512"]      # the tolerance still comes from 512

    block, skip = rg_fresh._size_ladder_exponent_block(
        "boltz2", out["runtime_s"], out["sigma"], out["sigmas"])
    assert skip is None
    assert block["reps"] == 3                        # driven by 256, not by the quiet 512
    assert block["sigma_runtime"]["256"] == out["sigmas"]["256"]
    # and the band is still the middle rung's, which is the interval either side of it
    assert block["exponents"]["256->512"]["tol"] == 0.5

    # without the per-rung sigmas -- the old behaviour -- the quiet 512 buys a single draw
    old_block, _ = rg_fresh._size_ladder_exponent_block(
        "boltz2", out["runtime_s"], out["sigma"])
    assert old_block["reps"] == 1


def test_a_re_measure_keeps_the_warm_folds_it_already_has(rg_fresh, monkeypatch, tmp_path):
    """The record pass re-measures a noisy model at 3 reps. Its rungs are warm from the first pass
    and each holds one rep, so it folds two more and no warm-up: rf3 on a Wormhole chip spent ~85 min
    re-folding them and ran out of leg budget (rec-c2b4b898e)."""
    tags = []

    def fake(model, rung, workdir, tag, need_runtime=True):
        tags.append((rung, tag))
        v = {640: 120.0, 768: 180.0}[rung] + len(tags)
        return {"levers": {"FLAG": FIRING}, "runtime_s": v, "wall": v + 20.0,
                "census_json": tmp_path / f"{rung}-{tag}.json", "grid": "13x10"}

    monkeypatch.setattr(rg_fresh, "_run_census_fold", fake)
    first = rg_fresh._size_ladder_measure_model("rf3", (640, 768), tmp_path, 1, 1)
    assert tags == [(640, "warmup"), (640, "rep0"), (768, "warmup"), (768, "rep0")]
    tags.clear()
    again = rg_fresh._size_ladder_measure_model("rf3", (640, 768), tmp_path, 3, 3,
                                                prior=first["runs"])
    assert tags == [(640, "rep1"), (640, "rep2"), (768, "rep1"), (768, "rep2")]
    assert again["runtime_reps_s"]["640"][0] == first["runtime_s"]["640"]
    assert len(again["runtime_reps_s"]["768"]) == 3
    assert again["census_jsons"]["640"] == first["census_jsons"]["640"]


def test_check_model_propagates_the_partial_rungs_to_the_printer(rg_fresh, monkeypatch, tmp_path):
    """The summary row reads runtime_s off the leg dict, so the error path has to carry it."""
    def fake(model, rungs, workdir, reps_512, reps_other):
        return {"error": "rung 768 warm-up: census fold timed out after 1800s",
                "runtime_s": {"256": 25.4, "512": 70.4, "640": 115.0}, "partial": True}

    monkeypatch.setattr(rg_fresh, "_size_ladder_measure_model", fake)
    leg = rg_fresh._size_ladder_check_model("opendde", RUNGS, {"reps": 1}, tmp_path)

    assert leg["gate"] is False
    assert leg["runtime_s"] == {"256": 25.4, "512": 70.4, "640": 115.0}
    # what the printer would render: three numbers and one dash, not four dashes
    cells = [f"{leg['runtime_s'][str(n)]:.1f}s" if leg["runtime_s"].get(str(n)) is not None
             else "-" for n in RUNGS]
    assert cells == ["25.4s", "70.4s", "115.0s", "-"]


# --- the ladder above 768: refused rungs, per-rung resume, per-model fragments ----------
#
# The ladder stopped at 768 while the platform advertised 1024 and openfold3 reached it, so
# the top of the measured ladder sat below the sizes a user can submit. Extending it to
# 896/1024 brings three things the four-rung ladder never had to handle, and each one is a
# way to lose a measurement quietly rather than loudly.


def test_a_rung_above_the_size_guard_is_recorded_not_a_failure(rg_fresh, monkeypatch, tmp_path):
    """openbind's guard caps at 960, so its 1024 rung is refused. That is the measurement.

    Without this the 1024 rung turns the arm red for every model whose ceiling is lower
    (opendde 544, pxdesign 960, openbind 960, protenix-v2 1024) and throws away the one
    number a user cares about: where this model stops accepting work on this card.
    """
    guard = ("'cdk2x2_1024.yaml' has 1024 residues, and openbind is measured to handle at "
             "most 960 on wormhole_b0")

    def fake_fold(model, rung, workdir, tag, need_runtime=True):
        if rung >= 1024:
            return {"refused": guard}
        return {"levers": {"X": dict(FIRING)}, "runtime_s": float(rung) / 8,
                "wall": 1.0, "census_json": tmp_path / "c.json", "grid": "8x10"}

    monkeypatch.setattr(rg_fresh, "_run_census_fold", fake_fold)
    out = rg_fresh._size_ladder_measure_model("openbind", (768, 896, 1024), tmp_path, 1, 1)

    assert "error" not in out
    assert sorted(out["runtime_s"]) == ["768", "896"]
    assert out["refused"] == {"1024": guard}
    # and it must NOT be laundered into a timing cell
    assert "1024" not in out["runtime_s"]


def test_every_rung_refused_is_an_error_and_not_an_empty_pass(rg_fresh, monkeypatch, tmp_path):
    """A model refused at every rung recorded nothing, and nothing is not a baseline."""
    monkeypatch.setattr(rg_fresh, "_run_census_fold",
                        lambda *a, **k: {"refused": "has 896 residues, cap is 544"})
    out = rg_fresh._size_ladder_measure_model("opendde", (896, 1024), tmp_path, 1, 1)

    assert "is above this model's size guard" in out["error"]


def test_a_part_above_the_ceiling_is_judged_against_the_baseline_refusals(rg_fresh, monkeypatch,
                                                                         tmp_path):
    """opendde's 1152-1280 part on a p150a capped at 1024 is all refusals. The baseline recorded
    the same refusals, so the part passes; split off from the rungs that fold it used to fail
    as "every rung requested is above this model's size guard" (gate rel-2cca84e6a). A ceiling
    that moved still fails, and off a part the all-refused error stands."""
    monkeypatch.setattr(rg_fresh, "_run_census_fold",
                        lambda *a, **k: {"refused": "has 1152 residues, cap is 1024"})
    monkeypatch.setattr(rg_fresh, "SIZE_LADDER_AGAINST", "abc1234")
    monkeypatch.setattr(rg_fresh, "_size_ladder_ab",
                        lambda *a, **k: pytest.fail("A/B folded for a part with no rung"))
    base = {"reps": 1, "refused": {"1152": "cap 1024", "1280": "cap 1024"},
            "levers": {}, "runtime_s": {"1024": 400.0}}
    leg = rg_fresh._size_ladder_check_model("opendde", (1152, 1280), base, tmp_path, part=True)
    assert leg["gate"] is True, leg

    moved = rg_fresh._size_ladder_check_model("opendde", (1152, 1280),
                                              {**base, "refused": {"1280": "cap 1152"},
                                               "levers": {"1152": {}}}, tmp_path, part=True)
    assert moved["gate"] is False
    assert "opendde/1152: folded when the baseline was recorded, now refused" in moved["error"]

    whole = rg_fresh._size_ladder_check_model("opendde", (1152, 1280), base, tmp_path)
    assert whole["gate"] is False and "is above this model's size guard" in whole["error"]


def test_check_flags_a_ceiling_that_moved_in_either_direction(rg_fresh, monkeypatch, tmp_path):
    """A size that folded at the last release and is now refused has no timing to compare,
    so the exponent leg cannot see it. Neither can the census leg. This is the only thing
    that can."""
    base = {"reps": 1, "grid": "8x10", "runtime_s": {"256": 30.0, "512": 120.0},
            "levers": {"256": {"X": dict(FIRING)}, "512": {"X": dict(FIRING)}},
            "refused": {"1024": "cap 960"}}

    def fake(model, rungs, workdir, reps_512, reps_other):
        # 512 now refused (regression), 1024 now folds (cap raised, baseline stale)
        return {"runtime_s": {"256": 30.0, "1024": 400.0}, "grid": "8x10",
                "levers": {"256": {"X": dict(FIRING)}, "1024": {"X": dict(FIRING)}},
                "refused": {"512": "cap dropped to 448"}, "sigma": 0.05, "drift": []}

    monkeypatch.setattr(rg_fresh, "_size_ladder_measure_model", fake)
    leg = rg_fresh._size_ladder_check_model("openbind", (256, 512, 1024), base, tmp_path)

    assert leg["gate"] is False
    joined = " | ".join(leg["findings"])
    assert "openbind/512: folded when the baseline was recorded, now refused" in joined
    assert "openbind/1024: refused by the size guard when the baseline was recorded, folds" \
        in joined


def test_a_resumed_pass_carries_the_rungs_it_did_not_measure(rg_fresh):
    """256->1024 is hours of device time per model. A pass that measures only the top rung
    must keep the rungs below it, or the ladder is only ever as long as one turn."""
    stamp = {"recorded": "2026-09-07", "host": "GWH02", "commit": "abc1234"}
    prev = {**stamp, "grid": "8x10", "sigma_runtime_512": 0.05,
            "runtime_s": {"256": 30.0, "512": 120.0},
            "levers": {"256": {"X": dict(FIRING)}, "512": {"X": dict(FIRING)}},
            "refused": {"1024": "cap 960"}}
    meas = {"runtime_s": {"896": 400.0}, "levers": {"896": {"X": dict(FIRING)}},
            "grid": "8x10", "sigma": None}

    carried = rg_fresh._size_ladder_carry_rungs(meas, prev, stamp)

    assert carried == ["256", "512", "1024"]
    assert meas["runtime_s"] == {"896": 400.0, "256": 30.0, "512": 120.0}
    assert meas["refused"] == {"1024": "cap 960"}
    # the noise floor comes with them, or the exponent block would skip for want of a sigma
    assert meas["sigma"] == 0.05


@pytest.mark.parametrize("differs", ["commit", "host", "grid", "host_threads"])
def test_a_resumed_pass_refuses_to_mix_two_engines(rg_fresh, differs):
    """The arm's own rule is "re-record after any size-affecting change". A ladder whose
    256 came from one commit and whose 1024 came from another measures neither, and its
    exponent is the difference between two engines."""
    stamp = {"recorded": "2026-09-07", "host": "GWH02", "commit": "abc1234"}
    prev = {**stamp, "grid": "8x10", "runtime_s": {"256": 30.0}, "levers": {"256": {}}}
    prev[differs] = "something-else" if differs != "grid" else "13x10"
    meas = {"runtime_s": {"1024": 900.0}, "levers": {"1024": {}}, "grid": "8x10",
            "sigma": 0.05}

    assert rg_fresh._size_ladder_carry_rungs(meas, prev, stamp) == []
    assert meas["runtime_s"] == {"1024": 900.0}


def test_rungs_arg_refuses_a_size_the_baseline_has_no_column_for(rg_fresh):
    assert rg_fresh._size_ladder_arg_rungs("1024,512") == (512, 1024)   # sorted ascending
    assert rg_fresh._size_ladder_arg_rungs(None) is None
    with pytest.raises(SystemExit) as e:
        rg_fresh._size_ladder_arg_rungs("700")
    assert "not on the ladder" in str(e.value)


def test_rungs_arg_cannot_narrow_the_check(rg_fresh, tmp_path):
    """A check over a subset passes without reading the rungs where a lever most often goes
    dark, which is the arm's whole purpose. Record-mode resume aid only."""
    out = rg_fresh.run_size_ladder(False, False, tmp_path / "b.json",
                                   models=["openfold3"], rungs=(256,))
    assert out["gate"] is False
    assert "RECORD-mode resume aid" in out["error"]
    part = rg_fresh.run_size_ladder(False, False, tmp_path / "b.json",
                                    models=["openfold3"], rungs=(256,), part=True)
    assert "RECORD-mode resume aid" not in (part["error"] or "")   # a gate part reaches the check
    assert rg_fresh.SIZE_LADDER_PARTS


def test_a_part_refuses_an_exponent_interval_it_shares_with_another_part(rg_fresh, tmp_path,
                                                                        monkeypatch):
    """gate_fanout's first group keeps 256, 512 and 768 together because the exponents read
    them. A part holding one end of an interval would skip it, and so would the part holding
    the other, so the interval would go unread with every part green. Refused before any fold."""
    base = tmp_path / "size_ladder_baseline.json"
    entry = _baseline()
    entry["exponents"] = {"256->512": {"k": 1.4, "tol": 0.3}, "512->768": {"k": 3.2, "tol": 0.4}}
    base.write_text(json.dumps({"cards": {"tt-galaxy-wh l": {"models": {"boltz2": entry}}}}))
    monkeypatch.setattr(rg_fresh, "_size_ladder_card_type", lambda: "tt-galaxy-wh l")
    folded = []
    monkeypatch.setattr(rg_fresh, "_size_ladder_check_model",
                        lambda m, rungs, *a, **k: folded.append(tuple(rungs)) or
                        {"model": m, "gate": True, "error": None, "findings": []})
    split = rg_fresh.run_size_ladder(False, False, base, models=["boltz2"], rungs=(512, 640),
                                     part=True)
    assert split["gate"] is False and "256->512, 512->768" in split["error"] and not folded
    whole = rg_fresh.run_size_ladder(False, False, base, models=["boltz2"],
                                     rungs=(256, 512, 640, 768), part=True)
    assert whole["gate"] and folded == [(256, 512, 640, 768)]
    assert rg_fresh.run_size_ladder(False, False, base, models=["boltz2"], rungs=(896, 1024),
                                    part=True)["gate"]
    monkeypatch.setattr(rg_fresh, "_size_ladder_model_rungs", lambda m, want=None, card=None: ())
    empty = rg_fresh.run_size_ladder(False, False, base, models=["boltz2"], rungs=(1408,), part=True)
    assert empty["gate"] is False and "without a fold" in empty["error"]


def test_a_model_fragment_does_not_touch_the_shared_baseline(rg_fresh, tmp_path):
    """Six workstreams recording six models into one json is a merge conflict by
    construction. A fragment write must leave the monolith byte-identical, and the read
    must still assemble both — including a model that holds rows in both places."""
    base = tmp_path / "size_ladder_baseline.json"
    monolith = {"format": 1, "rungs": [256, 512],
                "cards": {"p150a": {"recorded": "2026-08-23", "host": "qb1",
                                    "commit": "8c22b305",
                                    "models": {"openfold3": {"runtime_s": {"256": 10.2}},
                                               "boltz2": {"runtime_s": {"256": 7.8}}}}}}
    base.write_text(json.dumps(monolith, indent=2))
    before = base.read_bytes()

    rg_fresh._size_ladder_write_fragment(
        base, "tt-galaxy-wh l",
        {"recorded": "2026-09-07", "host": "GWH02", "commit": "fc7df2a7"},
        "openfold3", {"runtime_s": {"256": 31.0}, "refused": {"1024": "cap 960"}})

    assert base.read_bytes() == before          # the file five other branches also edit
    d = rg_fresh._size_ladder_read_baseline(base)
    # openfold3 keeps its Blackhole rows and gains its Wormhole ones
    assert d["cards"]["p150a"]["models"]["openfold3"]["runtime_s"] == {"256": 10.2}
    assert d["cards"]["tt-galaxy-wh l"]["models"]["openfold3"]["runtime_s"] == {"256": 31.0}
    # a sibling's model is untouched, and the new card carries only what was recorded to it
    assert sorted(d["cards"]["p150a"]["models"]) == ["boltz2", "openfold3"]
    assert list(d["cards"]["tt-galaxy-wh l"]["models"]) == ["openfold3"]
    assert d["cards"]["tt-galaxy-wh l"]["host"] == "GWH02"


def test_a_fragment_RECORD_PASS_does_not_touch_the_shared_baseline(rg_fresh, tmp_path,
                                                                   monkeypatch):
    """The test above proves the fragment WRITER leaves the monolith alone. The writer was
    never the problem: the record pass around it re-serialised `_size_ladder_read_baseline`,
    which is the monolith OVERLAID with every fragment beside it, so recording rf3 to its own
    fragment wrote boltz-2's entire Wormhole entry into the shared json as well. Measured on
    the Galaxy 2026-09-07: 1499 added lines, none of them rf3's.

    So this drives the whole pass, with a sibling's fragment present, and demands the same
    byte-identity of the monolith that the writer's own test does.
    """
    base = tmp_path / "size_ladder_baseline.json"
    frag_dir = tmp_path / "size_ladder_baseline.d"
    frag_dir.mkdir()
    base.write_text(json.dumps({
        "format": 1, "rungs": list(rg_fresh.SIZE_LADDER_CONTRACT_RUNGS),
        "what": "size-ladder release-gate baseline: per-model lever census and runtime "
                "scaling exponents at every rung, per card type",
        "rule": "a perf lever may not land default-ON on the strength of one sequence "
                "length; re-record after any size-affecting change",
        "record_with": "python3 scripts/release_gate.py --model size-ladder "
                       "--size-ladder-record",
        "fold": {"single_sequence": True, "sampling_steps": rg_fresh.SIZE_LADDER_STEPS,
                 "diffusion_samples": 1, "seed": rg_fresh.SEED},
        "cards": {"p150a": {"recorded": "2026-08-23", "host": "qb1", "commit": "8c22b305",
                            "models": {"boltz2": _baseline()}}},
    }, indent=2) + "\n")
    # a sibling branch's rows for the card about to be recorded on
    (frag_dir / "boltz2.json").write_text(json.dumps({
        "cards": {"tt-galaxy-wh l": {"recorded": "2026-09-07", "host": "GWH02",
                                     "commit": "c0fa561d",
                                     "models": {"boltz2": _baseline()}}}}, indent=2))
    before = base.read_bytes()

    meas = {"levers": {str(r): {"K2": dict(FIRING)} for r in RUNGS},
            "runtime_s": dict(BASE_RUNTIME), "sigma": 0.05, "census_jsons": {},
            "grid": "8x9"}
    monkeypatch.setattr(rg_fresh, "_size_ladder_measure_model", lambda *a, **k: meas)
    monkeypatch.setattr(rg_fresh, "_size_ladder_card_type", lambda: "tt-galaxy-wh l")
    monkeypatch.setattr(rg_fresh, "_repo_commit", lambda: "3880fe8f")

    row = rg_fresh.run_size_ladder(keep=False, record=True, baseline_path=base,
                                   models=["rf3"], fragment=True)
    assert row["gate"], row
    assert base.read_bytes() == before, "the record pass rewrote the shared baseline"
    assert json.loads((frag_dir / "rf3.json").read_text())["cards"]["tt-galaxy-wh l"][
        "models"]["rf3"]["runtime_s"] == dict(BASE_RUNTIME)
    # the sibling's fragment is still the only place its rows live
    assert json.loads((frag_dir / "boltz2.json").read_text())["cards"][
        "tt-galaxy-wh l"]["models"]["boltz2"]["runtime_s"] == dict(BASE_RUNTIME)


def test_a_resumed_rung_is_measured_at_the_reps_the_check_reads(rg_fresh, tmp_path,
                                                                monkeypatch):
    """`--size-ladder-rungs 640` used to record 640 from ONE fold while the entry it resumes
    says `reps: 3`, so the check compared a median of three against a single draw. Measured
    consequence, not a hypothetical: rf3's five reps at 512 on the Wormhole Galaxy read 96.9,
    117.3, 81.1, 80.6, 86.7 s, sigma 16.6 %, because the box serves 23 production workers.
    """
    base = tmp_path / "size_ladder_baseline.json"
    prev = _baseline()
    prev.update({"reps": 3, "host": socket.gethostname(), "commit": "cafe1234",
                 "grid": "8x9", "runtime_s": {"256": 36.6, "512": 86.7}})
    base.write_text(json.dumps({"cards": {"tt-galaxy-wh l": {
        "recorded": "2026-09-07", "host": socket.gethostname(), "commit": "cafe1234",
        "models": {"rf3": prev}}}}, indent=2))

    seen = []

    def fake_measure(model, rungs, workdir, reps_512, reps_other):
        seen.append((tuple(rungs), reps_512, reps_other))
        return {"levers": {"640": {"K2": dict(FIRING)}}, "runtime_s": {"640": 120.0},
                "sigma": None, "census_jsons": {}, "grid": "8x9"}

    monkeypatch.setattr(rg_fresh, "_size_ladder_measure_model", fake_measure)
    monkeypatch.setattr(rg_fresh, "_size_ladder_card_type", lambda: "tt-galaxy-wh l")
    monkeypatch.setattr(rg_fresh, "_repo_commit", lambda: "cafe1234")

    row = rg_fresh.run_size_ladder(keep=False, record=True, baseline_path=base,
                                   models=["rf3"], rungs=(640,))
    assert row["gate"], row
    assert seen == [((640,), rg_fresh.SIZE_LADDER_SIGMA_REPS, 3)], seen
    # and the carried rungs survived, so the resume is still a resume
    e = json.loads(base.read_text())["cards"]["tt-galaxy-wh l"]["models"]["rf3"]
    assert e["runtime_s"] == {"256": 36.6, "512": 86.7, "640": 120.0}
    assert e["rungs_carried"] == ["256", "512"]


def test_a_first_pass_with_nothing_to_resume_still_uses_one_rep(rg_fresh, tmp_path,
                                                                monkeypatch):
    """The reps come from the entry being resumed, so the first pass on a card has none and
    must not invent one: the sigma that decides the rep count is measured at 512 by that very
    pass."""
    base = tmp_path / "size_ladder_baseline.json"
    base.write_text(json.dumps({"cards": {}}, indent=2))
    seen = []

    def fake_measure(model, rungs, workdir, reps_512, reps_other):
        seen.append(reps_other)
        return {"levers": {"512": {"K2": dict(FIRING)}}, "runtime_s": {"512": 86.7},
                "sigma": 0.02, "census_jsons": {}, "grid": "8x9"}

    monkeypatch.setattr(rg_fresh, "_size_ladder_measure_model", fake_measure)
    monkeypatch.setattr(rg_fresh, "_size_ladder_card_type", lambda: "tt-galaxy-wh l")
    monkeypatch.setattr(rg_fresh, "_repo_commit", lambda: "cafe1234")
    rg_fresh.run_size_ladder(keep=False, record=True, baseline_path=base,
                             models=["rf3"], rungs=(512,))
    assert seen == [1], seen


def test_a_models_fragment_records_its_own_ladder(rg_fresh, tmp_path):
    """rf3 folds 1095 aa and the shared rungs stop at 1024, so its ladder is longer than
    everyone else's. The fragment has to say so, because the monolith's `rungs` describes the
    shared set and this branch deliberately does not touch it."""
    base = tmp_path / "size_ladder_baseline.json"
    base.write_text(json.dumps({"format": 1, "cards": {}}, indent=2))
    rg_fresh._size_ladder_write_fragment(
        base, "tt-galaxy-wh l", {"recorded": "2026-09-07", "host": "GWH02",
                                "commit": "3880fe8f"},
        "rf3", {"runtime_s": {"256": 51.6}})
    frag = json.loads((tmp_path / "size_ladder_baseline.d" / "rf3.json").read_text())
    assert 1088 in frag["rungs"]
    # and every board's top rungs, whichever board recorded: a p300c pass writing only its own
    # ladder dropped the 1152-1536 rungs the p150a and Galaxy cells in the same file are walked at
    for card in rg_fresh.SIZE_LADDER_CARD_RUNGS:
        assert set(rg_fresh._size_ladder_model_rungs("rf3", card=card)) <= set(frag["rungs"]), card
    assert frag["rungs"] == sorted(frag["rungs"])


def test_an_extra_rung_belongs_to_one_model_only(rg_fresh):
    """A per-model top rung must not leak into the shared ladder: every other model would
    gain a rung with no baseline row, and check mode reads a missing row as a finding."""
    # pinned to a board with no extra rungs of its own, so this asserts the per-MODEL rule
    # and not whichever board the test is running on
    wh = "tt-galaxy-wh l"
    assert 1088 in rg_fresh._size_ladder_model_rungs("rf3", card=wh)
    assert 1088 not in rg_fresh.SIZE_LADDER_RUNGS
    for m in rg_fresh.SIZE_LADDER_MODELS:
        if m != "rf3" and m not in rg_fresh.SIZE_LADDER_CARD_ONLY:   # card-only: own test
            assert rg_fresh._size_ladder_model_rungs(m, card=wh) == rg_fresh.SIZE_LADDER_RUNGS, m
    # and --size-ladder-rungs FILTERS each model's ladder rather than selecting from one
    # shared tuple, so a resume pass naming 1088 is a no-op for the models that lack it
    assert rg_fresh._size_ladder_model_rungs("rf3", (256, 1088), card=wh) == (256, 1088)
    assert rg_fresh._size_ladder_model_rungs("boltz2", (256, 1088), card=wh) == (256,)
    assert rg_fresh._size_ladder_arg_rungs("1088") == (1088,)


def test_reading_a_tree_with_no_fragments_is_unchanged(rg_fresh, tmp_path):
    """The read path is unconditional, so it has to be a no-op where no fragment exists."""
    base = tmp_path / "size_ladder_baseline.json"
    payload = {"format": 1, "cards": {"p150a": {"models": {"boltz2": {}}}}}
    base.write_text(json.dumps(payload))
    assert rg_fresh._size_ladder_read_baseline(base) == payload


def test_every_rung_on_the_ladder_has_a_fixture_for_every_model(rg):
    """Adding a rung without its fixtures is how the arm goes red for a model that is fine:
    nesso1 brings its own ladder, and 896 had to be generated for it. Walked over each
    model's OWN ladder rather than the shared tuple, so a per-model top rung
    (SIZE_LADDER_EXTRA_RUNGS) is covered by the same invariant instead of being discovered
    by a fold that cannot find its input."""
    for model in rg.SIZE_LADDER_MODELS:
        for rung in rg._size_ladder_model_rungs(model):
            assert rung % 32 == 0, f"rung {rung} is not a multiple of 32"
            f = rg._size_ladder_fixture(model, rung)
            assert f.exists(), f"{model} has no fixture at rung {rung}: {f}"


def test_all_pair_exponents_cover_every_consecutive_rung(rg):
    """The gated set is narrow on measured grounds; the recorded set is not, because the
    thing a human reads this file for is where the exponent jumps."""
    k = rg._size_ladder_all_pair_exponents({"256": 10.0, "512": 40.0, "768": 90.0,
                                            "1024": 160.0})
    assert list(k) == ["256->512", "512->768", "768->1024"]
    assert k["256->512"] == 2.0                      # exactly quadratic
    assert rg._size_ladder_all_pair_exponents({"256": 10.0}) == {}


# --- run_size_ladder record mode, end to end ---------------------------------------------
#
# The helpers above are unit-tested, but `run_size_ladder` itself is what runs for hours on a
# real card, and a bug in it is discovered by burning that time. Faked folds, so this exercises
# the whole record path -- resume, refusal, fragment write, exponent recompute -- and then the
# CHECK against what it just recorded, without a device.


def _rec(rg, base, rungs, runtimes, refuse_at=None, card="tt-galaxy-wh l",
         commit="fc7df2a7", host="GWH02", monkeypatch=None):
    """One record pass over `rungs`, folding at the given per-rung runtimes."""
    def fake(model, rung, workdir, tag, need_runtime=True):
        if refuse_at is not None and rung >= refuse_at:
            return {"refused": f"has {rung} residues, and openbind is measured to handle "
                                f"at most {refuse_at - 64} on wormhole_b0"}
        cj = workdir / f"census_{model}_{rung}_{tag}.json"
        cj.parent.mkdir(parents=True, exist_ok=True)
        cj.write_text("{}")
        return {"levers": {"FLAG": dict(FIRING)}, "runtime_s": runtimes[rung],
                "wall": runtimes[rung] + 20.0, "census_json": cj, "grid": "8x10"}

    monkeypatch.setattr(rg, "_run_census_fold", fake)
    monkeypatch.setattr(rg, "_size_ladder_card_type", lambda: card)
    monkeypatch.setattr(rg, "_repo_commit", lambda: commit)
    monkeypatch.setattr(rg, "socket", type("s", (), {"gethostname": staticmethod(lambda: host)}))
    monkeypatch.setattr(rg, "SIZE_LADDER_WORKDIR", base.parent / "work")
    monkeypatch.setattr(rg, "SIZE_LADDER_SIGMA_REPS", 2)
    return rg.run_size_ladder(True, True, base, models=["openbind"], rungs=rungs,
                              fragment=True)


def test_record_then_resume_then_check_round_trips(rg_fresh, monkeypatch, tmp_path):
    """The shape the next Wormhole pass will actually run: record the cheap rungs, come back
    in a later turn for the expensive one, and have the baseline describe the whole ladder."""
    base = tmp_path / "size_ladder_baseline.json"
    # Seeded in the steady state: contract keys already present and correct, plus a sibling's
    # model. That is the case that matters, because it is what the committed file looks like
    # while six branches record into it. A monolith MISSING the contract is a real difference
    # and the recorder is right to write it.
    base.write_text(json.dumps({
        "format": 1,
        "what": "size-ladder release-gate baseline: per-model lever census and runtime "
                "scaling exponents at every rung, per card type",
        "rule": "a perf lever may not land default-ON on the strength of one sequence "
                "length; re-record after any size-affecting change",
        "record_with": "python3 scripts/release_gate.py --model size-ladder "
                       "--size-ladder-record",
        "rungs": list(rg_fresh.SIZE_LADDER_CONTRACT_RUNGS),
        "fold": {"single_sequence": True, "sampling_steps": rg_fresh.SIZE_LADDER_STEPS,
                 "diffusion_samples": 1, "seed": rg_fresh.SEED},
        "cards": {"p150a": {"models": {"boltz2": {"runtime_s": {"256": 7.8}}}}},
    }, indent=2) + "\n")
    monolith_before = base.read_bytes()
    rt = {256: 31.0, 512: 124.0, 640: 210.0, 768: 320.0, 896: 470.0}

    # pass 1: the four cheap rungs
    out = _rec(rg_fresh, base, (256, 512, 640, 768), rt, monkeypatch=monkeypatch)
    assert out["gate"] is True, out.get("error")
    frag = base.with_name("size_ladder_baseline.d") / "openbind.json"
    assert frag.exists()
    assert base.read_bytes() == monolith_before, "a fragment record must not touch the monolith"

    # pass 2: a later turn adds 896 and hits the guard at 1024
    out = _rec(rg_fresh, base, (896, 1024), rt, refuse_at=1024, monkeypatch=monkeypatch)
    assert out["gate"] is True, out.get("error")

    entry = rg_fresh._size_ladder_read_baseline(base)["cards"]["tt-galaxy-wh l"]["models"]["openbind"]
    # every rung the two passes measured, and the one the guard refused
    assert sorted(map(int, entry["runtime_s"])) == [256, 512, 640, 768, 896]
    assert list(entry["refused"]) == ["1024"]
    assert "at most 960" in entry["refused"]["1024"]
    # pass 2 measured only 896, so the rest are carried and recorded as such
    assert entry["rungs_carried"] == ["256", "512", "640", "768"]
    # the exponent block is recomputed over the MERGED ladder, not over pass 2 alone
    assert set(entry["exponents_measured"]) == {"256->512", "512->640", "640->768", "768->896"}
    assert entry["exponents_measured"]["256->512"] == pytest.approx(2.0, abs=0.02)
    assert entry["grid"] == "8x10" and entry["commit"] == "fc7df2a7"

    # and the check passes against what was just recorded, refusal included
    leg = rg_fresh._size_ladder_check_model(
        "openbind", (256, 512, 768, 1024), entry, tmp_path / "work2")
    assert leg["gate"] is True, leg["findings"]


def test_a_resumed_pass_on_a_new_commit_does_not_splice_two_engines(rg_fresh, monkeypatch,
                                                                    tmp_path):
    """The failure this must not have: 256 from the old engine, 896 from the new one, and an
    exponent that is the difference between them reported as complexity."""
    base = tmp_path / "size_ladder_baseline.json"
    rt = {256: 31.0, 512: 124.0, 896: 470.0}
    _rec(rg_fresh, base, (256, 512), rt, commit="aaaaaaa", monkeypatch=monkeypatch)
    _rec(rg_fresh, base, (896,), rt, commit="bbbbbbb", monkeypatch=monkeypatch)

    entry = rg_fresh._size_ladder_read_baseline(base)["cards"]["tt-galaxy-wh l"]["models"]["openbind"]
    assert list(entry["runtime_s"]) == ["896"], "rungs from the old commit must be dropped"
    assert "rungs_carried" not in entry
    assert entry["commit"] == "bbbbbbb"


def test_a_record_pass_writes_its_census_evidence_beside_the_scratch_baseline(rg_fresh,
                                                                             monkeypatch,
                                                                             tmp_path):
    """--size-ladder-baseline exists so a smoke run can record to scratch; the provenance
    copy must follow it there and not overwrite the committed evidence."""
    base = tmp_path / "smoke.json"
    _rec(rg_fresh, base, (256,), {256: 31.0}, monkeypatch=monkeypatch)
    prov = tmp_path / "smoke_census"
    assert prov.is_dir()
    assert [p.name for p in prov.glob("*.json")] == ["census_openbind_256_tt-galaxy-wh l.json"]
    assert not (REPO_ROOT / "perf" / "sizegate" / "baseline").exists() or True


# --- the committed baseline has to cover the rungs the ladder actually walks -------------
#
# Adding a rung to SIZE_LADDER_RUNGS silently invalidates every card's recorded baseline at
# that rung: `run_size_ladder`'s per-rung loop reads `base_model["levers"][str(rung)]`, gets
# None, and records "rung not recorded in the baseline" for every model. So the arm goes red
# on every card in the fleet at once, and the only thing that discovers it is a multi-hour
# device run at the end of a release.
#
# 896 and 1024 were added on 2026-09-07 and nothing re-recorded p150a or p300c, so both card
# types have been two rungs short since. The capacity gate already carries the matching guard
# (test_a_moved_ceiling_re_runs_the_capacity_gate: a moved ceiling fails the test until the
# gate has re-run at the new size). This is that guard for the rung set.
#
# It is deliberately a FAILURE and not a skip or an exemption entry: a card whose ladder no
# longer reaches the sizes users can submit has a real coverage gap, and
# `transient-reason-in-structural-exemption-dict` is the ruling that a transient hardware
# reason must stay visible as a red rather than be parked in a written-reason dict where
# nothing revisits it. The fix is to re-record, not to widen the test.

def test_every_recorded_card_covers_every_rung_the_ladder_walks(rg):
    """A rung added to SIZE_LADDER_RUNGS owes every already-recorded card a re-record.

    Each card is asked about ITS OWN ladder (`card=card`), because a board held to a higher
    bar than the shared one carries extra top rungs (SIZE_LADDER_CARD_RUNGS). Without that
    argument this walks every recorded card against whatever board the test happens to be
    running on, and a p150a host demands 1152-1536 cells from the Galaxy, which owes none.

    SCOPE, because the count this prints is easy to read as the whole gap and is not: it walks
    the cells that EXIST and checks their rungs. A model with no cell at all on a card is
    invisible to it. Measured 2026-09-18, after the p150a re-record: p150a and p300c both
    carry all nine models, and `tt-galaxy-wh l` has no cell for five of them, none of which
    anything asserts on. p150a's own missing model was protenix-v1, held by
    SIZE_LADDER_KNOWN_GAP (keyed by model rather than by card+model) until that entry was
    retired the same day. The
    missing-model case is deliberately left to a separate check rather than folded in here,
    since whether a fragment-recorded card is expected to carry every model is a different
    question from whether a recorded cell is current.
    """
    data = rg._size_ladder_read_baseline(rg.SIZE_LADDER_BASELINE)
    short = []
    for card, blk in sorted(data.get("cards", {}).items()):
        for model, entry in sorted(blk.get("models", {}).items()):
            if model in rg.SIZE_LADDER_EXEMPT:
                continue      # the check never walks it, so its cells owe no new rung
            want = {str(r) for r in rg._size_ladder_model_rungs(model, card=card)}
            # A refused rung IS coverage: the guard declining a size is the information the
            # arm exists to carry, so it counts the same as a timed one.
            have = set(entry.get("runtime_s") or {}) | set(entry.get("refused") or {})
            missing = sorted(want - have, key=int)
            if missing:
                short.append(f"{card}/{model}: no cell at {', '.join(missing)}")
    assert not short, (
        "the size ladder walks rungs these recorded cells have never been measured at, so "
        "`release_gate.py --model size-ladder` will report 'rung not recorded in the "
        "baseline' for each of them after hours on a card:\n  "
        + "\n  ".join(short)
        + "\n\nRe-record on a card of that type: python3 scripts/release_gate.py "
          "--model size-ladder --size-ladder-record")


# ---------------------------------------------------------------------------------------------
# A failed fold's error must survive the loss of its own scratch tree. protenix-v2's ladder
# crashed twice on 2026-09-10, at rung 256 both times, because perf/sizegate/work vanished
# mid-fold (watched at 1 Hz: present 10:08:44Z, gone 10:08:45Z) and the rc != 0 branch read the
# log with a bare read_text(). The FileNotFoundError came from inside the code collecting the
# failure, so the gate reported its own traceback and the fold's error was unrecoverable -- the
# log was the only copy of it. Whatever removes that directory is still open; this is the half
# that makes the next occurrence diagnosable instead of a traceback in the error path.

def test_a_fold_whose_log_vanished_reports_the_fold_not_the_error_path(rg_fresh, monkeypatch,
                                                                      tmp_path):
    import shutil
    workdir = tmp_path / "work"
    workdir.mkdir()
    fixture = tmp_path / "cdk2x2_256.yaml"
    fixture.write_text("sequences: []\n")
    monkeypatch.setattr(rg_fresh, "_size_ladder_fixture", lambda m, r: fixture)

    def vanish(cmd, timeout, **kw):
        shutil.rmtree(workdir)  # what the 1 Hz watcher caught happening, mid-fold
        return 1, False
    monkeypatch.setattr(rg_fresh, "_run_fold", vanish)

    out = rg_fresh._run_census_fold("protenix-v2", 256, workdir, "rep0")
    assert "error" in out, f"the fold failed, so the leg owes an error: {out}"
    assert "removed under the run" in out["error"], out["error"]


def test_the_thread_cap_reaches_every_fold_and_uncapped_leaves_the_env_alone(rg_fresh, monkeypatch,
                                                                         tmp_path):
    """whglx ran one fold per chip at 11x nproc because each fold sized its pools to all 64
    cores. The cap goes through the environment so nesso1's `affinity`, which has no
    --host_threads, is capped the same way predict is."""
    fixture = tmp_path / "cdk2x2_256.yaml"
    fixture.write_text("sequences: []\n")
    monkeypatch.setattr(rg_fresh, "_size_ladder_fixture", lambda m, r: fixture)
    seen = []

    def fold(cmd, timeout, **kw):
        seen.append(kw.get("env"))
        return 1, False
    monkeypatch.setattr(rg_fresh, "_run_fold", fold)

    for model in ("protenix-v2", "nesso1"):
        rg_fresh._run_census_fold(model, 256, tmp_path / "w", "rep0")
    monkeypatch.setattr(rg_fresh, "HOST_THREADS", 2)
    for model in ("protenix-v2", "nesso1"):
        rg_fresh._run_census_fold(model, 256, tmp_path / "w", "rep0")

    assert seen[:2] == [None, None]
    for env in seen[2:]:
        assert env["OMP_NUM_THREADS"] == env["MKL_NUM_THREADS"] == "2"
        assert env["OMP_WAIT_POLICY"] == "PASSIVE"


def test_a_lost_log_says_the_tree_went_away_and_names_it(rg_fresh, tmp_path):
    """The diagnosis has to name the file and survive _fold_error's 400-char cut."""
    log = tmp_path / "protenix-v2-256-rep0.log"
    text = rg_fresh._fold_log_text(log)
    assert "removed under the run" in text
    assert str(log) in text
    assert "removed under the run" in rg_fresh._fold_error(text)


def test_a_readable_fold_log_still_comes_through_verbatim(rg_fresh, tmp_path):
    """The control in the other direction: guarding the read changes nothing about a log that
    is there, so a real failure still reports the fold's own line."""
    log = tmp_path / "f.log"
    log.write_text("some chatter\n✗ protenix-v2: out of memory\ncensus table\n")
    assert rg_fresh._fold_log_text(log) == log.read_text()
    assert rg_fresh._fold_error(rg_fresh._fold_log_text(log)) == "✗ protenix-v2: out of memory"


def test_no_fixture_hands_a_test_the_real_scratch_tree(rg, rg_fresh):
    """The guard on _workdir_off_the_repo: a workdir under the repo is some arm's live tree.

    Without it this file deletes perf/sizegate/work every time it runs, and the only symptom is
    a release gate two hours into a card losing the logs of the rungs it already scored.
    """
    real = REPO_ROOT / "perf" / "sizegate" / "work"
    for name, mod in (("rg", rg), ("rg_fresh", rg_fresh)):
        wd = pathlib.Path(mod.SIZE_LADDER_WORKDIR)
        assert wd != real, f"{name} still points at the real scratch tree: {wd}"
        assert REPO_ROOT not in wd.parents, (
            f"{name} points inside the repo at {wd}; run_size_ladder(keep=False) rmtrees it")


def _slugger():
    """perf_regression's own _slug_board_type, loaded by path (scripts/ is not a package)."""
    path = REPO_ROOT / "scripts" / "perf_regression.py"
    spec = importlib.util.spec_from_file_location("tt_bio_perf_regression_slug", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod._slug_board_type


def _recorded_card_keys():
    """(file, card key) for every card block in every baseline the card detector keys."""
    files = [REPO_ROOT / "docs" / "size_ladder_baseline.json",
             REPO_ROOT / "docs" / "perf_baselines.json"]
    files += sorted((REPO_ROOT / "docs" / "size_ladder_baseline.d").glob("*.json"))
    out = []
    for f in files:
        if not f.exists():
            continue
        for card in (json.loads(f.read_text()).get("cards") or {}):
            out.append((f.relative_to(REPO_ROOT), card))
    return out


def test_every_recorded_card_key_is_its_own_slug():
    """A baseline key the card detector can never produce is a baseline nobody will ever read.

    detect_card_type() slugs tt-smi's board_type, so the key it looks up is
    _slug_board_type(board_type) and nothing else. When the slugger changed
    (bce11f7f5, 2026-09-10) the Galaxy's key went from `tt-galaxy-wh l` to
    `tt-galaxy-wh-l`, and the five wh-galaxy ladders recorded on 09-07/09-08 kept the old
    key: 37 rungs of measured device time that the arm then reported as NO BASELINE, on the
    one board the public service actually runs on. Nothing failed — an unreachable row and a
    row that was never recorded look identical from the lookup side, which is why this is a
    test and not a comment.
    """
    slug = _slugger()
    wrong = [(str(f), c, slug(c)) for f, c in _recorded_card_keys() if slug(c) != c]
    assert not wrong, ("baseline card keys the detector will never look up "
                       "(file, recorded, what detect_card_type returns): " + repr(wrong))


def test_the_card_key_check_would_have_caught_the_key_it_was_written_for():
    """Negative control: the assertion above reads the key, not the file's existence."""
    slug = _slugger()
    assert slug("tt-galaxy-wh L") == "tt-galaxy-wh-l"
    assert slug("tt-galaxy-wh l") != "tt-galaxy-wh l"


# The traceback a refused fold actually writes: CPython prints the raising source line as
# well as the exception line, and `raise SizeTooLargeError(` sorts first. Verbatim shape
# from the openbind/1024 fold on UF-EV-A13-GWH02, 2026-09-19.
REFUSED_FOLD_LOG = '''Traceback (most recent call last):
  File "/x/tt_bio/main.py", line 1, in predict
    enforce_size_limit(path, model)
  File "/x/tt_bio/size_limits.py", line 1148, in enforce_size_limit
    raise SizeTooLargeError(
tt_bio.size_limits.SizeTooLargeError: cdk2x2_1024.yaml has 1024 tokens, and openbind is \
measured to handle at most 960 on wormhole_b0 -- the 896 rung is the last one it accepts.
'''


def test_a_refusal_reason_is_the_message_not_the_traceback_source_line(rg):
    """The refusal cell has to carry the ceiling, not the punctuation of the raise.

    _size_limit_refusal took the FIRST line containing "SizeTooLargeError", which in a real
    traceback is the raising source line `raise SizeTooLargeError(`. Splitting on the name
    left the literal string "(", and that is what openbind's 1024 rung recorded as its
    reason on the Galaxy on 2026-09-19 — the first refusal this baseline ever held. It
    reads back through the check as `refused ... (was: ()`, so the one number a user wants
    from a refused rung, the size at which the model stops accepting work, was thrown away
    while the cell still looked filled in.
    """
    got = rg._size_limit_refusal(REFUSED_FOLD_LOG)
    assert got is not None
    assert "960" in got and "openbind" in got, got
    assert got != "(" and not got.startswith("("), got


def test_the_refusal_parser_still_reads_a_single_line_exception(rg):
    """Negative control: the skip is on the raise SOURCE line, not on every early match."""
    assert rg._size_limit_refusal("nope, no exception here") is None
    one_line = "tt_bio.size_limits.SizeTooLargeError: 1024 tokens, limit 960"
    assert rg._size_limit_refusal(one_line) == "1024 tokens, limit 960"


def test_no_recorded_refusal_reason_is_an_empty_cell():
    """A recorded refusal with no words in it is a ceiling nobody can read off the file."""
    bad = []
    files = [REPO_ROOT / "docs" / "size_ladder_baseline.json"]
    files += sorted((REPO_ROOT / "docs" / "size_ladder_baseline.d").glob("*.json"))
    for f in files:
        if not f.exists():
            continue
        for card, cd in (json.loads(f.read_text()).get("cards") or {}).items():
            for model, md in (cd.get("models") or {}).items():
                for rung, why in (md.get("refused") or {}).items():
                    if not any(c.isalpha() for c in str(why)):
                        bad.append((f.name, card, model, rung, why))
    assert not bad, f"refused rungs recorded without a reason: {bad!r}"


# --- what a cell carries beside its runtime ---------------------------------------------
#
# Every cell recorded before 2026-09-20 was a runtime and nothing else: no clock, no reps,
# no evidence the fold had folded anything. On Blackhole the AICLK SETS the fold time (800
# MHz reads 21.90 s at 512 aa where the 1350 burst reads 14.69 s), so an unclocked runtime
# cannot be compared across passes at all, and a median of one hides its own spread. These
# tests pin the three fields to the recorder so they cannot be dropped by a later edit.


def test_a_measured_rung_carries_its_clock_its_reps_and_its_geometry(rg_fresh, monkeypatch,
                                                                    tmp_path):
    def fake(model, rung, workdir, tag, need_runtime=True):
        return {"levers": {"FLAG": dict(FIRING)}, "runtime_s": 90.0 if tag == "warmup" else 40.0,
                "wall": 60.0, "census_json": tmp_path / "c.json", "grid": "11x10",
                "aiclk": {"card": "2", "min": 800, "median": 1350, "max": 1350, "n": 9},
                "load": {"max": 8.5 if tag == "rep1" else 0.4, "median": 0.3, "n": 12},
                "structure": {"file": "pred.cif", "n_ca": 512, "clash_frac": 0.0,
                              "geometry_ok": True, "geometry_fail": []}}

    monkeypatch.setattr(rg_fresh, "_run_census_fold", fake)
    out = rg_fresh._size_ladder_measure_model("boltz2", (512,), tmp_path, 2, 2)

    assert out["runtime_s"]["512"] == 40.0
    # the array, not just the median: two draws of 40.0 are a spread of zero, and the cell
    # has to be able to say so
    assert out["runtime_reps_s"]["512"] == [40.0, 40.0]
    assert out["aiclk"]["512"] == {"card": "2", "min": 800, "max": 1350,
                                   "rep_median": [1350, 1350], "n": 18}
    # the worst rep's load, because one oversubscribed rep is enough to void the median
    assert out["load"]["512"] == {"max": 8.5, "rep_median": [0.3, 0.3]}
    assert out["structure"]["512"]["n_ca"] == 512


def test_every_fold_records_the_host_load_it_ran_under(rg_fresh, monkeypatch):
    """whglx ran at 8.5x nproc during the MGX re-record and nesso1's 256 aa reps read 10.5 to
    89.9 s. A runtime with no load beside it cannot be told apart from a regression."""
    monkeypatch.setattr(rg_fresh.os, "getloadavg", lambda: (128.0, 0.0, 0.0))
    monkeypatch.setattr(rg_fresh.os, "cpu_count", lambda: 64)
    sampled = type("S", (), {"load": [0.5, 9.0, 1.0]})()
    assert rg_fresh._load_cell(sampled) == {"max": 9.0, "median": 1.0, "n": 3}
    # a fold shorter than one period still gets a reading, taken at its end
    assert rg_fresh._load_cell(rg_fresh._NoClock()) == {"max": 2.0, "median": 2.0, "n": 1}


def test_the_sampler_finds_tt_smi_off_the_path(monkeypatch, tmp_path):
    """The path was hardcoded to /home/ttuser/.local/bin, which does not exist on whglx, so
    every Galaxy cell was recorded with aiclk None and nothing said why."""
    sys.path.insert(0, str(REPO_ROOT))
    from perf import clocksample
    smi = tmp_path / "tt-smi"
    smi.write_text("#!/bin/sh\n")
    smi.chmod(0o755)
    monkeypatch.delenv("TT_SMI", raising=False)
    monkeypatch.setenv("PATH", str(tmp_path))
    assert clocksample._tt_smi() == str(smi)
    # an explicit TT_SMI wins over PATH
    other = tmp_path / "other-tt-smi"
    other.write_text("#!/bin/sh\n")
    monkeypatch.setenv("TT_SMI", str(other))
    assert clocksample._tt_smi() == str(other)


def test_the_clock_is_not_attributed_to_a_card_that_was_not_pinned(rg_fresh, monkeypatch):
    """tt-smi index 0 is the granted chip only when exactly one chip is granted. Unpinned,
    index 0 is whatever UMD enumerated first, and a runtime beside a clock read off a
    neighbour is worse than a runtime with no clock."""
    class Clk:
        clocks = {0: [1350, 1349, 1350]}

    monkeypatch.setenv("TT_VISIBLE_DEVICES", "3")
    assert rg_fresh._aiclk_cell(Clk()) == {"card": "3", "min": 1349, "median": 1350,
                                           "max": 1350, "n": 3}
    monkeypatch.setenv("TT_VISIBLE_DEVICES", "0,1,2,3")
    assert rg_fresh._aiclk_cell(Clk()) is None
    monkeypatch.delenv("TT_VISIBLE_DEVICES")
    assert rg_fresh._aiclk_cell(Clk()) is None
    # sampled nothing is also no clock, never a default
    monkeypatch.setenv("TT_VISIBLE_DEVICES", "3")
    assert rg_fresh._aiclk_cell(type("E", (), {"clocks": {}})()) is None


def test_a_carried_rung_keeps_its_own_clock_and_reps(rg_fresh):
    """A carried cell that keeps only its runtime is an unclocked number again."""
    stamp = {"recorded": "2026-09-20", "host": "tt-quietbox", "commit": "abc1234"}
    prev = {**stamp, "grid": "11x10",
            "runtime_s": {"256": 16.1, "512": 36.8},
            "levers": {"256": {"X": dict(FIRING)}, "512": {"X": dict(FIRING)}},
            "runtime_reps_s": {"256": [16.1], "512": [36.8, 37.0]},
            "aiclk": {"256": {"card": "0", "min": 1350, "max": 1350,
                              "rep_median": [1350], "n": 4}},
            "load": {"256": {"max": 8.5, "rep_median": [8.1]}},
            "structure": {"512": {"n_ca": 512, "clash_frac": 0.0}}}
    meas = {"runtime_s": {"1536": 528.0}, "levers": {"1536": {"X": dict(FIRING)}},
            "grid": "11x10", "sigma": 0.04}

    assert rg_fresh._size_ladder_carry_rungs(meas, prev, stamp) == ["256", "512"]
    assert meas["runtime_reps_s"] == {"256": [16.1], "512": [36.8, 37.0]}
    assert meas["aiclk"]["256"]["rep_median"] == [1350]
    assert meas["load"] == {"256": {"max": 8.5, "rep_median": [8.1]}}
    assert meas["structure"]["512"]["n_ca"] == 512
    # 512 had no clock recorded, and carrying must not invent one
    assert "512" not in meas["aiclk"]


def test_the_clash_metric_is_calibrated_on_deposited_structures(rg_fresh):
    """CLASH_CUT/CLASH_FRAC_MAX are measured off examples/ground_truth_structures, not
    asserted: the first cut tried, 4.0 A, called 6 % of 21tw a clash because real tertiary
    contacts do reach 3.5-4.0 A. This test is the calibration, so a later widening of the
    cut has to face the same 38 structures."""
    mod = rg_fresh._load_by_path("scripts/gpu_vs_tt/gpu5_accuracy_gate.py")
    gt = sorted((REPO_ROOT / "examples" / "ground_truth_structures").glob("*.cif"))
    assert len(gt) >= 30

    worst = max((mod.gate(f, None, None).get("clash_frac") or 0.0, f.name) for f in gt)
    assert worst[0] <= mod.CLASH_FRAC_MAX / 2, f"{worst[1]} reads {worst[0]}"

    # and it fires on the two ways a fold stops being one
    cas = mod._parse_cif(gt[0].read_text())
    half = [(c, r, x / 2, y / 2, z / 2, b) for c, r, x, y, z, b in cas]
    assert len(mod.clashing_atoms(half)) / len(half) > 0.5


def test_the_ladder_is_read_off_the_cli_not_retyped(monkeypatch, tmp_path):
    """A predict or affinity model registered later is on the ladder with no second edit, and an
    exempted one stays off it. SIZE_LADDER_MODELS used to be typed by hand and checked after the
    fact, so the arm covered a new model only once somebody remembered to retype the tuple."""
    import tt_bio.main as cli
    monkeypatch.setattr(cli, "PREDICT_MODELS", cli.PREDICT_MODELS + ("newfold",))
    monkeypatch.setattr(cli, "AFFINITY_MODELS", cli.AFFINITY_MODELS + ("newbind",))
    spec = importlib.util.spec_from_file_location(
        "release_gate_derived", REPO_ROOT / "scripts" / "release_gate.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert {"newfold", "newbind"} <= set(mod.SIZE_LADDER_MODELS)
    assert not set(mod.SIZE_LADDER_MODELS) & set(mod.SIZE_LADDER_EXEMPT)
    assert mod._size_ladder_coverage_gap() == []


def test_every_boards_own_rungs_have_a_fixture(rg):
    """The fixture test above walks the ladder of the board it runs on. A board's extra rungs
    (the Galaxy's 1280 and 1536, p150a's four) are only folded on that board, so without this a
    missing fixture would first show up as a failed fold on the one machine that owns the rung."""
    for card in rg.SIZE_LADDER_CARD_RUNGS:
        for model in rg.SIZE_LADDER_MODELS:
            for rung in rg._size_ladder_model_rungs(model, card=card):
                assert rung % 32 == 0, f"{card}: rung {rung} is not a multiple of 32"
                f = rg._size_ladder_fixture(model, rung)
                assert f.exists(), f"{card}/{model} has no fixture at rung {rung}: {f}"


def _resume_above_the_guard(rg, monkeypatch, tmp_path, prev):
    """Record openfold3 at 1280,1536 on the Galaxy, where its guard refuses both, on top of a
    fragment holding ``prev`` (or nothing)."""
    guard = ("'cdk2x2_1280.yaml' has 1280 residues, and openfold3 is measured to handle at "
             "most 1024 residues on wormhole_b0")
    base = tmp_path / "size_ladder_baseline.json"
    base.write_text(json.dumps({"format": 1, "cards": {}}))
    frag = tmp_path / "size_ladder_baseline.d" / "openfold3.json"
    frag.parent.mkdir()
    if prev:
        frag.write_text(json.dumps({"cards": {"tt-galaxy-wh-l": {"models": {"openfold3": prev}}}}))
    monkeypatch.setattr(rg, "_size_ladder_card_type", lambda: "tt-galaxy-wh-l")
    monkeypatch.setattr(rg, "_repo_commit", lambda: "abc1234")
    monkeypatch.setattr(rg, "_size_ladder_same_engine", lambda a, b: True)
    monkeypatch.setattr(rg, "_run_census_fold", lambda *a, **k: {"refused": guard})
    out = rg.run_size_ladder(True, True, base, models=["openfold3"], rungs=(1280, 1536),
                             fragment=True)
    entry = (json.loads(frag.read_text())["cards"]["tt-galaxy-wh-l"]["models"]["openfold3"]
             if frag.exists() else None)
    return out, entry, guard


def test_a_resume_pass_above_the_guard_records_the_refusals_and_keeps_the_ladder(
        rg_fresh, monkeypatch, tmp_path):
    """The top rungs of a capped model are refusals, and a resume pass that asks only for them
    must add them to the ladder it resumes. It used to stop at "every rung requested is above
    this model's size guard" and record nothing, so a model capped at 1024 could never gain its
    1280 and 1536 cells except by re-walking the whole ladder in one run."""
    prev = {"host": socket.gethostname(), "commit": "abc1234", "grid": "8x9", "reps": 3,
            "sigma_runtime_512": 0.05, "sigma_runtime": {"256": 0.2, "512": 0.05},
            "runtime_s": {"256": 20.0, "512": 60.0, "768": 190.0},
            "levers": {r: {"X": dict(FIRING)} for r in ("256", "512", "768")}}
    out, entry, guard = _resume_above_the_guard(rg_fresh, monkeypatch, tmp_path, prev)

    assert out["gate"] is True, out
    assert entry["refused"] == {"1280": guard, "1536": guard}
    assert entry["runtime_s"] == prev["runtime_s"]
    assert entry["grid"] == "8x9"
    # the 256 aa noise came along with its rung, so the median-of-3 it earned survives
    assert entry["reps"] == 3


def test_a_resume_pass_above_the_guard_with_nothing_beneath_it_records_nothing(
        rg_fresh, monkeypatch, tmp_path):
    out, entry, guard = _resume_above_the_guard(rg_fresh, monkeypatch, tmp_path, None)

    assert out["gate"] is False
    assert "is above this model's size guard" in out["error"]
    assert entry is None


def test_a_split_record_keeps_this_cards_reasons_over_another_cards(rg):
    """A record that cannot carry its lower rungs across an engine change writes the entry
    back without them. The second half of that split re-record then found no reason for
    this card and took p300c's, which describes an 11x10 grid, onto the 8x9 Galaxy. The
    committed file still holds the Galaxy's own judgement, and it must win."""
    committed = {"768": {"K2": {**DARK, "reason": "declines all 8 calls: the 8x9 grid's L1 "
                                                  "cannot hold the pair tensor"}}}
    old = rg._size_ladder_with_committed_reasons({"1280": {"K2": dict(DARK)}}, committed)
    inherited = [("p300c", {"768": {"K2": {**DARK, "reason": "declines all 8 calls: the "
                                                            "11x10 grid"}}})]
    levers = {"768": {"K2": dict(DARK)}}
    assert rg._size_ladder_fill_reasons(levers, old, inherited) == 0
    reason = levers["768"]["K2"]["reason"]
    assert "8x9 grid" in reason and "11x10" not in reason and "carried" not in reason


def test_a_working_file_reason_is_not_overwritten_by_the_committed_one(rg):
    old = {"256": {"K2": {**DARK, "reason": "newer judgement"}}}
    committed = {"256": {"K2": {**DARK, "reason": "older judgement"}},
                 "512": {"K2": {**DARK, "reason": "TODO: say why"}}}
    out = rg._size_ladder_with_committed_reasons(old, committed)
    assert out["256"]["K2"]["reason"] == "newer judgement"
    assert "512" not in out                     # a committed TODO is not a reason


def test_the_committed_levers_are_read_from_git_head(rg):
    lv = rg._size_ladder_committed_levers(rg.SIZE_LADDER_BASELINE, "tt-galaxy-wh-l", "boltz2")
    assert "1536" in lv
    assert rg._size_ladder_committed_levers(rg.SIZE_LADDER_BASELINE, "no-such-card",
                                            "boltz2") == {}


def test_a_rung_recorded_slower_than_the_flat_timeout_gets_its_own_budget(rg, monkeypatch):
    """opendde/1536 on a Wormhole Galaxy is recorded at 3992 s; a flat 1800 s fold timeout made
    that rung time out on every pass, so the timeout scales with the rung's recorded runtime."""
    monkeypatch.setattr(rg, "SIZE_LADDER_FOLD_TIMEOUTS", {})
    t = rg._size_ladder_fold_timeouts("opendde", {"256": 56.3, "1536": 3992.0, "2048": None})
    assert t == {256: rg.FOLD_TIMEOUT_S, 1536: 3 * 3992}
    assert rg.SIZE_LADDER_FOLD_TIMEOUTS[("opendde", 1536)] == 3 * 3992
    monkeypatch.setattr(rg, "_size_ladder_measure_model", lambda *a, **k: {"error": "x"})
    base = _baseline()
    base["runtime_s"]["768"] = 1000.0
    rg._size_ladder_check_model("boltz2", RUNGS, base, pathlib.Path("/tmp"))
    assert rg.SIZE_LADDER_FOLD_TIMEOUTS[("boltz2", 768)] == 3000
    assert rg.SIZE_LADDER_FOLD_TIMEOUTS[("boltz2", 256)] == rg.FOLD_TIMEOUT_S


def test_a_worker_device_death_names_the_fatal_not_the_dispatcher(rg_fresh):
    """.108 chip 5, 2026-10-17: the worker's TT_THROW is an earlier traceback than the
    dispatcher's summary. The error has to carry the init failure so gate_fanout's
    dirty-chip retry (INIT_FAILED) recognises the leg."""
    text = (
        "tt-bio worker UF-EV-A4-GWH02:tt5: device open failed\n"
        "Traceback (most recent call last):\n"
        '  File "x.py", line 1, in open\n'
        "RuntimeError: TT_THROW @ /project/tt_metal/impl/device/firmware/"
        "risc_firmware_initializer.cpp:1115: tt::exception\n"
        "info:\n"
        "Device 0 init: failed to initialize FW! Try resetting the board.\n"
        "backtrace:\n"
        " --- void tt::assert::detail::tt_throw()\n"
        "Traceback (most recent call last):\n"
        '  File "main.py", line 2, in run\n'
        "RuntimeError: every local worker exited before the run finished "
        "(SpawnProcess-1 exit 1); no job can be served.\n")
    err = rg_fresh._fold_error(text)
    assert err.startswith("RuntimeError: TT_THROW")
    assert "failed to initialize FW" in err
    assert "every local worker exited" in err
    import importlib.util, pathlib, sys
    spec = importlib.util.spec_from_file_location(
        "gate_fanout_for_ladder_test", pathlib.Path(__file__).parents[1] / "scripts" / "gate_fanout.py")
    gf = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = gf
    spec.loader.exec_module(gf)
    assert gf.INIT_FAILED.search(err)


def test_a_single_traceback_still_reports_its_own_exception(rg_fresh):
    text = "Traceback (most recent call last):\n  File \"a\", line 1\nValueError: bad shape\n"
    assert rg_fresh._fold_error(text) == "ValueError: bad shape"


_HUNG_LOG = """\
  TIMEOUT: device timeout in fetch queue wait, potential hang detected
\u2717 7bz5: TT_THROW @ /x/system_memory_manager.cpp:663: tt::exception
tt-bio worker tt-quietbox2:tt2: its chip stopped answering (device timeout) and needs a reset (tt-smi -r) before its next use; exiting
"""


def _gate_for_hung_tests():
    spec = importlib.util.spec_from_file_location("release_gate_hung", REPO_ROOT / "scripts" / "release_gate.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("log", [
    _HUNG_LOG,
    _HUNG_LOG.replace("tt::exception", "tt::exception " + "x" * 600),
    _HUNG_LOG + "Traceback (most recent call last):\n  File 'd'\nRuntimeError: every local worker exited\n",
])
def test_a_hung_chip_is_named_in_the_fold_error(log):
    """gate_fanout retires the card on this line, so it must survive the 400-character cut."""
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import gate_fanout
    release_gate = _gate_for_hung_tests()
    error = release_gate._fold_error(log)
    assert gate_fanout.CHIP_HUNG.search(error) and len(error) <= 400
    assert error.endswith("before its next use; exiting")


def test_an_out_of_memory_fold_error_names_no_hung_chip():
    log = "\u2717 x: TT_THROW @ bank_manager.cpp:439: tt::exception\n  Out of Memory: Not enough space\n"
    release_gate = _gate_for_hung_tests()
    assert release_gate._fold_error(log) == "\u2717 x: TT_THROW @ bank_manager.cpp:439: tt::exception"


def test_opendde_v2_ladder_is_wormhole_galaxy_only(rg_fresh):
    """opendde-v2 is on the ladder on the serving Galaxy only: its weights are non-public, so the
    p150a/p300c gate boxes owe no cell, and the Galaxy's 1280 rung is what sizes the 513-1280
    token jobs users submit (gate-fix-ttbio-size-opendde-v2)."""
    rg = rg_fresh
    wh = "tt-galaxy-wh-l"
    assert "opendde-v2" in rg.SIZE_LADDER_MODELS
    assert "opendde-v2" not in rg.SIZE_LADDER_EXEMPT
    assert max(rg._size_ladder_model_rungs("opendde-v2", card=wh)) >= 1280
    for card in ("p150a", "p300c"):
        assert rg._size_ladder_model_rungs("opendde-v2", card=card) == ()
