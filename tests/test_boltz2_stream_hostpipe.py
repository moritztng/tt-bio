"""Card-free: Boltz-2's predict_many streams targets with the host stages beside the fold (BZG B3).

While the chip folds target i, the one host thread writes i-1 and featurises i+1. Results come back
in input order, each from its own target, and a failing featurisation surfaces instead of vanishing.
"""
import threading
import time
from pathlib import Path

import pytest

from tt_bio.worker import _WorkerState


def fake_state(log, fail_on=None):
    st = _WorkerState.__new__(_WorkerState)
    st.model_id = "boltz2"
    lock = threading.Lock()

    def note(*e):
        with lock:
            log.append(e)

    def prefetch(path, cfg, embed=True):
        assert embed                                # the stream embeds ahead; only in-line folds do not
        note("prep>", path.stem)
        if path.stem == fail_on:
            raise ValueError(f"bad input {path.stem}")
        time.sleep(0.01)
        note("prep<", path.stem)
        return ({"name": path.stem}, f"struct-{path.stem}", "batch", "s_inputs")

    def fold(path, cfg, prepared=None):
        assert prepared == ({"name": path.stem}, f"struct-{path.stem}", "batch", "s_inputs")
        note("fold>", path.stem)
        time.sleep(0.06)
        note("fold<", path.stem)

        def finish():
            note("write>", path.stem)
            time.sleep(0.02)
            note("write<", path.stem)
            return {"plddt": path.stem}, None, prepared[0]

        finish.on_host = True
        return finish

    st._prefetch_boltz2, st._fold_boltz2 = prefetch, fold
    return st


def test_stream_overlaps_write_and_prefetch_with_the_fold():
    log = []
    paths = [Path(f"t{i}.yaml") for i in range(4)]
    res = fake_state(log).predict_many(paths, {"method": None})
    assert [m["plddt"] for m, _b, _f in res] == ["t0", "t1", "t2", "t3"]
    at = {e: i for i, e in enumerate(log)}
    for i in range(4):
        assert at[("prep<", f"t{i}")] < at[("fold>", f"t{i}")]
        assert at[("fold<", f"t{i}")] < at[("write>", f"t{i}")]
    for i in range(1, 3):
        assert at[("fold>", f"t{i}")] < at[("write<", f"t{i - 1}")]    # i-1 written under fold i
        assert at[("fold>", f"t{i}")] < at[("prep<", f"t{i + 1}")]     # i+1 featurised under fold i
        assert at[("write<", f"t{i - 1}")] < at[("prep>", f"t{i + 1}")]  # one host thread, write first
    for i in range(3):
        assert at[("fold<", f"t{i}")] < at[("fold>", f"t{i + 1}")]     # the chip folds one at a time


def test_a_failing_featurisation_raises():
    log = []
    with pytest.raises(ValueError, match="bad input t2"):
        fake_state(log, fail_on="t2").predict_many([Path(f"t{i}.yaml") for i in range(4)], {})
    assert ("fold>", "t2") not in log
