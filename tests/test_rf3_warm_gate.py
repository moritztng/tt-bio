"""Card-free tests of the rf3-warm leg's verdict (scripts/rf3_port/warm_cell.py)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts" / "rf3_port"))
from warm_cell import warm_failures  # noqa: E402

OK = [{"size": s, "error": None} for s in (640, 1088, 256)]


def test_clean_queue_passes():
    assert warm_failures(OK, 0.01, 1.0) == []


def test_dram_refusal_fails_the_leg():
    rows = OK[:1] + [{"size": 1088, "error": "RuntimeError: Ran out of device memory"}]
    why = warm_failures(rows, 0.01, 1.0)
    assert len(why) == 1 and "1088" in why[0] and "out of device memory" in why[0]


def test_repeat_drift_fails_and_unscored_repeat_fails():
    assert "moved" in warm_failures(OK, 2.5, 1.0)[0]
    assert "not scored" in warm_failures(OK, None, 1.0)[0]


def test_empty_run_fails():
    assert warm_failures([], None, 1.0) == ["no folds ran"]
