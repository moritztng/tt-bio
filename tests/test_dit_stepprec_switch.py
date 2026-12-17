"""The step-scoped token-DiT precision switch (`dit_sp<permille>`) picks the right arm for each step.

The switch decides, per diffusion step, which of two captured traces replays. Getting the boundary
wrong by one step is invisible in a timing A/B (the two arms cost nearly the same at the boundary)
and shows up only as an accuracy shift nobody can attribute, so the arithmetic is pinned here.
It is also the one part of the mechanism that needs no device.
"""
import re
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "tt_bio" / "tenstorrent.py"
DIT_SP = re.compile(r"dit_sp(\d+)")


def permille(active) -> int:
    """`dit_stepprec_permille` over an explicit set, without importing ttnn."""
    return max((int(m.group(1)) for m in map(DIT_SP.fullmatch, active) if m), default=0)


def lo_steps(pm: int, n: int) -> list:
    """The step indices that replay the low-fidelity arm, as `_stepprec_lo` decides them."""
    return [k for k in range(n) if (k + 1) * 1000 <= pm * n]


def test_named_levers_are_declared():
    """Every `dit_sp*` the sweep uses is in LEVERS (else `parse_levers` raises) and in
    UNGRADED_LEVERS (else it would enter the shared --fast set before its grade)."""
    src = SRC.read_text()
    levers = src.split("UNGRADED_LEVERS")[0]
    ungraded = src.split("UNGRADED_LEVERS", 1)[1].split("\n# ", 1)[0]
    for n in ("dit_sp500", "dit_sp750", "dit_sp875", "dit_sp1000"):
        assert f'"{n}"' in levers, f"{n} missing from LEVERS"
        assert f'"{n}"' in ungraded, f"{n} missing from UNGRADED_LEVERS"


def test_permille_reads_only_its_own_levers():
    assert permille({"dit_w8", "dit_hifi2"}) == 0            # the single-capture path every fold takes today
    assert permille({"dit_w8", "dit_sp750"}) == 750
    assert permille({"dit_sparse_a2t", "dit_shard", "dit_sdpa32"}) == 0   # no partial match


@pytest.mark.parametrize("pm,n,want", [(500, 200, 100), (750, 200, 150), (875, 200, 175),
                                       (750, 20, 15), (750, 7, 5), (1000, 200, 200), (1000, 7, 7), (0, 200, 0)])
def test_switch_point_is_a_fraction_of_the_step_count(pm, n, want):
    """`dit_sp<permille>` is a fraction, not a step index, so a rollout at other than 200 steps
    switches at the same point in the schedule. A count the fraction does not divide rounds toward
    full fidelity (750 of 7 steps is 5 cheap, not 6)."""
    lo = lo_steps(pm, n)
    assert lo == list(range(want))


def test_low_fidelity_is_the_high_noise_end():
    """Step 0 is the noisiest. The cheap arm must take those, never the refinement tail: the kill
    metric is pose RMSD, which the last steps set."""
    lo = set(lo_steps(750, 200))
    assert 0 in lo and 149 in lo
    assert 150 not in lo and 199 not in lo


def test_mask8_is_not_in_the_low_fidelity_set():
    """`dit_mask8` casts the `_sdpa32` mask once per fold in `finish_bias`, outside both captures,
    so one bfp8 mask would be read by the full-fidelity arm too."""
    src = SRC.read_text()
    block = src.split("DIT_STEPPREC_LO = ", 1)[1].split("\n", 1)[0]
    assert "dit_mask8" not in block, block
    for n in ("dit_hifi2", "dit_w8", "dit_qkvf_h2"):
        assert n in block, block
