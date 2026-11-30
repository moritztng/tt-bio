"""`fold(confidence_later=True)`: the confidence stage returns when the chip is done, not when the host lane is.

The lane's post-processing of the last samples used to hold the fold, and with it the chip's next fold. The
stage now hands back a callable that waits for it; the values are the ones the blocking call returns. Runs on CPU.
"""
import threading

import torch

import tt_bio.protenix as P
from tt_bio import hostlane
from tt_bio import worker as W


class _Head:
    """A confidence head whose device half is instant and whose lane half waits for `gate`."""

    def __init__(self, gate):
        self.gate, self.dropped = gate, False

    def z_base_upload(self, z):
        return z

    def confidence_device_reads(self, s_inputs, s_trunk, z_base_dev, coords, feats, keep_logits=False):
        def post(c):
            self.gate.wait(10)
            return {"plddt": float(c.sum()), "pae": c * 2}
        return [hostlane.submit(post, c) for c in coords]

    def drop_device_resident(self):
        self.dropped = True


class _Model:
    _confidences = P.Protenix._confidences
    distogram_grid = None

    def __init__(self, gate):
        self.confidence_head = _Head(gate)

    def distogram_logits(self, z):
        return z + 1


def _stage(gate, **kw):
    m = _Model(gate)
    coords = [torch.full((4, 3), float(k)) for k in range(3)]
    out = m._confidences(None, None, hostlane.done(torch.zeros(2, 2, 4)), hostlane.done("z_base"), coords, {},
                         distogram=True, **kw)
    return m, out


def test_the_stage_returns_before_the_lane_and_gives_the_same_values():
    open_gate = threading.Event()
    open_gate.set()
    _, want = _stage(open_gate)

    gate = threading.Event()
    m, later = _stage(gate, later=True)        # returned with the lane still blocked
    assert callable(later) and m.confidence_head.dropped
    gate.set()
    got = later()
    assert len(got) == len(want) == 3
    for g, w in zip(got, want):
        assert g.keys() == w.keys() == {"plddt", "pae", "distogram"}
        assert g["plddt"] == w["plddt"] and torch.equal(g["pae"], w["pae"]) and torch.equal(g["distogram"], w["distogram"])


def test_a_lane_failure_surfaces_from_the_callable():
    class Bad(_Head):
        def confidence_device_reads(self, *a, **kw):
            return [hostlane.submit(lambda: 1 / 0)]

    m = _Model(threading.Event())
    m.confidence_head = Bad(None)
    later = m._confidences(None, None, hostlane.done(None), hostlane.done("z"), [None], {}, later=True)
    try:
        later()
    except ZeroDivisionError:
        return
    raise AssertionError("the post-processing error was swallowed")


def test_fold_return_shape_and_the_worker_side():
    confs = [{"plddt": 0.1}, {"plddt": 0.2}]
    assert P._conf_shape(confs, 2) is confs and P._conf_shape(confs[:1], 1) is confs[0]
    assert P._conf_shape(lambda: confs, 2)() is confs and P._conf_shape(lambda: confs[:1], 1)() is confs[0]
    assert W._conf_list(lambda: confs) is confs and W._conf_list(lambda: confs[0]) == [confs[0]]
