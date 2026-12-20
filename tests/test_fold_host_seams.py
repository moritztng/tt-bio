"""The fold's host seams move work, never change it: the lane untilize of the sampler's atom cache,
and the early z_base upload. CPU only, no ttnn tensor (a host tilize needs a cluster)."""
from concurrent.futures import Future

import torch

import tt_bio.tenstorrent as _T
from tt_bio import hostlane


class _Read:
    """A device tensor as the lane sees it: `cpu()` (the read) and `to_torch()` (the untilize)."""
    def __init__(self, x):
        self.x, self.reads = x, 0

    def cpu(self):
        self.reads += 1
        return self

    def to_torch(self):
        return self.x.reshape(-1, self.x.shape[-1])  # a host copy in a different 2-D view


def test_lane_host_equals_to_host(monkeypatch):
    """`_lane_host` gives what `_to_host` gave (fp32, the caller's shape), reading on the calling
    thread and untilizing on the lane, at the c_l and p_lm shapes in both atom-cache dtypes."""
    from tt_bio.protenix import Protenix
    monkeypatch.setattr(_T, "download", lambda t: t.x)
    g = torch.Generator().manual_seed(0)
    for shape in ((700, 128), (22, 32, 128, 16)):
        for dt in (torch.float32, torch.bfloat16):
            t = _Read(torch.randn(shape, generator=g).to(dt))
            fut = Protenix._lane_host(t, shape)
            assert t.reads == 1  # the read is issued in command-queue order, before the lane runs
            got, want = fut.result(), Protenix._to_host(t, shape)
            assert got.dtype == want.dtype == torch.float32 and torch.equal(got, want)


class _Head:
    def __init__(self):
        self.uploaded = []

    def z_base_upload(self, z):
        self.uploaded.append(z)
        return ("device", z)


def _protenix(head):
    from tt_bio.protenix import Protenix
    p = object.__new__(Protenix)
    p.confidence_head = head
    return p


def test_confidence_upload_early(monkeypatch):
    monkeypatch.setattr(_T, "concat_host_bytes", lambda: 8 * 2 * 64 * 64 * 8)  # z_base of 64x64x8 bf16 fits
    head = _Head()
    p = _protenix(head)
    assert p._confidence_upload_early(None) is None
    pending = Future()
    assert p._confidence_upload_early(pending) is pending and not head.uploaded  # lane not done: leave it
    z = torch.zeros(64, 64, 8, dtype=torch.bfloat16)
    early = p._confidence_upload_early(hostlane.done(z))
    assert early.result() == ("device", z) and head.uploaded == [z]
    assert p._confidence_upload_early(early) is early and len(head.uploaded) == 1  # second call: no re-upload
    big = hostlane.done(torch.zeros(64, 64, 9, dtype=torch.bfloat16))
    assert p._confidence_upload_early(big) is big and len(head.uploaded) == 1      # over 1/64 of DRAM: late


def test_z_base_upload_passes_a_device_tensor_through(monkeypatch):
    from tt_bio.protenix import ConfidenceHead
    monkeypatch.setattr(_T, "concat_host_bytes", lambda: 1 << 30)
    head = object.__new__(ConfidenceHead)
    resident = object()
    assert head.z_base_upload(resident) is resident


def test_confidences_uses_pre_dist(monkeypatch):
    from tt_bio.protenix import Protenix
    calls = []
    class _ConfHead:
        def z_base_upload(self, z): return z
        def confidence_device_reads(self, s_inputs, s_trunk, z_base_dev, coords, feats, keep_logits):
            return [hostlane.done({"plddt": 0.5})]
        def drop_device_resident(self): pass
    p = _protenix(_ConfHead())
    monkeypatch.setattr(p, "distogram_logits", lambda z: calls.append(z))
    pre = torch.ones(4, 4, 2)
    confs = p._confidences(None, None, hostlane.done(None), hostlane.done("dev"), [None], {},
                           distogram=True, pre_dist=hostlane.done(pre))
    assert not calls and torch.equal(confs[0]["distogram"], pre)
