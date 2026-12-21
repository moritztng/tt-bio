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


def test_t1_nb_has_opendde_c512_key():
    from tt_bio.trimul_tail import T1_NB
    assert T1_NB[(16, 32, 16)] == 8


def test_opendde_expander_unchunks_when_pair_fits_dram(monkeypatch):
    import types
    import tt_bio.opendde as od
    class _FakeTensor:
        def __init__(self, shape=(128, 128, 512)):
            self.shape = shape
            self.dtype = "bf16"
    monkeypatch.setattr(od, "get_device", lambda: None)
    monkeypatch.setattr(od, "dram_peak", lambda *a, **k: None)
    monkeypatch.setattr(od, "_acc_concat", lambda chunks, *a, **k: chunks[0])
    fake_ttnn = types.SimpleNamespace(
        Tensor=_FakeTensor,
        bfloat16="bf16",
        ROW_MAJOR_LAYOUT="rm",
        TILE_LAYOUT="tile",
        DRAM_MEMORY_CONFIG="dram",
        uint32="u32",
        from_torch=lambda x, **kw: _FakeTensor(),
        embedding=lambda idx, z, **kw: z,
        reshape=lambda x, shape: x,
        to_layout=lambda x, layout: x,
        add=lambda a, b: a,
        silu=lambda a: a,
        deallocate=lambda x: None,
    )
    monkeypatch.setattr(od, "ttnn", fake_ttnn)
    seen = []
    exp = object.__new__(od.StructuralTokenExpander)
    exp.c_z = 512
    exp.pair_chunk_size = 128
    exp._up = lambda x: x
    exp._emb = lambda name, idx: idx
    exp._ln = lambda x, w, b: x
    exp._lin = lambda x, w: x
    exp._pair_features_rows = lambda ifd, role, parent, row_index: seen.append(len(row_index)) or row_index
    exp._pair_project_full = lambda z, role, row_index: z
    exp._pair_init_bias = lambda pf: pf
    exp._attn_bias = lambda pf: pf
    ifd = {
        "parent_residue_idx": torch.zeros(256, dtype=torch.long),
        "subtoken_role_id": torch.zeros(256, dtype=torch.long),
    }
    s = torch.zeros(128, 8)
    z = _FakeTensor((128, 128, 512))
    # 256 * 256 * 512 * 2 = 64 MiB; 4x = 256 MiB -> fits when concat_host_bytes >= 256 MiB
    monkeypatch.setattr(od, "concat_host_bytes", lambda: 256 << 20)
    exp(ifd, s, s, z)
    assert seen == [256]
    seen.clear()
    # Tighter DRAM budget (e.g. WH): stays chunked at 128
    monkeypatch.setattr(od, "concat_host_bytes", lambda: 200 << 20)
    exp(ifd, s, s, z)
    assert seen == [128, 128]


def test_confidence_for_uses_resident_z_base(monkeypatch):
    from tt_bio.protenix import Protenix
    calls = []
    class _ConfHead:
        def z_base_upload(self, z):
            calls.append(("upload", z))
            return z
        def confidence_device(self, s_inputs, s_trunk, z_base_dev, coords, feats):
            calls.append(("conf", z_base_dev))
            return {"plddt": 0.75}
        def drop_device_resident(self):
            calls.append(("drop",))
    monkeypatch.setattr(_T, "settle_shape_keyed", lambda: calls.append(("settle",)))
    p = _protenix(_ConfHead())
    aux = dict(NT=512, s_inputs="si", s_trunk="st", z_trunk=hostlane.done(None), z_base=hostlane.done("dev_z"))
    out = p._confidence_for(aux, {}, "coords")
    assert out == {"plddt": 0.75}
    assert calls == [("settle",), ("upload", "dev_z"), ("conf", "dev_z"), ("drop",)]
