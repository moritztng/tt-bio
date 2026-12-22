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


def test_rollout_ok_allows_members_only_when_same_n_real():
    from tt_bio.protenix import DiffusionModule
    dm = object.__new__(DiffusionModule)
    dm.device_dit = True
    dm._atom_cond = lambda cond: None
    dm._dit_block_biases = lambda z, bias: []
    base = {"dit_z": object(), "dit_block_biases": []}
    assert dm.rollout_ok(dict(base), 1) is True
    assert dm.rollout_ok(dict(base, _members=4), 4) is False
    assert dm.rollout_ok(dict(base, _members=4, _same_n_real=False), 4) is False
    assert dm.rollout_ok(dict(base, _members=4, _same_n_real=True), 4) is True


def test_fold_many_forwards_trace_and_same_n_real(monkeypatch):
    import tt_bio.protenix as P
    import tt_bio.tenstorrent as Tt
    monkeypatch.setattr(Tt, "require_trace_region", lambda msg: None)
    monkeypatch.setattr(Tt, "program_cache_for", lambda *a, **k: None)
    monkeypatch.setattr(Tt, "input_shapes", lambda f: (1,))
    monkeypatch.setattr(P, "merge_conds", lambda diff, conds: {"_members": len(conds)})
    seen = {}
    def fake_edm(diff, cond, N, **kw):
        seen["same_n_real"] = cond.get("_same_n_real")
        seen["trace"] = kw.get("trace")
        return torch.zeros(kw["multiplicity"], N, 3)
    monkeypatch.setattr(P, "edm_sample", fake_edm)
    p = object.__new__(P.Protenix)
    p.dev = None
    p.diffusion = None
    p._trunk_host_inputs = lambda f, nt: (None, None)
    p._trunk_cond = lambda f, **kw: ({}, {"N": 32})
    feats = [{"atom_to_token_idx": torch.zeros(4, dtype=torch.long)} for _ in range(2)]
    p.fold_many(feats, n_step=2, seed=0, return_confidence=False, trace=True)
    assert seen == {"same_n_real": True, "trace": True}
    # Mixed N_real disables rollout_device
    ns = iter([32, 30])
    p._trunk_cond = lambda f, **kw: ({}, {"N": next(ns)})
    p.fold_many(feats, n_step=2, seed=0, return_confidence=False, trace=True)
    assert seen == {"same_n_real": False, "trace": True}


def test_cif_text_write_concurrent_same_path(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    import pytest
    pdbx = pytest.importorskip("biotite.structure.io.pdbx")
    import biotite.structure as struc
    import numpy as np
    from tt_bio import cif_text
    arr = struc.AtomArray(64)
    arr.coord = np.zeros((64, 3), dtype=np.float32)
    arr.chain_id = np.full(64, "A")
    arr.res_id = np.arange(64) // 4 + 1
    arr.res_name = np.full(64, "ALA")
    arr.atom_name = np.tile(np.array(["N", "CA", "C", "O"]), 16)
    arr.element = np.tile(np.array(["N", "C", "C", "O"]), 16)
    arr.hetero = np.zeros(64, bool)
    f = pdbx.CIFFile()
    pdbx.set_structure(f, arr)
    want = f.serialize()
    out = tmp_path / "same.cif"
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda _: cif_text.write(f, out), range(8)))
    assert out.read_text() == want
    assert list(tmp_path.glob("*.tmp.*")) == []


def test_dit_cond_allows_precomputed_biases_without_dit_z():
    from tt_bio.protenix import DiffusionModule
    dm = object.__new__(DiffusionModule)
    dm.device_dit = True
    dm._atom_cond = lambda cond: None
    dm._dit_block_biases = lambda z, bias: []
    cond = {"dit_block_biases": []}
    assert dm.rollout_ok(cond, 4) is True
