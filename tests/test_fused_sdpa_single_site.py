"""ttnn's fused SDPA is reached from exactly one place, and that place never passes it no mask.

With `attn_mask=None` the op returns the wrong attention at some chunk configs (q_chunk = k_chunk
= 128 at any head dim on Wormhole's 8x9 grid and Blackhole's 13x10; PCC 0.2-0.9 against fp32),
while the same call with an all-zero mask is right. esmc and saprot were fixed at their own call
sites first, which left every other call site free to reintroduce it. `tenstorrent.fused_sdpa` is
now the only caller, and the scan below fails on a new call that goes around it.
"""
import ast
from pathlib import Path

import pytest

PKG = Path(__file__).resolve().parents[1] / "tt_bio"
OP = "scaled_dot_product_attention"

# Functions that swap the op on `ttnn.transformer` for a stretch of code and put it back. They
# never call it: `fused_sdpa` still makes the one call, mask attached, and reaches the swapped
# version. Each entry says why it swaps.
SWAPS = {
    ("tt_bio/train/exact_fp32.py", "exact_fp32"):
        "gradcheck control: replaces the op with a float64-exact host version inside the `with`",
}


def _is_ttnn_transformer(node):
    return (isinstance(node, ast.Attribute) and node.attr == "transformer"
            and isinstance(node.value, ast.Name) and node.value.id == "ttnn")


def _references():
    """(file, line, enclosing function) for every reference to ttnn's fused SDPA in tt_bio."""
    out = []
    for path in sorted(PKG.rglob("*.py")):
        if "_vendor" in path.parts:
            continue
        tree = ast.parse(path.read_text(), filename=str(path))
        rel = path.relative_to(PKG.parent).as_posix()

        def walk(node, fn):
            for child in ast.iter_child_nodes(node):
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    walk(child, child.name)
                    continue
                if isinstance(child, ast.Attribute) and child.attr == OP \
                        and _is_ttnn_transformer(child.value):
                    out.append((rel, child.lineno, fn))
                elif isinstance(child, ast.ImportFrom) and (child.module or "").startswith("ttnn") \
                        and any(a.name == OP for a in child.names):
                    out.append((rel, child.lineno, fn))
                elif isinstance(child, ast.Call) and isinstance(child.func, ast.Name) \
                        and child.func.id == "getattr" and len(child.args) >= 2 \
                        and isinstance(child.args[1], ast.Constant) and child.args[1].value == OP:
                    out.append((rel, child.lineno, fn))
                walk(child, fn)

        walk(tree, None)
    return out


def test_every_fused_sdpa_call_goes_through_the_wrapper():
    refs = [r for r in _references() if (r[0], r[2]) not in SWAPS]
    bypass = [r for r in refs if r[0] != "tt_bio/tenstorrent.py" or r[2] != "fused_sdpa"]
    assert not bypass, (
        "these reach ttnn.transformer.scaled_dot_product_attention without "
        f"tenstorrent.fused_sdpa, which is the only place a missing mask is replaced: {bypass}")
    assert len(refs) == 1, refs


def test_the_scan_sees_a_bypass(tmp_path, monkeypatch):
    # A scan that finds nothing proves nothing unless it can find something.
    (tmp_path / "tt_bio").mkdir()
    (tmp_path / "tt_bio" / "m.py").write_text(
        "import ttnn\ndef f(q, k, v):\n    return ttnn.transformer.scaled_dot_product_attention(q, k, v)\n"
        "from ttnn.transformer import scaled_dot_product_attention\n"
        "g = getattr(ttnn.transformer, 'scaled_dot_product_attention')\n")
    monkeypatch.setattr(__import__(__name__), "PKG", tmp_path / "tt_bio")
    assert [(r[1], r[2]) for r in _references()] == [(3, "f"), (4, None), (5, None)]


def test_the_wrapper_never_forwards_none(monkeypatch):
    ttnn = pytest.importorskip("ttnn")
    ten = pytest.importorskip("tt_bio.tenstorrent")
    seen, uploads = [], []

    class T:
        dtype = ttnn.bfloat16  # float32 operands take `_sdpa_fp32`, not the fused op

        def __init__(self, shape):
            self.shape = shape

        def device(self):
            return "dev"

    monkeypatch.setattr(ttnn.transformer, OP,
                        lambda q, k, v, **kw: seen.append(kw) or "o", raising=False)
    class Mask(tuple):   # fused_sdpa re-uploads a cached mask whose buffer was freed
        def is_allocated(self):
            return True

    monkeypatch.setattr(ttnn, "zeros",
                        lambda shape, **kw: uploads.append(Mask(("zeros", tuple(shape), kw["device"])))
                        or uploads[-1])
    monkeypatch.setattr(ten, "_ZERO_MASKS", {})
    q, k = T((2, 16, 128, 64)), T((2, 16, 96, 64))
    assert ten.fused_sdpa(q, k, k, None, scale=0.125) == "o"
    assert seen[-1]["attn_mask"] == ("zeros", (1, 1, 128, 96), "dev")
    assert seen[-1]["is_causal"] is False
    # The repeat uploads nothing: a trace capture refuses host writes, and every capture in
    # tt_bio runs its forward eagerly first, so the capture must find this same buffer.
    ten.fused_sdpa(q, k, k, None, scale=0.125)
    assert len(uploads) == 1 and seen[-1]["attn_mask"] is uploads[0]
    ten.fused_sdpa(q, q, q, None, scale=0.125)
    assert len(uploads) == 2 and uploads[1][1] == (1, 1, 128, 128)
    own = object()
    ten.fused_sdpa(q, k, k, own, scale=0.125)
    assert seen[-1]["attn_mask"] is own and len(uploads) == 2


def test_the_wrapper_moves_l1_mask_to_dram(monkeypatch):
    ttnn = pytest.importorskip("ttnn")
    ten = pytest.importorskip("tt_bio.tenstorrent")
    seen, moved, freed = [], [], []

    class _Cfg:
        def __init__(self, bt):
            self.buffer_type = bt

    class T:
        dtype = ttnn.bfloat16
        def __init__(self, bt):
            self._bt = bt
        def memory_config(self):
            return _Cfg(self._bt)

    monkeypatch.setattr(ttnn.transformer, OP,
                        lambda q, k, v, **kw: seen.append(kw["attn_mask"]) or "o", raising=False)
    monkeypatch.setattr(ttnn, "to_memory_config",
                        lambda t, mc: moved.append((t, mc)) or T(ttnn.BufferType.DRAM))
    monkeypatch.setattr(ttnn, "deallocate", lambda t: freed.append(t))
    q = T(ttnn.BufferType.DRAM)
    l1_mask = T(ttnn.BufferType.L1)
    assert ten.fused_sdpa(q, q, q, l1_mask, scale=0.125) == "o"
    assert len(moved) == 1 and moved[0][0] is l1_mask
    assert seen[-1]._bt == ttnn.BufferType.DRAM and len(freed) == 1 and freed[0] is seen[-1]
    dram_mask = T(ttnn.BufferType.DRAM)
    assert ten.fused_sdpa(q, q, q, dram_mask, scale=0.125) == "o"
    assert len(moved) == 1 and seen[-1] is dram_mask and len(freed) == 1


def test_cleanup_empties_the_zero_mask_cache(monkeypatch):
    ten = pytest.importorskip("tt_bio.tenstorrent")
    mask = ("dev", "zeros")
    cache = {("dev", 128, 128): mask}
    monkeypatch.setattr(ten, "_ZERO_MASKS", cache)
    monkeypatch.setattr(ten, "_device", object())
    monkeypatch.setattr(ten, "_device_lease", None)
    monkeypatch.setattr(ten.ttnn, "synchronize_device", lambda d: None)
    closed = []
    monkeypatch.setattr(ten, "_close_device_locked", lambda d: closed.append(dict(cache)))
    # cleanup() sweeps every cache entry holding a device tensor; the fake mask stands in for one.
    monkeypatch.setattr(ten, "_holds_device_tensor", lambda v, depth=0: v is mask)  # identity: other caches hold arrays
    ten.cleanup()
    assert closed == [{}] and cache == {}  # freed before the device closes, not after


def _generic_sdpa_runners():
    """Files that RUN sdpa_generic's program (its `sdpa` or `build`), not just price its CBs."""
    out = []
    for path in sorted(PKG.rglob("*.py")):
        if "_vendor" in path.parts or path.name == "sdpa_generic.py":
            continue
        tree = ast.parse(path.read_text())
        aliases = {a.asname or a.name for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)
                   for a in n.names if a.name == "sdpa_generic"}
        if any(isinstance(n, ast.Attribute) and n.attr in ("sdpa", "build")
               and isinstance(n.value, ast.Name) and n.value.id in aliases
               for n in ast.walk(tree)):
            out.append(path.relative_to(PKG.parent).as_posix())
    return out


def test_the_generic_op_route_is_only_reached_masked(monkeypatch):
    # sdpa_generic runs the same wheel kernels through ttnn.generic_op, a second way to the op.
    # tenstorrent.py imports it only to price L1. triatt_sdpa runs it, and both of its entries
    # decline a None bias. protenix runs it at one site, atom_sdpa32, whose mask is the superset
    # bias `zs` that `_superset_bias` always builds. tenstorrent runs it at three sites, `_sdpa32`
    # (lever dit_sdpa32) and `_sdpa32_fused` (its read-from-the-fused-projection form), which both
    # read their mask's shape before the call, so None cannot reach them, and `_atom_kvw` (lever
    # atom_kvw), whose mask `hit[1]` it builds from `z` and which declines a None `z` before the call.
    # OpenFold3's atom transformer runs it in `_attend_superset`, which reads `sup_b.shape` first.
    # ESMFold2's windowed atom attention runs it in `attend` with the bias `_frame` returns: `self.bias`, which
    # `__init__` always uploads, or its B-fold repeat.
    # RFD3's atom attention runs it at two sites with the mask `_sdpa_bias` returns (always built),
    # and its DiT dense attention runs it with `mask`, built by `_sdpa_dense_mask` when `sdpa_mask` is None.
    # shsdpa runs it with the key-padding row of the `pad` pair its caller builds, never None.
    assert _generic_sdpa_runners() == ["tt_bio/esmfold2.py", "tt_bio/openfold3_atom_transformer.py",
                                       "tt_bio/protenix.py", "tt_bio/rfd3/model.py", "tt_bio/shsdpa.py",
                                       "tt_bio/tenstorrent.py", "tt_bio/triatt_sdpa.py"]
    rf_src = (PKG / "rfd3" / "model.py").read_text()
    assert rf_src.count("mask = self._sdpa_bias(") == 1
    assert rf_src.count("mask = _sdpa_dense_mask(") >= 1
    rf = ast.parse(rf_src)
    rcalls = [n for n in ast.walk(rf) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
              and n.func.attr == "sdpa" and isinstance(n.func.value, ast.Name) and n.func.value.id == "_SG"]
    assert len(rcalls) == 3 and all(ast.unparse(c.args[4]) == "mask" for c in rcalls)
    sb = next(n for n in ast.walk(rf) if isinstance(n, ast.FunctionDef) and n.name == "_sdpa_bias")
    assert all(r.value is not None and ast.unparse(r.value) in ("bias", "hit[2]")
               for r in ast.walk(sb) if isinstance(r, ast.Return))
    ef2 = ast.parse((PKG / "esmfold2.py").read_text())
    ecalls = [n for n in ast.walk(ef2) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
              and n.func.attr == "sdpa" and isinstance(n.func.value, ast.Name) and n.func.value.id == "SG"]
    assert len(ecalls) == 2 and all(ast.unparse(c.args[4]) == "bias" for c in ecalls)
    att = next(n for n in ast.walk(ef2) if isinstance(n, ast.FunctionDef) and n.name == "attend")
    att_f = next(n for n in ast.walk(ef2) if isinstance(n, ast.FunctionDef) and n.name == "attend_framed")
    att_src = ast.unparse(att).replace("(bias, zero)", "bias, zero")  # 3.10 parenthesises the target
    att_f_src = ast.unparse(att_f).replace("(bias, _)", "bias, _")
    assert all(c in list(ast.walk(att)) or c in list(ast.walk(att_f)) for c in ecalls)
    assert "bias, zero = self._frame(B)" in att_src and "bias, _ = self._frame(B)" in att_f_src
    of3 = ast.parse((PKG / "openfold3_atom_transformer.py").read_text())
    sup = next(n for n in ast.walk(of3) if isinstance(n, ast.FunctionDef) and n.name == "_attend_superset")
    ocalls = [n for n in ast.walk(of3) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
              and n.func.attr == "sdpa" and isinstance(n.func.value, ast.Name) and n.func.value.id == "SG"]
    assert len(ocalls) == 1 and ocalls[0] in list(ast.walk(sup)) and ocalls[0].args[4].id == "sup_b"
    assert "sup_b.shape" in ast.unparse(sup.body[:6])
    tt = ast.parse((PKG / "tenstorrent.py").read_text())
    tcalls = [n for n in ast.walk(tt) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
              and n.func.attr == "sdpa" and isinstance(n.func.value, ast.Name) and n.func.value.id == "SG"]
    fns = [n for n in ast.walk(tt) if isinstance(n, ast.FunctionDef) and n.name in ("_sdpa32", "_sdpa32_fused")]
    assert len(fns) == 2 and len(tcalls) == 4
    for fn in fns:
        call = next(c for c in tcalls if c in list(ast.walk(fn)))
        assert isinstance(call.args[4], ast.Name) and call.args[4].id == "mask"
        assert "mask.shape" in ast.unparse(fn.body[:6])
    kvw = next(n for n in ast.walk(tt) if isinstance(n, ast.FunctionDef) and n.name == "_atom_kvw")
    kcalls = [c for c in tcalls if c in list(ast.walk(kvw))]
    # the atom_sdpa_frame branch passes `b4`, `bias_kvw` itself or its per-batch reshape
    assert len(kcalls) == 2 and "b4 = ttnn.reshape(bias_kvw," in ast.unparse(kvw)
    assert sorted(ast.unparse(c.args[4]) for c in kcalls) == ["b4", "bias_kvw"]
    kcall = next(c for c in kcalls if ast.unparse(c.args[4]) == "bias_kvw")
    # the mask comes from `_prepare_atom_kvw` (its `hit[1]`, built from `z`) after `_atom_kvw_eligible` declines a None `z`
    fn = {n.name: n for n in ast.walk(tt) if isinstance(n, ast.FunctionDef)
          and n.name in ("_atom_kvw_eligible", "_prepare_atom_kvw")}
    assert ast.unparse(kcall.args[4]) == "bias_kvw"
    assert "bias_kvw" in ast.unparse(kvw).split("self._prepare_atom_kvw(")[0]
    assert "if not ok:\n        return None" in ast.unparse(kvw).split("self._prepare_atom_kvw(")[0]
    assert "z is not None" in ast.unparse(fn["_atom_kvw_eligible"])
    prep = ast.unparse(fn["_prepare_atom_kvw"])
    assert "self._kvw_bias[B] = hit = (z, x)" in prep and "hit[1]" in prep.splitlines()[-1]
    calls = [n for n in ast.walk(ast.parse((PKG / "protenix.py").read_text()))
             if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "sdpa"
             and isinstance(n.func.value, ast.Name) and n.func.value.id == "SG"]
    assert calls and all(isinstance(c.args[4], ast.Name) and c.args[4].id == "zs" for c in calls)
    pytest.importorskip("ttnn")
    tri = pytest.importorskip("tt_bio.triatt_sdpa")
    monkeypatch.setattr(tri, "_ENABLED", True)  # else both entries decline everything

    class T:
        shape = (4, 4, 256, 32)
        dtype = None

    t = T()
    assert tri.sdpa(t, t, t, None, 0.125, 256, 256) is None
    assert tri.sdpa_fused_qkv(t, t, None, 0.125, 4, 32, 256, 256, force=True) is None


def test_a_ragged_length_masks_only_the_padded_keys():
    torch = pytest.importorskip("torch")
    esmc = pytest.importorskip("tt_bio.esmc")
    ids = torch.zeros(1, 126, dtype=torch.long)
    _, mask, key_valid, _, n = esmc.bucket_token_axis(ids, bucket=32)
    assert n == 126 and mask.shape == (1, 128, 128)
    assert torch.all(mask[..., :126] == 0) and torch.all(torch.isinf(mask[..., 126:]))
    assert torch.all(key_valid[:, :, 126:] == 0)
