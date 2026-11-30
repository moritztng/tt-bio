"""`trunk.BIAS_Z8`: a pass that starts on a bfloat8_b pair gives it to the first pair-bias program as it is.

Card-free: the pass runs on stub tensors that count their frees. The direct path aliases `zb` to `z`, so the
checks are that the bias program reads a live z, every tensor of the pass is freed once, and the pair that
comes back is live.
"""
import types

import pytest
import ttnn

import tt_bio.rfd4.trunk as T


class _Tensor:
    def __init__(self, name, dtype=ttnn.bfloat16):
        self.name, self.dtype, self.freed = name, dtype, 0


class _PairUpdate:
    """Stands in for `PairUpdate`: reads z, returns a new bfloat8_b pair as both z and its bias copy."""

    def __init__(self, made):
        self.biases, self._made = None, made

    def run(self, s, z, mask, pair_mask, pair_mask_c, pb=None):
        assert not z.freed, "the pair update read a freed z"
        z_new = _Tensor("z1", ttnn.bfloat8_b)
        self._made.append(z_new)
        return z_new, z_new


def _run(monkeypatch, bias_z8, z_dtype=ttnn.bfloat8_b):
    made, read = [], []

    def new(name, dtype=ttnn.bfloat16):
        made.append(_Tensor(name, dtype))
        return made[-1]

    def free(t):
        t.freed += 1

    def rms_pair_bias(zb, w, eps, heads, n_out, fidelity):
        assert not zb.freed, "the bias program read a freed pair"
        read.append(zb)
        return [new(f"bias{j}") for j in range(n_out)]

    def block(s, zb, cond, mask, bias_mask, res_mask, cn, bias):
        assert not (s.freed or zb.freed or bias.freed)
        return new("s")

    monkeypatch.setattr(T, "BIAS_Z8", bias_z8)
    monkeypatch.setattr(T, "lever", lambda name: False)
    monkeypatch.setattr(T, "_rms", lambda x, w, ckc: new("cn"))
    monkeypatch.setattr(T, "_as", lambda x, dtype: x if x.dtype == dtype else new("zb", dtype))
    monkeypatch.setattr(T.ttnn, "deallocate", free)
    monkeypatch.setattr(T.dit_pair_bias, "rms_eligible", lambda zb, w: True)
    monkeypatch.setattr(T.dit_pair_bias, "rms_pair_bias", rms_pair_bias)

    tr = object.__new__(T.Trunk)
    tr.compute_kernel_config = types.SimpleNamespace(math_fidelity=None)
    tr.dtype, tr.n_heads, tr.head_dim, tr._ran = ttnn.bfloat16, 12, 64, (0, 0)
    tr.blocks = [block] * 4
    tr.bias_groups, tr._group_at, tr.bias_wts = [[0, 1], [2, 3]], {0: 0, 2: 1}, ["w0", "w1"]
    tr.pair_updates = {1: _PairUpdate(made)}

    s, z = new("s"), new("z", z_dtype)
    s_out, z_out = tr.run_pass(s, z, new("cond"), (None,) * 6)
    return z, s_out, z_out, made, read


@pytest.mark.parametrize("bias_z8", [True, False])
def test_the_pass_frees_every_tensor_once_and_returns_a_live_pair(monkeypatch, bias_z8):
    z, s_out, z_out, made, read = _run(monkeypatch, bias_z8)
    assert (read[0] is z) is bias_z8, "on, the first bias group reads the bfloat8_b pair itself; off, its copy"
    assert [t.name for t in made if t.name == "zb"] == ([] if bias_z8 else ["zb"])
    assert z_out.name == "z1" and not z_out.freed and not s_out.freed
    kept = {id(s_out), id(z_out)} | {id(t) for t in made if t.name == "cond"}  # the caller owns cond
    assert {t.name: t.freed for t in made if id(t) not in kept and t.freed != 1} == {}


def test_a_bf16_pair_is_read_as_it_is_either_way(monkeypatch):
    z, _, _, made, read = _run(monkeypatch, True, z_dtype=ttnn.bfloat16)
    assert read[0] is z and z.freed == 1 and not [t for t in made if t.name == "zb"]
