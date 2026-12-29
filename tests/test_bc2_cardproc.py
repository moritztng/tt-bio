"""`bc2_cardproc`: the card-process split, without a card.

A fake seam stands behind a real `CardServer`; trajectory clients reach it over the real socket
and shared memory, from a thread and from a separate process.
"""
import ast
import multiprocessing as mp
import pathlib
import threading

import numpy as np
import pytest

from tt_bio import bc2_cardproc as C


class FakeSeam:
    """Output derived from input; tapes keyed by the slot the SERVER hands in."""

    def __init__(self):
        self.tapes, self.next = {}, 0
        self.slots = []

    def _primal(self, slot, x, mask, keep=None):
        self.slots.append(slot)
        return x * 2.0 + mask.sum()

    def _taped(self, slot, x, mask, keep=None):
        self.slots.append(slot)
        self.next += 1
        self.tapes[self.next] = (slot, np.array(x))
        return x * 2.0 + mask.sum(), np.int32(self.next)

    def _backward(self, slot, token, g):
        owner, x = self.tapes.pop(int(token))
        if owner != slot:
            raise RuntimeError(f"tape {int(token)} belongs to {owner!r}, not {slot!r}")
        return g * 2.0

    def refuse(self, n):
        raise MemoryError(f"the card refused {int(n)} tokens")

    def unpicklable(self):
        class Local(Exception):
            pass
        raise Local("local class")

    def big(self, n):
        return np.arange(n, dtype=np.float32), (np.ones((3, 5), np.bool_))


@pytest.fixture
def server(tmp_path):
    started = []

    def run(clients=1):
        seam = FakeSeam()
        srv = C.CardServer({"evo": seam}, str(tmp_path / f"card{len(started)}.sock"), clients=clients)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        started.append((srv, t))
        return srv, seam

    yield run
    for srv, t in started:
        srv.close()
        t.join(timeout=5)


def test_round_trip_is_bit_exact_for_every_dtype_and_none(server):
    srv, _ = server()
    cli = C.CardClient(srv.address)
    rng = np.random.default_rng(0)
    x = rng.standard_normal((7, 9, 3)).astype(np.float32)
    m = (rng.random((7,)) > 0.5).astype(np.float32)
    out = cli.call("evo", "_primal", "", x, m, None, slot_arg=True)
    assert out.dtype == np.float32 and np.array_equal(out, x * 2.0 + m.sum())
    a, b = cli.call("evo", "big", 1000)
    assert np.array_equal(a, np.arange(1000, dtype=np.float32)) and b.dtype == np.bool_ and b.all()
    cli.close()


def test_large_inputs_grow_both_segments_and_still_match(server):
    srv, _ = server()
    cli = C.CardClient(srv.address)
    small = np.ones((4, 4), np.float32)
    cli.call("evo", "_primal", "", small, np.zeros(1, np.float32), slot_arg=True)
    first = cli._req.name
    big = np.random.default_rng(1).standard_normal((640, 640, 3)).astype(np.float32)  # 4.9 MB
    out = cli.call("evo", "_primal", "", big, np.zeros(1, np.float32), slot_arg=True)
    assert cli._req.name != first and np.array_equal(out, big * 2.0)
    # The reply is a copy: the next call reusing the segment does not move it.
    keep = out.copy()
    cli.call("evo", "_primal", "", big[::-1].copy(), np.zeros(1, np.float32), slot_arg=True)
    assert np.array_equal(out, keep)
    cli.close()


def test_a_token_is_a_numpy_int32_and_routes_back_to_its_tape(server):
    srv, seam = server()
    cli = C.CardClient(srv.address)
    x = np.ones((3,), np.float32)
    y, tok = cli.call("evo", "_taped", "", x, np.zeros(1, np.float32), slot_arg=True)
    assert isinstance(tok, np.int32)
    g = cli.call("evo", "_backward", "", tok, np.full((3,), 0.5, np.float32), slot_arg=True)
    assert np.array_equal(g, np.ones(3, np.float32)) and not seam.tapes
    cli.close()


def test_one_client_keeps_its_slot_and_several_get_one_each(server):
    srv, seam = server(clients=1)
    cli = C.CardClient(srv.address)
    cli.call("evo", "_primal", "", np.ones(2, np.float32), np.zeros(1, np.float32), slot_arg=True)
    assert seam.slots == [""]      # solo: resident_blocks keeps main's unslotted ladder
    cli.close()

    srv2, seam2 = server(clients=2)
    a, b = C.CardClient(srv2.address), C.CardClient(srv2.address)
    _, ta = a.call("evo", "_taped", "", np.ones(2, np.float32), np.zeros(1, np.float32), slot_arg=True)
    _, tb = b.call("evo", "_taped", "", np.ones(2, np.float32), np.zeros(1, np.float32), slot_arg=True)
    assert seam2.slots == ["c0", "c1"]
    # A client cannot redeem the other's tape: the server, not the client, names the slot.
    with pytest.raises(RuntimeError, match="belongs to 'c1'"):
        a.call("evo", "_backward", "", tb, np.ones(2, np.float32), slot_arg=True)
    a.call("evo", "_backward", "", ta, np.ones(2, np.float32), slot_arg=True)
    a.close(); b.close()


def test_a_refusal_comes_back_a_memoryerror_and_unwraps_from_jax_text(server, monkeypatch):
    srv, _ = server()
    cli = C.CardClient(srv.address)
    with pytest.raises(MemoryError, match="refused 576 tokens") as got:
        cli.call("evo", "refuse", 576)
    with pytest.raises(C.CardProcessError, match="local class"):
        cli.call("evo", "unpicklable")
    # The server is still serving after both.
    assert cli.call("evo", "big", 2)[0].shape == (2,)
    B = pytest.importorskip("tt_bio.bindcraft2")
    wrapped = RuntimeError(f"INTERNAL: CpuCallback error ... {got.value} ...")
    assert B.unwrap_device_refusal(wrapped) is got.value
    cli.close()


def _client_proc(address, q):
    cli = C.CardClient(address)
    x = np.arange(12, dtype=np.float32).reshape(3, 4)
    outs = [cli.call("evo", "_primal", "", x + i, np.ones(2, np.float32), slot_arg=True)
            for i in range(20)]
    q.put(all(np.array_equal(o, (x + i) * 2.0 + 2.0) for i, o in enumerate(outs)))
    cli.close()


def test_clients_in_separate_processes_interleave_without_crossing(server):
    srv, _ = server(clients=2)
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    ps = [ctx.Process(target=_client_proc, args=(srv.address, q)) for _ in range(2)]
    for p in ps:
        p.start()
    assert [q.get(timeout=60), q.get(timeout=60)] == [True, True]
    for p in ps:
        p.join(timeout=30)
        assert p.exitcode == 0
    s = srv.summary()
    assert s["requests"] == 40 and s["by_call"]["evo._primal"]["n"] == 40


def test_every_seams_jax_face_reads_only_the_three_bodies():
    # `SeamProxy` borrows `as_jax` unchanged, which is sound only while it reads nothing else.
    src = pathlib.Path(C.__file__).with_name("bindcraft2.py").read_text()
    classes = {n.name: n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.ClassDef)}
    for name in ("EvoformerOnDevice", "StructureOnDevice", "ExtraMsaOnDevice", "TemplateOnDevice"):
        fn = next(f for f in classes[name].body if isinstance(f, ast.FunctionDef) and f.name == "as_jax")
        read = {a.attr for a in ast.walk(fn) if isinstance(a, ast.Attribute)
                and isinstance(a.value, ast.Name) and a.value.id == "self"}
        assert read <= {"_primal", "_taped", "_backward"}, (name, read)


class _JaxFace:
    """The seams' custom_vjp pattern, for a proxy test that needs JAX but not torch."""

    def as_jax(self, slot=""):
        import functools
        import jax
        import jax.numpy as jnp

        @jax.custom_vjp
        def f(x, mask):
            return jax.pure_callback(functools.partial(self._primal, slot),
                                     jax.ShapeDtypeStruct(x.shape, jnp.float32), x, mask)

        def fwd(x, mask):
            y, tok = jax.pure_callback(functools.partial(self._taped, slot),
                                       (jax.ShapeDtypeStruct(x.shape, jnp.float32),
                                        jax.ShapeDtypeStruct((), jnp.int32)), x, mask)
            return y, (tok, mask)

        def bwd(res, g):
            tok, mask = res
            return (jax.pure_callback(functools.partial(self._backward, slot),
                                      jax.ShapeDtypeStruct(g.shape, jnp.float32), tok, g),
                    jnp.zeros_like(mask))

        f.defvjp(fwd, bwd)
        return f


def test_a_proxy_seam_differentiates_through_the_card_process(server):
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    srv, seam = server()
    cli = C.CardClient(srv.address)
    f = C.SeamProxy(cli, "evo", _JaxFace).as_jax("")
    x = jnp.arange(6, dtype=jnp.float32)
    mask = jnp.ones(3, jnp.float32)
    np.testing.assert_array_equal(np.asarray(jax.jit(f)(x, mask)), np.arange(6) * 2.0 + 3.0)
    g = jax.grad(lambda x: f(x, mask).sum())(x)
    np.testing.assert_array_equal(np.asarray(g), np.full(6, 2.0))  # d sum(2x+c)/dx
    assert not seam.tapes
    cli.close()
