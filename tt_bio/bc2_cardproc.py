"""BindCraft 2 with the card in its own process: one card process per chip, N trajectory processes.

Why a process and not a thread. Two trajectories as threads of ONE process (`bench.py
--trajectories 2`, bets `concur` and `overlap`) hid 1 % of the wall: the thread that enqueues ttnn
is the serial resource, and host JAX and IPA run on that same GIL between dispatches. A
Tenstorrent chip opens in one process only (UMD's CHIP_IN_USE lock), so overlap across a GIL
boundary means one process owns the chip and serves the others.

The cut is the existing device seams. Each of `EvoformerOnDevice`, `StructureOnDevice`,
`ExtraMsaOnDevice` and `TemplateOnDevice` exposes `_primal / _taped / _backward(slot, ...)` and a
`jax.custom_vjp` face (`as_jax`) built ONLY from those three methods. A trajectory process holds
a `SeamProxy` in place of each seam: the same `as_jax`, with the three bodies replaced by a round
trip to the card process, which runs the real methods unchanged.

Transport. Headers go over a `multiprocessing.connection` socket; arrays never get pickled. Each
client owns a request `SharedMemory` it grows on demand; the server owns one reply
`SharedMemory` per client and grows it likewise. A grown segment travels by name in the next
header and the receiver re-attaches. Each side unlinks only what it created.

Copies. Client: one copy in (JAX's array into the request segment), one copy out (reply segment
into a fresh array, because JAX may alias a callback's result on CPU and the segment is reused).
Server: large inputs are read-only VIEWS of the request segment, which is safe because every
seam reads its arrays through `_host_view`/`_into`, which copy out (bindcraft2 `_host_view`
docstring); small ones (< `VIEW_MIN_BYTES`) are copied, which covers masks and keeps whose
readers are not under that contract. Outputs are written once into the reply segment.

Scheduling. One dispatch thread on the server serves the ready requests oldest-first by the
client's send stamp. Each client has at most one request in flight (its stub holds a lock), so
this is FIFO over clients. Every request records `queue_s` (ready to served), `handler_s`,
`bytes_in`, `bytes_out` into the server's stats and an optional JSONL log.

Errors. A handler's exception goes back as its text plus, when it pickles, the object. A
`MemoryError` (the device refusal) is re-registered in the CLIENT's `bindcraft2._REFUSALS_RAISED`
before it is raised, so `unwrap_device_refusal` matches it out of JAX's stringified wrapper
exactly as it does in-process.

Off unless `TT_BIO_BC2_CARDPROC=1`; nothing in the default path imports this module.
"""
from __future__ import annotations

import contextlib
import json
import os
import pickle
import threading
import time
from multiprocessing import connection
from multiprocessing.shared_memory import SharedMemory

import numpy as np

ENABLED = os.environ.get("TT_BIO_BC2_CARDPROC", "0") == "1"
AUTHKEY = os.environ.get("TT_BIO_BC2_CARDPROC_KEY", "bc2-cardproc").encode()
ALIGN = 64
MIN_SEGMENT = 1 << 20
VIEW_MIN_BYTES = 1 << 20


class CardProcessError(RuntimeError):
    """A card-side exception that did not survive pickling, carried as its text."""


# ---------------------------------------------------------------------------------- segments

def _attach(name: str) -> SharedMemory:
    # Attaching must not register with the resource tracker: the creator owns the unlink, and a
    # tracked attach unlinks the creator's segment when the attaching process exits.
    try:
        return SharedMemory(name=name, track=False)          # Python >= 3.13
    except TypeError:
        from multiprocessing import resource_tracker
        shm = SharedMemory(name=name)
        if shm._name in _CREATED:      # created in this process: its registration is the owner's
            return shm
        with contextlib.suppress(Exception):
            resource_tracker.unregister(shm._name, "shared_memory")
        return shm


_CREATED: set = set()


class _Segment:
    """A shared segment this side created and grows by doubling. `name` changes when it grows."""

    def __init__(self, nbytes: int = MIN_SEGMENT):
        self.shm = self._new(max(int(nbytes), MIN_SEGMENT))

    @staticmethod
    def _new(size: int) -> SharedMemory:
        shm = SharedMemory(create=True, size=size)
        _CREATED.add(shm._name)
        return shm

    @property
    def name(self) -> str:
        return self.shm.name

    def ensure(self, nbytes: int) -> None:
        if nbytes <= self.shm.size:
            return
        size = self.shm.size
        while size < nbytes:
            size *= 2
        self.close()
        self.shm = self._new(size)

    def close(self) -> None:
        with contextlib.suppress(Exception):
            self.shm.close()
        with contextlib.suppress(FileNotFoundError):
            self.shm.unlink()
        _CREATED.discard(self.shm._name)


def _layout(values) -> "tuple[list, int]":
    """Descriptors for `values` and the bytes their arrays take, 64-aligned, in order."""
    desc, off = [], 0
    for v in values:
        if v is None:
            desc.append(("none",))
        elif isinstance(v, np.generic):
            desc.append(("scalar", v.dtype.str, v.item()))
        elif isinstance(v, (bool, int, float, str)):
            desc.append(("py", v))
        else:
            a = np.asarray(v)
            desc.append(("arr", off, a.shape, _dtname(a.dtype)))
            off += -(-a.nbytes // ALIGN) * ALIGN
    return desc, off


def _dtname(dt: np.dtype) -> str:
    # ml_dtypes' bfloat16 reports `.str` as an opaque void ('<V2'); its name round-trips instead.
    return dt.name if dt.kind == "V" and dt.names is None else dt.str


def _dtype(s: str) -> np.dtype:
    try:
        dt = np.dtype(s)
    except TypeError:
        import ml_dtypes
        return np.dtype(getattr(ml_dtypes, s))
    return dt


def _write(buf, desc, values) -> int:
    n = 0
    for d, v in zip(desc, values):
        if d[0] == "arr":
            a = np.asarray(v)
            dst = np.ndarray(d[2], _dtype(d[3]), buffer=buf, offset=d[1])
            np.copyto(dst, a, casting="no")
            n += a.nbytes
    return n


def _read(buf, desc, *, copy: bool) -> list:
    out = []
    for d in desc:
        if d[0] == "none":
            out.append(None)
        elif d[0] == "scalar":
            out.append(np.dtype(d[1]).type(d[2]))
        elif d[0] == "py":
            out.append(d[1])
        else:
            dt = _dtype(d[3])
            view = np.ndarray(d[2], dt, buffer=buf, offset=d[1])
            if copy or view.nbytes < VIEW_MIN_BYTES:
                out.append(view.copy())
            else:
                view.flags.writeable = False
                out.append(view)
    return out


# ---------------------------------------------------------------------------------- server

class CardServer:
    """Serve `modules[name].method(*args)` for every connected client, one request at a time.

    `context(server_slot)` wraps each call (the real factory binds `duotraj`'s slot there).
    `slot_of(client, slot)` names a client's trajectory on the card: with one client the slot
    passes through unchanged, so a solo trajectory keeps `resident_blocks`' unslotted ladder
    exactly as main does; with several, each client is its own slot `c<i>[/<slot>]`.
    """

    def __init__(self, modules: dict, address, *, authkey: bytes = AUTHKEY, clients: int = 1,
                 context=None, log_path: str | None = None):
        self.modules = modules
        self.clients = clients
        self.context = context or (lambda slot: contextlib.nullcontext())
        self.listener = connection.Listener(address, authkey=authkey)
        self.address = self.listener.address
        self.stats: list[dict] = []
        self._log = open(log_path, "a") if log_path else None
        self._conns: dict = {}           # conn -> client id
        self._reply: dict = {}           # client id -> _Segment
        self._req: dict = {}             # client id -> attached SharedMemory
        self._lock = threading.Lock()
        self._wake_r, self._wake_w = connection.Pipe(duplex=False)
        self._joined = 0
        self._left = 0
        self._stop = False
        self.busy_s = 0.0
        self.t0 = time.perf_counter()

    def slot_of(self, cid: int, slot: str) -> str:
        if self.clients == 1:
            return slot
        return f"c{cid}/{slot}" if slot else f"c{cid}"

    def _accept(self):
        while not self._stop:
            try:
                conn = self.listener.accept()
            except OSError:
                return
            with self._lock:
                cid = self._joined
                self._joined += 1
                self._conns[conn] = cid
                self._reply[cid] = _Segment()
            conn.send(("hello", cid))
            self._wake_w.send(b"")

    def serve_forever(self, *, exit_when_done: bool = True) -> None:
        threading.Thread(target=self._accept, name="cardproc-accept", daemon=True).start()
        try:
            while not self._stop:
                with self._lock:
                    conns = list(self._conns)
                ready = connection.wait(conns + [self._wake_r], timeout=1.0)
                t_ready = time.perf_counter()
                if self._wake_r in ready:
                    while self._wake_r.poll():
                        self._wake_r.recv()
                msgs = []
                for c in ready:
                    if c is self._wake_r:
                        continue
                    try:
                        msgs.append((c, c.recv()))
                    except (EOFError, OSError):
                        self._drop(c)
                msgs.sort(key=lambda cm: cm[1].get("t_send", 0.0))
                for c, msg in msgs:
                    self._handle(c, msg, t_ready)
                if exit_when_done and self._left and self._left >= self.clients and not self._conns:
                    break
        finally:
            self.close()

    def _drop(self, conn) -> None:
        with self._lock:
            cid = self._conns.pop(conn, None)
        if cid is None:
            return
        self._left += 1
        with contextlib.suppress(Exception):
            conn.close()
        seg = self._reply.pop(cid, None)
        if seg:
            seg.close()
        shm = self._req.pop(cid, None)
        if shm:
            with contextlib.suppress(Exception):
                shm.close()

    def _req_buf(self, cid: int, name: str):
        shm = self._req.get(cid)
        if shm is None or shm.name != name:
            if shm is not None:
                with contextlib.suppress(BufferError):   # a handler kept a view: leak the map
                    shm.close()
            shm = self._req[cid] = _attach(name)
        return shm.buf

    def _handle(self, conn, msg: dict, t_ready: float) -> None:
        cid = self._conns.get(conn)
        kind = msg.get("kind")
        if kind == "bye":
            conn.send({"ok": True})
            self._drop(conn)
            return
        if kind == "stats":
            conn.send({"ok": True, "stats": self.summary()})
            return
        t0 = time.perf_counter()
        args = []
        try:
            args = _read(self._req_buf(cid, msg["shm"]), msg["desc"], copy=False) if msg["desc"] else []
            slot = ""
            if msg.get("slot_arg"):
                slot = self.slot_of(cid, args[0] or "")
                args[0] = slot
            target = self.modules[msg["target"]]
            with self.context(slot):
                out = getattr(target, msg["method"])(*args)
            single = not isinstance(out, tuple)
            values = [out] if single else list(out)
            desc, need = _layout(values)
            seg = self._reply[cid]
            seg.ensure(need)
            nout = _write(seg.shm.buf, desc, values)
            del out, values
            reply = {"ok": True, "desc": desc, "single": single, "shm": seg.name}
        except BaseException as exc:                                       # noqa: BLE001
            nout = 0
            try:
                blob = pickle.dumps(exc)
            except Exception:                                              # noqa: BLE001
                blob = None
            reply = {"ok": False, "text": f"{type(exc).__name__}: {exc}", "exc": blob}
        finally:
            del args
        t1 = time.perf_counter()
        rec = {"client": cid, "target": msg.get("target"), "method": msg.get("method"),
               "queue_s": t0 - t_ready, "handler_s": t1 - t0, "ok": reply["ok"],
               "bytes_in": msg.get("nbytes", 0), "bytes_out": nout}
        self.busy_s += t1 - t0
        self.stats.append(rec)
        if self._log:
            self._log.write(json.dumps({"ev": "cardreq", "t": time.time(), **rec}) + "\n")
            self._log.flush()
        reply["handler_s"] = rec["handler_s"]
        conn.send(reply)

    def summary(self) -> dict:
        wall = time.perf_counter() - self.t0
        by = {}
        for r in self.stats:
            k = f"{r['target']}.{r['method']}"
            b = by.setdefault(k, {"n": 0, "handler_s": 0.0, "bytes_in": 0, "bytes_out": 0})
            b["n"] += 1
            b["handler_s"] += r["handler_s"]
            b["bytes_in"] += r["bytes_in"]
            b["bytes_out"] += r["bytes_out"]
        return {"wall_s": wall, "busy_s": self.busy_s, "busy_frac": self.busy_s / wall if wall else 0.0,
                "requests": len(self.stats), "by_call": by}

    def close(self) -> None:
        self._stop = True
        with contextlib.suppress(Exception):
            self.listener.close()
        for c in list(self._conns):
            self._drop(c)
        if self._log:
            self._log.close()
            self._log = None


# ---------------------------------------------------------------------------------- client

class CardClient:
    """One trajectory process's line to the card process. Thread-safe; one request in flight."""

    def __init__(self, address, *, authkey: bytes = AUTHKEY):
        self.conn = connection.Client(address, authkey=authkey)
        hello, self.cid = self.conn.recv()
        assert hello == "hello"
        self._req = _Segment()
        self._reply: SharedMemory | None = None
        self._lock = threading.Lock()
        self.wait_s = 0.0
        self.calls = 0

    def _reply_buf(self, name: str):
        if self._reply is None or self._reply.name != name:
            if self._reply is not None:
                self._reply.close()
            self._reply = _attach(name)
        return self._reply.buf

    def call(self, target: str, method: str, *args, slot_arg: bool = False):
        with self._lock:
            desc, need = _layout(args)
            self._req.ensure(need)
            nbytes = _write(self._req.shm.buf, desc, args)
            t = time.perf_counter()
            self.conn.send({"kind": "call", "target": target, "method": method, "desc": desc,
                            "shm": self._req.name, "slot_arg": slot_arg, "nbytes": nbytes,
                            "t_send": time.time()})
            reply = self.conn.recv()
            self.wait_s += time.perf_counter() - t
            self.calls += 1
            if not reply["ok"]:
                raise _rebuild(reply)
            out = _read(self._reply_buf(reply["shm"]), reply["desc"], copy=True)
        return out[0] if reply["single"] else tuple(out)

    def stats(self) -> dict:
        with self._lock:
            self.conn.send({"kind": "stats"})
            return self.conn.recv()["stats"]

    def close(self) -> None:
        with self._lock, contextlib.suppress(Exception):
            self.conn.send({"kind": "bye"})
            self.conn.recv()
        with contextlib.suppress(Exception):
            self.conn.close()
        if self._reply is not None:
            with contextlib.suppress(Exception):
                self._reply.close()
            self._reply = None
        self._req.close()


def _rebuild(reply: dict) -> BaseException:
    exc = None
    if reply.get("exc"):
        with contextlib.suppress(Exception):
            exc = pickle.loads(reply["exc"])
    if exc is None:
        return CardProcessError(reply["text"])
    if isinstance(exc, MemoryError):
        # So `unwrap_device_refusal` finds it behind JAX's stringified wrapper, as in-process.
        with contextlib.suppress(Exception):
            from tt_bio import bindcraft2 as B
            with B._REFUSALS_LOCK:
                B._REFUSALS_RAISED.append(exc)
    return exc


# ---------------------------------------------------------------------------------- proxies

class Remote:
    """`Remote(client, "pool").use(name)` runs `modules["pool"].use(name)` on the card process."""

    def __init__(self, client: CardClient, target: str):
        self._client, self._target = client, target

    def __getattr__(self, method):
        if method.startswith("__"):
            raise AttributeError(method)
        return lambda *a: self._client.call(self._target, method, *a)


class SeamProxy:
    """A device seam whose three bodies run on the card process, with the seam's own JAX face.

    `cls.as_jax` is borrowed unchanged: it reads only `self._primal`, `self._taped` and
    `self._backward`, so the `custom_vjp`, dtype casts and cotangent rules are the shipped ones.
    """

    def __init__(self, client: CardClient, target: str, cls):
        self._client, self._target, self._cls = client, target, cls

    def _primal(self, slot, *args):
        return self._client.call(self._target, "_primal", slot, *args, slot_arg=True)

    def _taped(self, slot, *args):
        return self._client.call(self._target, "_taped", slot, *args, slot_arg=True)

    def _backward(self, slot, *args):
        return self._client.call(self._target, "_backward", slot, *args, slot_arg=True)

    def as_jax(self, slot: str = ""):
        return self._cls.as_jax(self, slot)

    @property
    def remote(self) -> Remote:
        """Any other method of the card-side seam, called explicitly (never by attribute read)."""
        return Remote(self._client, self._target)


# ---------------------------------------------------------------------------------- card side

#: `predictor` keywords the card process builds from. `trunk` is not one: a client that reaches
#: the card process is by definition on the device trunk.
PREDICTOR_KEYS = ("card", "checkpoints", "resident", "blocks", "recompute", "memory", "extra_msa",
                  "template", "exact", "fast", "trace", "structure")


def build_modules(**kw) -> "tuple[dict, dict, contextlib.ExitStack]":
    """The card half of `bindcraft2.predictor(trunk="device", **kw)`: everything that touches ttnn.

    Mirrors `predictor` line for line up to the `with`: the chip opens on THIS thread (the
    server's dispatch thread is the main thread, which is also where the close at exit runs),
    one `TrunkPool`, the four seams sharing one `_Memory`, and `StructureOnDevice(evo)` so the
    Evoformer's final pair stays on card for the structure module exactly as in-process. The
    process-wide levers that change which kernels run (`exact_training`, `block_traces`,
    `fast_round`) are entered here and stay entered for the life of the server; the JAX splices
    are the trajectory's and are entered there (`remote_predictor`).
    """
    from tt_bio import bindcraft2 as B
    kw = {k: v for k, v in kw.items() if v is not None or k in ("fast", "trace", "structure")}
    exact = bool(kw.get("exact", False))
    if kw.get("card") is not None:
        B.pin_card(kw["card"])
    from tt_bio import autograd
    from tt_bio.tenstorrent import get_device
    trace = kw.get("trace")
    traced = autograd.TRACE_RECOMPUTE or autograd.TRACE_FORWARD if trace is None else trace
    get_device(trace="bc2" if traced else None)
    template = kw.get("template", True)
    pool = B.TrunkPool(kw.get("checkpoints"), resident=kw.get("resident"), template=template)
    mem = B._Memory(kw.get("memory", "auto"))
    recompute = kw.get("recompute", True)
    evo = B.EvoformerOnDevice(pool, blocks=kw.get("blocks", B.EVOFORMER_BLOCKS),
                              recompute=recompute, memory=mem)
    extra = B.ExtraMsaOnDevice(pool, recompute=recompute, memory=mem) if kw.get("extra_msa", True) else None
    tmpl = B.TemplateOnDevice(pool, recompute=recompute, memory=mem) if template else None
    fast = kw.get("fast")
    fast = not exact if fast is None else fast
    structure = kw.get("structure")
    if structure is None:
        from tt_bio.tenstorrent import is_wormhole
        structure = fast and not is_wormhole()
    sm = B.StructureOnDevice(evo) if structure else None
    stack = contextlib.ExitStack()
    stack.enter_context(autograd.exact_training(exact))
    if trace is not None:
        stack.enter_context(autograd.block_traces(trace))
    armed = stack.enter_context(B.fast_round()) if fast else None
    modules = {"evoformer": evo}
    if extra is not None:
        modules["extra_msa"] = extra
    if tmpl is not None:
        modules["template"] = tmpl
    if sm is not None:
        modules["structure"] = sm
    modules["pool"] = _PoolFace(pool, modules, mem)
    info = {"blocks": evo.blocks, "exact": exact, "extra_msa": extra is not None,
            "template": tmpl is not None, "structure": sm is not None,
            "fast": {k: str(v) for k, v in (armed or {}).items()}}
    return modules, info, stack


class _PoolFace:
    """What the trajectory side reads off the pool, answered card side. Strings in, JSON out."""

    def __init__(self, pool, modules: dict, memory=None):
        self.pool, self.modules, self.memory = pool, modules, memory

    def require(self, names_json: str) -> str:
        self.pool.require(json.loads(names_json))
        return json.dumps({"paths": list(self.pool.paths), "absent": dict(self.pool.absent)})

    def use(self, slot: str, name: str) -> None:
        # The server bound `duotraj`'s slot to `slot` around this call, which is what `use` keys on.
        self.pool.use(name)

    def extra_blocks(self, slot: str) -> int:
        return int(self.pool.current.extra_blocks)

    def counters(self) -> str:
        out = {k: dict(getattr(m, "calls", {}) or {}) for k, m in self.modules.items() if k != "pool"}
        out["selections"] = dict(getattr(self.pool, "selections", {}) or {})
        if self.memory is not None:
            out["memory_used"] = {str(k): v for k, v in self.memory.used.items()}
        return json.dumps(out, default=str)


class CardHost:
    """Module "card": builds the predictor on the first client's `configure`, once per process.

    Every client must ask for the same predictor; a second, different one is refused rather than
    silently served on the first one's configuration.
    """

    def __init__(self, server_modules: dict, builder=build_modules):
        self._modules, self._builder = server_modules, builder
        self._kw = None
        self._info = None
        self.stack = contextlib.ExitStack()

    def configure(self, kw_json: str) -> str:
        kw = json.loads(kw_json)
        if self._kw is None:
            modules, info, stack = self._builder(**kw)
            self.stack.enter_context(stack)
            self._modules.update(modules)
            self._kw, self._info = kw, info
        elif kw != self._kw:
            raise ValueError(f"card process already built predictor({self._kw}); a client asked "
                             f"for predictor({kw})")
        return json.dumps(self._info)


def _bind_slot(slot: str):
    from tt_bio import duotraj
    return duotraj.trajectory(slot)


def serve(address, *, clients: int = 1, log_path: str | None = None, builder=build_modules) -> dict:
    """Run a card server until every one of `clients` has said goodbye. Returns its summary."""
    modules: dict = {}
    host = CardHost(modules, builder)
    modules["card"] = host
    server = CardServer(modules, address, clients=clients, context=_bind_slot, log_path=log_path)
    try:
        server.serve_forever()
    finally:
        host.stack.close()
    return server.summary()


# ---------------------------------------------------------------------------------- trajectory side

class PoolProxy:
    """The trajectory side's `TrunkPool`: `require/holds/paths/absent/use/current.extra_blocks`.

    Names and routes are decided trajectory side (`_route_by_family`) from what the card pool
    resolved; `use` is forwarded with this thread's slot, cached so a repeat selection of the same
    checkpoint by the same trajectory costs no round trip.
    """

    def __init__(self, client: CardClient):
        self._client = client
        self.paths: dict = {}
        self.absent: dict = {}
        self.selections: dict = {}
        self._sent: dict = {}

    def require(self, names) -> None:
        got = json.loads(self._client.call("pool", "require", json.dumps(sorted(names))))
        self.paths = dict.fromkeys(got["paths"])
        self.absent = dict(got["absent"])

    @property
    def names(self) -> tuple:
        return tuple(self.paths)

    def __len__(self) -> int:
        return len(self.paths)

    def __contains__(self, name) -> bool:
        return name in self.paths

    def holds(self, name: str) -> bool:
        return name in self.paths

    def use(self, name: str) -> None:
        from tt_bio import duotraj
        if name not in self.paths:
            raise KeyError(f"{name!r} is not in the trunk pool {self.names}")
        slot = duotraj.slot()
        if self._sent.get(slot) != name:
            self._client.call("pool", "use", slot, name, slot_arg=True)
            self._sent[slot] = name
        self.selections[name] = self.selections.get(name, 0) + 1

    @property
    def current(self):
        from types import SimpleNamespace
        from tt_bio import duotraj
        return SimpleNamespace(extra_blocks=self._client.call(
            "pool", "extra_blocks", duotraj.slot(), slot_arg=True))


def _counters(client: CardClient) -> dict:
    return json.loads(client.call("pool", "counters"))


def _seam_proxies(client: CardClient, info: dict):
    """Stand-ins for the four seams with exactly the attributes the JAX splices read.

    `evoformer_on_device`: `evo.host_only`, `evo.blocks`, `evo.as_jax`; `extra.as_jax`,
    `extra.pool.current.extra_blocks`, `extra.swapped`. `template_on_device`: `tmpl.as_jax`,
    `tmpl.seen`, `evo.host_only`. `structure_on_device`: `sm.as_jax`, `sm.evo.host_only`. The
    design model's `_route`: `installed().on_host(name)`. `calls` reads the card's counters.
    `host_only` is trace-time state of THIS process and stays local: the card never reads it.
    """
    from tt_bio import bindcraft2 as B
    pool = PoolProxy(client)

    class _Counted(SeamProxy):
        _key = ""

        @property
        def calls(self) -> dict:
            return _counters(self._client).get(self._key, {})

    class EvoProxy(_Counted):
        _key = "evoformer"
        on_host = B.EvoformerOnDevice.on_host

        def __init__(self):
            super().__init__(client, "evoformer", B.EvoformerOnDevice)
            self.pool, self.blocks = pool, int(info["blocks"])
            self.host_only, self.host_folds = False, {}

    class ExtraProxy(_Counted):
        _key = "extra_msa"

        def __init__(self):
            super().__init__(client, "extra_msa", B.ExtraMsaOnDevice)
            self.pool, self.swapped, self.mask_seen = pool, [], {}

    class TemplateProxy(_Counted):
        _key = "template"

        def __init__(self):
            super().__init__(client, "template", B.TemplateOnDevice)
            self.pool, self.seen = pool, {}

    class StructureProxy(_Counted):
        _key = "structure"

        def __init__(self, evo):
            super().__init__(client, "structure", B.StructureOnDevice)
            self.evo = evo

    evo = EvoProxy()
    extra = ExtraProxy() if info["extra_msa"] else None
    tmpl = TemplateProxy() if info["template"] else None
    sm = StructureProxy(evo) if info["structure"] else None
    return pool, evo, extra, tmpl, sm


def address() -> "str | None":
    """Where the card process listens, or None when the trunk runs in-process (the default)."""
    if os.environ.get("TT_BIO_BC2_CARDPROC", "0") != "1":
        return None
    return os.environ.get("TT_BIO_BC2_CARDPROC_ADDR") or None


@contextlib.contextmanager
def remote_predictor(addr, **kw):
    """`bindcraft2.predictor(trunk="device", **kw)` with every ttnn call in the card process.

    The trajectory process opens no device and imports no ttnn. It enters the same JAX splices
    `predictor` does, in the same order, around the same `_factory`, with the seams replaced by
    proxies; the card process builds the predictor from the same keywords (`CardHost`).
    """
    from tt_bio import bindcraft2 as B
    bad = sorted(set(kw) - set(PREDICTOR_KEYS))
    if bad:
        raise TypeError(f"remote_predictor: unknown predictor keywords {bad}")
    try:
        json.dumps(kw)
    except TypeError as exc:
        raise TypeError("TT_BIO_BC2_CARDPROC=1 sends the predictor keywords to the card process "
                        "as JSON; pass checkpoints as a path or {name: path}, not a TrunkPool") from exc
    client = CardClient(addr)
    try:
        info = json.loads(client.call("card", "configure", json.dumps(kw, sort_keys=True)))
        pool, evo, extra, tmpl, sm = _seam_proxies(client, info)
        with B.refusals_unwrapped(), \
                B.evoformer_on_device(evo, extra), \
                B.template_on_device(tmpl, evo), B.structure_on_device(sm), \
                B.ipa_rewrites(B.IPA_POINT_EINSUM, B.IPA_DIST_REMAT), \
                B.untaped_recycles(B.UNTAPED_RECYCLES):
            build = B._factory(trunk="device", pool=pool, evoformer=evo, extra_msa=extra,
                               template=tmpl, exact=info["exact"])
            build.fast = info["fast"]
            build.memory = None
            build.structure = sm
            build.cardproc = client
            yield build
    finally:
        client.close()


# ---------------------------------------------------------------------------------- CLI

def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="python -m tt_bio.bc2_cardproc")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve", help="own the chip and serve N BindCraft 2 trajectory processes")
    s.add_argument("--addr", required=True, help="AF_UNIX socket path the trajectories connect to")
    s.add_argument("--clients", type=int, default=1)
    s.add_argument("--log", default=None, help="JSONL: one ev=cardreq per request, ev=cardsum at exit")
    s.add_argument("--chip", type=int, default=None,
                   help="UMD index; applies the serving worker's TT environment as bench.py does")
    s.add_argument("--share", type=int, default=None, help="host thread cap share (bench.py --share)")
    a = ap.parse_args(argv)
    if a.chip is not None:
        from tt_bio import runtime
        from tt_bio import worker as W
        from tt_bio.host_controller import worker_payload
        if a.share:
            os.environ.update(runtime.host_thread_cap_env(a.share, None))
        W._apply_tt_environment(worker_payload(
            runtime.build_local_workers("tenstorrent", [object()], [a.chip])[0]))
        W._bind_host_threads()
    with contextlib.suppress(FileNotFoundError):
        os.unlink(a.addr)
    t0 = time.time()
    summary = serve(a.addr, clients=a.clients, log_path=a.log)
    line = json.dumps({"ev": "cardsum", "t": time.time(), "t_start": t0, "clients": a.clients,
                       "pid": os.getpid(), **summary})
    if a.log:
        with open(a.log, "a") as f:
            f.write(line + "\n")
    print(line, flush=True)
    # Leave the way bench.py does (`end()` -> os._exit), skipping interpreter teardown of ttnn
    # objects, so the card half exits exactly as the in-process arm it is compared with.
    os._exit(0)


if __name__ == "__main__":
    raise SystemExit(main())
