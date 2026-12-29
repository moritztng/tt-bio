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
            desc.append(("arr", off, a.shape, a.dtype.str))
            off += -(-a.nbytes // ALIGN) * ALIGN
    return desc, off


def _write(buf, desc, values) -> int:
    n = 0
    for d, v in zip(desc, values):
        if d[0] == "arr":
            a = np.asarray(v)
            dst = np.ndarray(d[2], np.dtype(d[3]), buffer=buf, offset=d[1])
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
            dt = np.dtype(d[3])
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
