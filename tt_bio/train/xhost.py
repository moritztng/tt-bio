"""The cross-host leg of the shared-directory all-reduce: same protocol, longer wire.

``tt_bio/train/hostreduce.py`` is a rendezvous over a directory. Every rank writes its file,
waits for the others to appear, and sums them in rank order. On one box that directory is
``/dev/shm`` and the exchange is a memcpy. Across two boxes there is no shared directory, so
this module gives each host its OWN copy of the rendezvous and pushes every file that lands in
it to the other hosts. The protocol above the transport does not change: a rank still writes,
still waits for ``world`` files, still sums 0..world-1. That is deliberate, and it is why the
per-rank master hashes stay bit-identical across a host boundary -- the reduction order is a
property of the protocol, not of the wire.

**One ssh process per peer host, for the life of the run.** A fresh ssh per transfer pays a
handshake per step. The orchestrator's probe measured 1.87-2.02 s for a 28,446,060 B exchange
with a handshake each time; the persistent channel here removes that term. The receiver is a
stdlib program fed through stdin, so a peer needs python3 and nothing else -- no wheel to
install on the far host, no launcher, no daemon to leave running.

**Frames are ``<op> <nbytes> <name>``.** ``put`` is written to a temporary name and renamed into
place, because the reader on the far side polls for existence and would otherwise load a
half-written array as a valid one. ``rm`` retires a file, which matters more here than it looks:
a rank retires its own previous-step file locally, and without the same retirement crossing the
wire every peer accumulates 28.4 MB per rank per step until /dev/shm is gone.

**A peer that dies fails the run, it does not degrade it.** If the ssh channel drops, the next
publish raises. The alternative -- carrying on locally -- is the diverging-replica failure the
hash check exists to catch, arrived at deliberately.
"""

from __future__ import annotations

import atexit
import concurrent.futures
import ctypes
import errno
import hashlib
import json
import multiprocessing as _mp
import os
import queue
import shlex
import shutil
import socket
import struct
import subprocess
import sys
import threading
import time
from multiprocessing import shared_memory as _shm
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Sequence

import numpy as np

__all__ = ["parse_rendezvous", "SshPeers", "PEER_SEP", "local_clean",
           "RingPeerError", "ElasticEvictedError", "ElasticMinHostsError",
           "TcpRingAllReduce", "AsyncRingReducer", "SubprocessRingReducer",
           "ElasticRingReducer", "ElasticShardTracker",
           "parse_host_ring", "parse_bind_addr", "reduce_named_arrays",
           "sync_step_finite", "sync_step_finite_vec", "sync_step_commit",
           "compute_elastic_grad_scale", "compute_elastic_examples"]


class RingPeerError(ConnectionError):
    """Peer hang, timeout, or disconnect on a cross-host ring op (recoverable via elastic shrink)."""


class ElasticEvictedError(RuntimeError):
    """Raised on a host deterministically evicted from an elastic ring (e.g. solo NaN culprit)."""


class ElasticMinHostsError(RuntimeError):
    """Raised when surviving hosts fall below ``min_healthy_galaxies`` during elastic shrink."""


def _is_peer_error(exc: BaseException) -> bool:
    return isinstance(exc, (RingPeerError, ConnectionError, TimeoutError, socket.timeout, EOFError, OSError))


def _classify_peer_error(exc: BaseException) -> str:
    msg = str(exc).lower()
    if isinstance(exc, (TimeoutError, socket.timeout)) or "timed out" in msg or "timeout" in msg:
        return "peer_timeout"
    return "peer_disconnect"

#: Separates the rendezvous directory from the peer hosts that mirror it:
#: ``/dev/shm/abb3-dp+ttuser@tt-quietbox2``. In the argument rather than the environment, and
#: rather than a file inside the rendezvous, because the supervisor deletes that directory
#: before every restart -- a peer list living there would vanish on the first watchdog reset and
#: the resumed world would wait for files nobody was sending.
PEER_SEP = "+"

_RECEIVER = r"""
import os, sys
from pathlib import Path
root = Path(sys.argv[1])
inp = sys.stdin.buffer
while True:
    header = inp.readline()
    if not header:
        break
    op, size, name = header.decode().rstrip("\n").split(" ", 2)
    size = int(size)
    if ".." in name.split("/"):
        raise SystemExit("refusing a name that escapes the rendezvous: " + name)
    dest = root / name if name else root
    if op == "put":
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.parent / ("." + dest.name + ".xhost")
        left = size
        with open(tmp, "wb") as fh:
            while left:
                chunk = inp.read(min(1 << 22, left))
                if not chunk:
                    raise SystemExit("truncated frame for " + name)
                fh.write(chunk)
                left -= len(chunk)
        os.replace(tmp, dest)
    elif op == "rm":
        try:
            dest.unlink()
        except FileNotFoundError:
            pass
    elif op == "rmtree":
        import shutil
        shutil.rmtree(dest, ignore_errors=True)
    else:
        raise SystemExit("unknown op " + op)
"""


def parse_rendezvous(spec) -> tuple:
    """``dir[+peer[,peer...]]`` -> ``(Path(dir), [peer, ...])``.

    A plain path parses to itself and no peers, so the single-host case reaches exactly the
    code it reached before this module existed.
    """
    head, sep, tail = str(spec).partition(PEER_SEP)
    peers = [p for p in tail.split(",") if p] if sep else []
    return Path(head), peers


def _ssh_argv(dest: str, root: Path) -> list:
    """ssh hands everything after the destination to a remote SHELL, joined by spaces.

    So the receiver is quoted into ONE argument here. Passing it as separate argv entries looks
    right and is not: the far shell re-splits the program on whitespace and python exits 2 on
    the fragment it gets.
    """
    remote = " ".join(shlex.quote(x) for x in
                      ["python3", "-u", "-c", _RECEIVER, str(root)])
    return ["ssh", "-o", "BatchMode=yes", "-o", "ServerAliveInterval=30",
            "-o", "ServerAliveCountMax=3", dest, remote]


def _local_argv(dest: str, root: Path) -> list:
    """The same receiver with no wire in front of it, which is how the frames get tested.

    A test that mocks the transport tests the mock. This runs the real receiver program over a
    real pipe and only leaves out ssh, so a malformed frame or a missing rename fails here
    rather than on the far host in the middle of a run.
    """
    return [sys.executable, "-u", "-c", _RECEIVER, str(root)]


class _Peer:
    """One persistent ssh channel, with a writer thread so the sends overlap the barrier.

    The queue is bounded: a link slower than the step would otherwise let the sender run ahead
    and buffer a gradient per step in memory. Bounded means the rank blocks instead, which is
    the honest behaviour -- the run is then link-bound and the step time says so.
    """

    def __init__(self, dest: str, root: Path, *, depth: int = 2, argv=_ssh_argv):
        self.dest = dest
        self.proc = subprocess.Popen(argv(dest, root), stdin=subprocess.PIPE,
                                     stdout=subprocess.DEVNULL, stderr=sys.stderr)
        self.q: queue.Queue = queue.Queue(maxsize=depth)
        self.error = None
        self.sent = 0
        self.thread = threading.Thread(target=self._pump, daemon=True)
        self.thread.start()

    def _pump(self) -> None:
        while True:
            item = self.q.get()
            if item is None:
                break
            op, name, blob = item
            try:
                size = len(blob) if blob is not None else 0
                self.proc.stdin.write(f"{op} {size} {name}\n".encode())
                if blob is not None:
                    self.proc.stdin.write(blob)
                    self.sent += size
                self.proc.stdin.flush()
            except (BrokenPipeError, OSError, ValueError) as e:
                self.error = RuntimeError(
                    f"the channel to {self.dest} is gone ({e}); ssh exited "
                    f"{self.proc.poll()}. A rank on that host is unreachable, so this world "
                    f"cannot complete a step -- the supervisor restarts all ranks together")
                break
        # Drain whatever is left so a blocked producer is released rather than deadlocked on a
        # dead channel: it raises on its next publish, which is where the error belongs.
        while True:
            try:
                self.q.get_nowait()
            except queue.Empty:
                return

    def publish(self, op: str, name: str, blob) -> None:
        if self.error is not None:
            raise self.error
        self.q.put((op, name, blob))
        if self.error is not None:
            raise self.error

    def close(self) -> None:
        try:
            self.q.put(None, timeout=5.0)
            self.thread.join(timeout=30.0)
            if self.proc.stdin is not None:
                self.proc.stdin.close()
            self.proc.wait(timeout=30.0)
        except Exception:
            self.proc.kill()


class SshPeers:
    """The transport :class:`~tt_bio.train.hostreduce.HostReduce` publishes through.

    ``root`` is the same absolute path on every host, so a file's name inside the rendezvous
    identifies it everywhere and the far side needs no translation table.
    """

    def __init__(self, peers, root, *, local: bool = False):
        self.root = Path(root)
        argv = _local_argv if local else _ssh_argv
        self.peers = [_Peer(p, self.root, argv=argv) for p in peers]

    @property
    def dests(self) -> list:
        return [p.dest for p in self.peers]

    @property
    def bytes_sent(self) -> int:
        return sum(p.sent for p in self.peers)

    def put(self, name: str, blob: bytes) -> None:
        for p in self.peers:
            p.publish("put", name, blob)

    def remove(self, name: str) -> None:
        for p in self.peers:
            p.publish("rm", name, None)

    def remove_tree(self, name: str = "") -> None:
        for p in self.peers:
            p.publish("rmtree", name, None)

    def check(self) -> None:
        """Raise if any channel has died. Called from the barrier's wait loop.

        Without it a dead peer is indistinguishable from a slow one until the rendezvous
        timeout, which is 15 minutes by default and would hide the real error behind it.
        """
        for p in self.peers:
            if p.error is not None:
                raise p.error
            if p.proc.poll() is not None:
                raise RuntimeError(
                    f"ssh to {p.dest} exited {p.proc.returncode} while the rendezvous was "
                    f"still open")

    def close(self) -> None:
        for p in self.peers:
            p.close()

    def __str__(self) -> str:
        return (f"SshPeers({', '.join(self.dests)} -> {self.root}, "
                f"{self.bytes_sent / 1e6:.0f} MB sent)")


def local_clean(spec) -> None:
    """Remove the local rendezvous named by ``spec``, ignoring the peer part.

    A caller that passes the whole spec to ``shutil.rmtree`` removes nothing and says nothing,
    because ``/dev/shm/abb3-dp+ttuser@host`` is not a path that exists.
    """
    root, _ = parse_rendezvous(spec)
    shutil.rmtree(root, ignore_errors=True)


# ------------------------------------------------------------------ TCP Ring All-Reduce (multi-Galaxy)

_RING_HDR = struct.Struct("!IIQ")  # (seq, chunk_idx, nbytes)
_STREAM_HDR = struct.Struct("!I")   # (stream_idx,) handshake on each TCP stream
_SOCK_BUF = 16 * 1024 * 1024       # 16 MiB SO_SNDBUF / SO_RCVBUF for 100GbE / RoCE LANs
_SEND_CHUNK_BYTES = 4 * 1024 * 1024  # 4 MiB slices so PEP 475 sendall timeout tracks progress
_RECV_ACC_CHUNK_F32 = 2 * 1024 * 1024  # 2 MiB sub-chunk (524k fp32) overlapping recv + add
_RECV_ACC_CHUNK_BF16 = 2 * 1024 * 1024  # 2 MiB sub-chunk (1M bf16) overlapping recv + hoisted add_
_DEFAULT_RING_STREAMS = 8          # parallel TCP streams per hop (saturates 100GbE on 1 port)
_STRIPE_THRESHOLD_ELEMS = 65536    # 256 KiB float32; smaller payloads use stream 0 directly
_TCP_QUICKACK = getattr(socket, "TCP_QUICKACK", None)


def _bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    """Widen raw IEEE bfloat16 uint16 bit patterns to float32."""
    return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)


def _f32_to_bf16_u16(f32: np.ndarray) -> np.ndarray:
    """Round float32 to raw IEEE bfloat16 uint16 bit patterns (round-to-nearest-even)."""
    a = np.ascontiguousarray(f32, dtype=np.float32)
    u32 = a.view(np.uint32)
    bias = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    out = ((u32 + bias) >> np.uint32(16)).astype(np.uint16)
    nan_mask = np.isnan(a)
    if np.any(nan_mask):
        out[nan_mask] = np.uint16(0x7FC0)
    return out


_TORCH_BF16_MOD = None  # lazily populated on first bf16 add; preserves zero-torch import
_TORCH_BF16_LOCK = threading.Lock()


def _init_bf16_backend():
    """Initialize torch bf16 backend once under lock (avoids 8-thread import race)."""
    global _TORCH_BF16_MOD
    if _TORCH_BF16_MOD is None:
        with _TORCH_BF16_LOCK:
            if _TORCH_BF16_MOD is None:
                try:
                    import torch as _t
                    _TORCH_BF16_MOD = _t
                except Exception:
                    _TORCH_BF16_MOD = False
    return _TORCH_BF16_MOD


def _bf16_add_inplace(dst_u16: np.ndarray, src_u16: np.ndarray) -> None:
    """In-place ``dst_u16 += src_u16`` in IEEE bfloat16 (fp32 accumulate, RNE round).

    Uses PyTorch's fused C++/AVX ``Tensor.add_`` when torch is installed (~14x faster, zero
    temporary allocations, bit-identical to fp32 widen + add + RNE round), falling back to pure
    NumPy when torch is absent.
    """
    _t = _TORCH_BF16_MOD if _TORCH_BF16_MOD is not None else _init_bf16_backend()
    if _t:
        _t.from_numpy(dst_u16).view(_t.bfloat16).add_(_t.from_numpy(src_u16).view(_t.bfloat16))
        return
    dst_u16[:] = _f32_to_bf16_u16(_bf16_u16_to_f32(dst_u16) + _bf16_u16_to_f32(src_u16))


def _quickack(sock: socket.socket) -> None:
    if _TCP_QUICKACK is not None:
        try:
            sock.setsockopt(socket.IPPROTO_TCP, _TCP_QUICKACK, 1)
        except OSError:
            pass


class _StreamSender:
    """Dedicated per-stream sender thread eliminating per-hop ThreadPoolExecutor overhead."""

    def __init__(self, sock: socket.socket, chunk_bytes: int, name: str):
        self._sock = sock
        self._chunk_bytes = chunk_bytes
        self._req: queue.SimpleQueue = queue.SimpleQueue()
        self._done = threading.Event()
        self._err: Optional[BaseException] = None
        self._thread = threading.Thread(target=self._loop, name=name, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        sock = self._sock
        chunk_bytes = self._chunk_bytes
        while True:
            item = self._req.get()
            if item is None:
                return
            hdr, mv = item
            try:
                sock.sendall(hdr)
                if len(mv):
                    _send_all_chunked(sock, mv, chunk_bytes)
                self._err = None
            except BaseException as e:
                self._err = e
            self._done.set()

    def start(self, hdr: bytes, mv: memoryview) -> None:
        self._done.clear()
        self._req.put((hdr, mv))

    def wait(self, rank: int, seq: int) -> None:
        self._done.wait()
        if self._err is not None:
            e = self._err
            self._err = None
            raise RingPeerError(
                f"TCP ring send failed on rank {rank} (seq={seq}): {e}") from e

    def close(self) -> None:
        self._req.put(None)
        self._thread.join(timeout=2.0)


def parse_host_ring(spec: str) -> list[tuple[str, int]]:
    """Parse ``host0:port0,host1:port1,...`` into a list of ``(host, port)`` pairs."""
    out: list[tuple[str, int]] = []
    for raw in str(spec).split(","):
        item = raw.strip()
        if not item:
            continue
        if ":" not in item:
            raise ValueError(f"host ring entry must be 'host:port', got {item!r}")
        host, port_s = item.rsplit(":", 1)
        port = int(port_s)
        if not (1 <= port <= 65535):
            raise ValueError(f"invalid port {port} in {item!r}")
        out.append((host.strip(), port))
    if not out:
        raise ValueError("empty host ring spec")
    return out


def parse_bind_addr(spec: str, default_port: int) -> tuple[str, int]:
    """Parse an optional local bind spec ``host``, ``host:port``, or ``:port``."""
    raw = str(spec).strip()
    if not raw or raw == "*":
        return "0.0.0.0", int(default_port)
    if ":" in raw:
        host, port_s = raw.rsplit(":", 1)
        port = int(port_s)
        if not (1 <= port <= 65535):
            raise ValueError(f"invalid bind port {port} in {spec!r}")
        h = host.strip()
        return ("0.0.0.0" if h in ("", "*") else h), port
    return raw, int(default_port)


def _sysctl_int(path: str) -> int:
    try:
        with open(path, "r") as f:
            return int(f.read().strip())
    except (OSError, ValueError):
        return 0


def _tune_socket(sock: socket.socket, timeout: float) -> None:
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    # On Linux, calling setsockopt(SO_SNDBUF / SO_RCVBUF) locks the buffer size and disables
    # kernel TCP autotuning (tcp_rmem / tcp_wmem). If net.core.{r,w}mem_max is at the default
    # 212 KiB, requesting 16 MiB silently clamps the socket to 425 KiB and caps 100GbE at ~10 Gbps.
    # Only pin explicit buffer sizes when the host sysctl actually allows >= _SOCK_BUF.
    if _sysctl_int("/proc/sys/net/core/wmem_max") >= _SOCK_BUF:
        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, _SOCK_BUF)
        except OSError:
            pass
    if _sysctl_int("/proc/sys/net/core/rmem_max") >= _SOCK_BUF:
        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, _SOCK_BUF)
        except OSError:
            pass
    sock.settimeout(timeout)


def _send_all_chunked(sock: socket.socket, buf: memoryview,
                      chunk_bytes: int = _SEND_CHUNK_BYTES) -> None:
    """Send ``buf`` in bounded slices so ``sock.settimeout`` acts as a per-chunk progress timer.

    Under CPython PEP 475, a single ``sock.sendall(huge_buf)`` enforces ``sock.gettimeout()``
    as a total deadline across the entire buffer, causing large gradient buckets on slow links
    to time out even while transferring steadily.
    """
    step = max(1, int(chunk_bytes))
    n = len(buf)
    off = 0
    while off < n:
        end = min(off + step, n)
        sock.sendall(buf[off:end])
        off = end


def _recv_exact(sock: socket.socket, buf: memoryview) -> None:
    view = buf
    while len(view):
        try:
            n = sock.recv_into(view)
        except (TimeoutError, socket.timeout, ConnectionError, OSError) as e:
            raise RingPeerError(f"TCP ring recv failed: {e}") from e
        if n == 0:
            raise RingPeerError("peer closed TCP ring connection mid-frame")
        view = view[n:]


class TcpRingAllReduce:
    """Bandwidth-optimal, bit-exact TCP ring all-reduce across ``world`` Galaxy hosts.

    Each host connects to its right neighbour ``(rank + 1) % world`` (send) and accepts from
    its left neighbour ``(rank - 1) % world`` (recv). For a float32 vector of ``M`` bytes across
    ``H`` hosts, each host sends ``2 * (H - 1) / H * M`` bytes (4x less wire traffic than
    all-to-all SSH at ``H = 8``) with zero SSH cipher overhead and zero ``/dev/shm`` copies.

    **Bit-exactness across all hosts:** Reduce-scatter accumulates each chunk in a deterministic
    cyclic order, and all-gather broadcasts the exact reduced chunk to every host, so every host
    holds bit-identical float32 sums after every call.
    """

    def __init__(self, rank: int, hosts: Sequence[tuple[str, int]], *,
                 timeout: float = 300.0, connect_timeout: float = 60.0,
                 bind_addr: Optional[str] = None,
                 send_chunk_bytes: int = _SEND_CHUNK_BYTES,
                 streams: int = _DEFAULT_RING_STREAMS,
                 epoch: int = 0):
        self.world = len(hosts)
        if not (0 <= rank < self.world):
            raise ValueError(f"rank {rank} outside world {self.world}")
        self.rank = int(rank)
        self.hosts = [(str(h), int(p)) for h, p in hosts]
        self.timeout = float(timeout)
        self.bind_addr = bind_addr
        self._send_chunk_bytes = max(1, int(send_chunk_bytes))
        self.streams = max(1, int(streams))
        self.epoch = int(epoch) & 0xFFFF
        self.bound_endpoint: Optional[tuple[str, int]] = None
        self.bytes_sent = 0
        self.bytes_recv = 0
        self.reduce_s = 0.0
        self._seq = 0
        self._send_socks: list[socket.socket] = []
        self._recv_socks: list[socket.socket] = []
        self._send_sock: Optional[socket.socket] = None
        self._recv_sock: Optional[socket.socket] = None
        self._recv_buf = bytearray()
        self._stream_recv_bufs: list[bytearray] = []
        self._stream_rhdrs: list[bytearray] = []
        self._stream_senders: list[_StreamSender] = []
        self._pool: Optional[concurrent.futures.ThreadPoolExecutor] = None
        self._stream_pool: Optional[concurrent.futures.ThreadPoolExecutor] = None
        self._aborted = False
        self._closed = False
        if self.world > 1:
            self._establish(connect_timeout)

    def _establish(self, connect_timeout: float) -> None:
        my_host, my_port = self.hosts[self.rank]
        nxt_rank = (self.rank + 1) % self.world
        prev_rank = (self.rank - 1) % self.world
        nxt_host, nxt_port = self.hosts[nxt_rank]
        prev_host, prev_port = self.hosts[prev_rank]

        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        if self.bind_addr is not None:
            bind_host, bind_port = parse_bind_addr(self.bind_addr, my_port)
        else:
            bind_host = my_host if my_host not in ("", "*") else "0.0.0.0"
            bind_port = my_port
        try:
            srv.bind((bind_host, bind_port))
        except OSError as e:
            if self.bind_addr is None and e.errno == errno.EADDRNOTAVAIL and bind_host != "0.0.0.0":
                bind_host = "0.0.0.0"
                srv.bind((bind_host, bind_port))
            else:
                srv.close()
                raise OSError(
                    e.errno,
                    f"rank {self.rank} failed to bind TCP ring listener on {bind_host}:{bind_port} "
                    f"({e.strerror or e}); pass --ring-bind 0.0.0.0:{bind_port} if the advertised "
                    f"address {my_host} is behind NAT or not assigned to a local interface",
                ) from e
        self.bound_endpoint = (bind_host, bind_port)
        srv.listen(max(8, self.streams * 2))
        srv.settimeout(connect_timeout)

        accepted: list[Optional[socket.socket]] = [None] * self.streams
        acc_err: list[Optional[BaseException]] = [None]
        deadline = time.monotonic() + connect_timeout

        def _accept():
            try:
                got = 0
                while got < self.streams:
                    rem = deadline - time.monotonic()
                    if rem <= 0:
                        raise TimeoutError("accept timed out")
                    srv.settimeout(min(rem, 1.0))
                    try:
                        conn, _ = srv.accept()
                    except socket.timeout:
                        continue
                    _tune_socket(conn, min(self.timeout, max(1.0, rem)))
                    shdr = bytearray(_STREAM_HDR.size)
                    try:
                        _recv_exact(conn, memoryview(shdr))
                    except BaseException:
                        conn.close()
                        continue
                    (raw_sid,) = _STREAM_HDR.unpack(shdr)
                    got_epoch = (raw_sid >> 16) & 0xFFFF
                    sid = raw_sid & 0xFFFF
                    if got_epoch != self.epoch:
                        # Ignore stray sockets from a superseded epoch or evicted peer.
                        conn.close()
                        continue
                    if not (0 <= sid < self.streams) or accepted[sid] is not None:
                        conn.close()
                        raise RuntimeError(
                            f"rank {self.rank} received invalid or duplicate stream id {sid}")
                    _tune_socket(conn, self.timeout)
                    accepted[sid] = conn
                    got += 1
            except BaseException as e:
                acc_err[0] = e
            finally:
                srv.close()

        t_acc = threading.Thread(target=_accept, daemon=True)
        t_acc.start()

        send_socks: list[socket.socket] = []
        last_err: Optional[BaseException] = None
        for sid in range(self.streams):
            s_ok: Optional[socket.socket] = None
            while time.monotonic() < deadline:
                s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                try:
                    s.settimeout(min(2.0, max(0.2, deadline - time.monotonic())))
                    s.connect((nxt_host, nxt_port))
                    _tune_socket(s, self.timeout)
                    s.sendall(_STREAM_HDR.pack((self.epoch << 16) | sid))
                    s_ok = s
                    break
                except OSError as e:
                    last_err = e
                    s.close()
                    time.sleep(0.05)
            if s_ok is None:
                break
            send_socks.append(s_ok)

        t_acc.join(timeout=max(1.0, deadline - time.monotonic()))
        if len(send_socks) != self.streams:
            for s in send_socks:
                s.close()
            for s in accepted:
                if s is not None:
                    s.close()
            raise RingPeerError(
                f"rank {self.rank} could not connect to right peer rank {nxt_rank} "
                f"({nxt_host}:{nxt_port}) within {connect_timeout:.1f}s ({last_err}). "
                f"Check that rank {nxt_rank} is running and that firewalls allow TCP port {nxt_port}.")
        if acc_err[0] is not None or any(s is None for s in accepted):
            for s in send_socks:
                s.close()
            for s in accepted:
                if s is not None:
                    s.close()
            raise RingPeerError(
                f"rank {self.rank} did not receive connection from left peer rank {prev_rank} "
                f"({prev_host}:{prev_port}) on {bind_host}:{bind_port} within {connect_timeout:.1f}s "
                f"({acc_err[0]}). Check firewall rules for inbound TCP port {bind_port} or pass "
                f"--ring-bind 0.0.0.0:{bind_port}.")
        self._send_socks = send_socks
        self._recv_socks = [s for s in accepted if s is not None]
        self._send_sock = self._send_socks[0]
        self._recv_sock = self._recv_socks[0]
        self._stream_recv_bufs: list[bytearray] = [
            bytearray(_RECV_ACC_CHUNK_F32) for _ in range(self.streams)
        ]
        self._stream_rhdrs: list[bytearray] = [bytearray(_RING_HDR.size) for _ in range(self.streams)]
        self._stream_senders: list[_StreamSender] = [
            _StreamSender(self._send_socks[sid], self._send_chunk_bytes, f"ring-tx-r{self.rank}-s{sid}")
            for sid in range(self.streams)
        ]
        self._pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=self.streams, thread_name_prefix=f"ring-send-r{self.rank}")
        self._stream_pool = (
            concurrent.futures.ThreadPoolExecutor(
                max_workers=self.streams, thread_name_prefix=f"ring-strm-r{self.rank}")
            if self.streams > 1 else None
        )

    def _exchange(self, seq: int, send_chunk_idx: int, send_bytes: memoryview,
                  recv_buf: bytearray) -> int:
        """Simultaneously send ``send_bytes`` to right neighbour and receive into ``recv_buf``."""
        if self._aborted:
            raise RingPeerError(f"TCP ring aborted on rank {self.rank}")
        assert self._send_sock is not None and self._recv_sock is not None
        hdr = _RING_HDR.pack(seq, send_chunk_idx, len(send_bytes))

        def _do_send():
            self._send_sock.sendall(hdr)
            if len(send_bytes):
                _send_all_chunked(self._send_sock, send_bytes, self._send_chunk_bytes)

        fut = self._pool.submit(_do_send) if self._pool is not None else None
        if fut is None:
            try:
                _do_send()
            except (TimeoutError, socket.timeout, ConnectionError, OSError) as e:
                self.abort_io()
                raise RingPeerError(f"TCP ring send failed on rank {self.rank} (seq={seq}): {e}") from e

        rhdr = bytearray(_RING_HDR.size)
        try:
            _recv_exact(self._recv_sock, memoryview(rhdr))
            rseq, rchunk, rlen = _RING_HDR.unpack(rhdr)
            if rseq != seq:
                raise RuntimeError(
                    f"TCP ring sequence mismatch on rank {self.rank}: expected {seq}, got {rseq}")
            if rlen > len(recv_buf):
                raise RuntimeError(
                    f"TCP ring frame too large on rank {self.rank}: {rlen} > {len(recv_buf)}")
            if rlen:
                _recv_exact(self._recv_sock, memoryview(recv_buf)[:rlen])
        except BaseException as e:
            if _is_peer_error(e):
                self.abort_io()
                if fut is not None:
                    try:
                        fut.result(timeout=1.0)
                    except BaseException:
                        pass
                raise RingPeerError(f"TCP ring recv failed on rank {self.rank} (seq={seq}): {e}") from e
            raise

        if fut is not None:
            try:
                fut.result()
            except BaseException as e:
                self.abort_io()
                raise RingPeerError(
                    f"TCP ring send failed on rank {self.rank} (seq={seq}): {e}") from e

        self.bytes_sent += _RING_HDR.size + len(send_bytes)
        self.bytes_recv += _RING_HDR.size + rlen
        return rchunk

    def _exchange_striped_f32(
        self,
        seq: int,
        send_chunk_idx: int,
        expected_recv_idx: int,
        send_f32: np.ndarray,
        recv_target_f32: np.ndarray,
        *,
        accumulate: bool,
    ) -> None:
        """Stripe a float32 ring hop across ``self.streams`` parallel TCP sockets.

        When ``accumulate=False`` (all-gather), incoming bytes land directly in ``recv_target_f32``
        with zero intermediate copy. When ``accumulate=True`` (reduce-scatter), each stream
        receives into its own disjoint slice of ``self._recv_buf`` and sums in parallel into the
        matching slice of ``recv_target_f32`` (bit-identical to single-stream reduction).
        """
        assert self._pool is not None
        S = self.streams
        n_send = send_f32.size
        n_recv = recv_target_f32.size
        if S == 1 or max(n_send, n_recv) < _STRIPE_THRESHOLD_ELEMS:
            send_mv = memoryview(send_f32).cast("B")
            if accumulate:
                if len(self._recv_buf) < n_recv * 4:
                    self._recv_buf = bytearray(n_recv * 4)
                got_idx = self._exchange(seq, send_chunk_idx, send_mv, self._recv_buf)
                if got_idx != expected_recv_idx:
                    raise RuntimeError(
                        f"TCP ring chunk mismatch on rank {self.rank}: "
                        f"expected {expected_recv_idx}, got {got_idx}")
                if n_recv:
                    recv_target_f32 += np.frombuffer(self._recv_buf, dtype=np.float32, count=n_recv)
            else:
                # Zero-copy receive directly into recv_target_f32 via stream 0.
                assert self._send_sock is not None and self._recv_sock is not None
                hdr = _RING_HDR.pack(seq, send_chunk_idx, len(send_mv))

                def _send0():
                    self._send_sock.sendall(hdr)
                    if len(send_mv):
                        _send_all_chunked(self._send_sock, send_mv, self._send_chunk_bytes)

                fut = self._pool.submit(_send0)
                rhdr = bytearray(_RING_HDR.size)
                _recv_exact(self._recv_sock, memoryview(rhdr))
                rseq, rchunk, rlen = _RING_HDR.unpack(rhdr)
                if rseq != seq:
                    raise RuntimeError(
                        f"TCP ring sequence mismatch on rank {self.rank}: expected {seq}, got {rseq}")
                if rchunk != expected_recv_idx:
                    raise RuntimeError(
                        f"TCP ring allgather chunk mismatch on rank {self.rank}: "
                        f"expected {expected_recv_idx}, got {rchunk}")
                if rlen != n_recv * 4:
                    raise RuntimeError(
                        f"TCP ring frame size mismatch on rank {self.rank}: "
                        f"expected {n_recv * 4}, got {rlen}")
                if rlen:
                    _recv_exact(self._recv_sock, memoryview(recv_target_f32).cast("B"))
                try:
                    fut.result()
                except BaseException as e:
                    raise ConnectionError(
                        f"TCP ring send failed on rank {self.rank} (seq={seq}): {e}") from e
                self.bytes_sent += _RING_HDR.size + len(send_mv)
                self.bytes_recv += _RING_HDR.size + rlen
            return

        if accumulate and len(self._recv_buf) < n_recv * 4:
            self._recv_buf = bytearray(n_recv * 4)

        sb, sr = divmod(n_send, S)
        rb, rr = divmod(n_recv, S)
        send_offs = [0]
        recv_offs = [0]
        for i in range(S):
            send_offs.append(send_offs[-1] + sb + (1 if i < sr else 0))
            recv_offs.append(recv_offs[-1] + rb + (1 if i < rr else 0))

        def _send_stripe(sid: int) -> int:
            sock = self._send_socks[sid]
            s0, s1 = send_offs[sid], send_offs[sid + 1]
            mv = memoryview(send_f32[s0:s1]).cast("B")
            sock.sendall(_RING_HDR.pack(seq, send_chunk_idx, len(mv)))
            if len(mv):
                _send_all_chunked(sock, mv, self._send_chunk_bytes)
            return _RING_HDR.size + len(mv)

        def _recv_stripe(sid: int) -> int:
            sock = self._recv_socks[sid]
            r0, r1 = recv_offs[sid], recv_offs[sid + 1]
            cnt = r1 - r0
            exp_bytes = cnt * 4
            rhdr = bytearray(_RING_HDR.size)
            _recv_exact(sock, memoryview(rhdr))
            rseq, rchunk, rlen = _RING_HDR.unpack(rhdr)
            if rseq != seq:
                raise RuntimeError(
                    f"TCP ring sequence mismatch on rank {self.rank}: expected {seq}, got {rseq}")
            if rchunk != expected_recv_idx:
                raise RuntimeError(
                    f"TCP ring chunk mismatch on rank {self.rank}: "
                    f"expected {expected_recv_idx}, got {rchunk}")
            if rlen != exp_bytes:
                raise RuntimeError(
                    f"TCP ring frame size mismatch on rank {self.rank}: "
                    f"expected {exp_bytes}, got {rlen}")
            if cnt:
                if accumulate:
                    off_b = r0 * 4
                    _recv_exact(sock, memoryview(self._recv_buf)[off_b:off_b + exp_bytes])
                    recv_target_f32[r0:r1] += np.frombuffer(
                        self._recv_buf, dtype=np.float32, count=cnt, offset=off_b)
                else:
                    _recv_exact(sock, memoryview(recv_target_f32[r0:r1]).cast("B"))
            return _RING_HDR.size + rlen

        send_futs = [self._pool.submit(_send_stripe, sid) for sid in range(S)]
        recv_futs = [self._pool.submit(_recv_stripe, sid) for sid in range(S)]

        recv_err: Optional[BaseException] = None
        for f in recv_futs:
            try:
                self.bytes_recv += f.result()
            except BaseException as e:
                if recv_err is None:
                    recv_err = e
        send_err: Optional[BaseException] = None
        for f in send_futs:
            try:
                self.bytes_sent += f.result()
            except BaseException as e:
                if send_err is None:
                    send_err = e
        if recv_err is not None:
            raise recv_err
        if send_err is not None:
            raise ConnectionError(
                f"TCP ring send failed on rank {self.rank} (seq={seq}): {send_err}") from send_err

    def _run_stream_ring(
        self,
        sid: int,
        base_seq: int,
        flat: np.ndarray,
        offsets: list[int],
        *,
        is_bf16: bool,
    ) -> tuple[int, int]:
        """Run a complete H-rank ring all-reduce (H-1 RS + H-1 AG) on stream ``sid``.

        Sub-stripes each of the ``H`` global ring chunks ``[offsets[c], offsets[c+1])`` across
        ``self.streams`` so every element stays in the exact same ring chunk as ``streams=1``
        (guaranteeing 0.0 ULP bit-identity with single-stream) while eliminating inter-stream
        synchronization barriers across all ``2*(H-1)`` hops. Phase-1 reduce-scatter streams
        payloads through a fixed L2-resident scratch buffer so SIMD accumulation overlaps NIC
        reception into kernel socket buffers with zero DRAM scratch spill.
        """
        H = self.world
        S = self.streams
        rank = self.rank
        elem_b = 2 if is_bf16 else 4
        slices: list[tuple[int, int]] = []
        for c in range(H):
            c0, c1 = offsets[c], offsets[c + 1]
            sb, sr = divmod(c1 - c0, S)
            lo = c0 + sid * sb + min(sid, sr)
            sz = sb + (1 if sid < sr else 0)
            slices.append((lo, lo + sz))

        max_slice_bytes = max((s1 - s0) * elem_b for s0, s1 in slices) if slices else 0
        env_kib = os.environ.get("TT_BIO_XHOST_ACC_CHUNK_KIB", "")
        if env_kib:
            acc_chunk_bytes = max(64 * 1024, int(env_kib) * 1024)
        elif is_bf16:
            # Keep scratch buffer L2-resident (<=512 KiB) and split per-hop slices >=512 KiB
            # into 4 sub-chunks so SIMD bf16 add_ pipelines with NIC reception on N>=4 rings.
            target = (max_slice_bytes // 4) & ~4095 if max_slice_bytes > 512 * 1024 else _RECV_ACC_CHUNK_BF16
            acc_chunk_bytes = max(256 * 1024, min(512 * 1024, target or 512 * 1024))
        else:
            acc_chunk_bytes = _RECV_ACC_CHUNK_F32
        acc_chunk_elems = acc_chunk_bytes // elem_b
        rbuf = self._stream_recv_bufs[sid]
        if len(rbuf) < acc_chunk_bytes:
            rbuf = bytearray(acc_chunk_bytes)
            self._stream_recv_bufs[sid] = rbuf
        rbuf_mv = memoryview(rbuf)
        rhdr = self._stream_rhdrs[sid]
        rhdr_mv = memoryview(rhdr)

        # Hoist PyTorch bfloat16 tensor views once per call (eliminates ~1,600 per-chunk
        # Tensor wrapper allocations & GIL contention; ~6.6x faster CPU accumulate, 0.0 ULP).
        flat_bf16 = None
        rbuf_bf16 = None
        if is_bf16:
            _t = _TORCH_BF16_MOD if _TORCH_BF16_MOD is not None else _init_bf16_backend()
            if _t:
                flat_bf16 = _t.from_numpy(flat).view(_t.bfloat16)
                rbuf_bf16 = _t.from_numpy(np.frombuffer(rbuf, dtype=np.uint16, count=acc_chunk_elems)).view(_t.bfloat16)

        sender = self._stream_senders[sid]
        rsock = self._recv_socks[sid]
        bsent = 0
        brecv = 0
        seq = base_seq

        # Phase 1: Reduce-scatter (H - 1 steps), overlapping send + chunked recv+accumulate.
        try:
            for step in range(H - 1):
                send_idx = (rank - step) % H
                recv_idx = (rank - step - 1) % H
                s0, s1 = slices[send_idx]
                r0, r1 = slices[recv_idx]
                smv = memoryview(flat[s0:s1]).cast("B")
                shdr = _RING_HDR.pack(seq, send_idx, len(smv))
                sender.start(shdr, smv)

                _recv_exact(rsock, rhdr_mv)
                _quickack(rsock)
                rseq, rchunk, rlen = _RING_HDR.unpack(rhdr)
                exp_b = (r1 - r0) * elem_b
                if rseq != seq:
                    raise RuntimeError(
                        f"TCP ring sequence mismatch on rank {rank}: expected {seq}, got {rseq}")
                if rchunk != recv_idx:
                    raise RuntimeError(
                        f"TCP ring chunk mismatch on rank {rank}: expected {recv_idx}, got {rchunk}")
                if rlen != exp_b:
                    raise RuntimeError(
                        f"TCP ring frame size mismatch on rank {rank}: expected {exp_b}, got {rlen}")
                pos = r0
                rem_e = r1 - r0
                while rem_e > 0:
                    step_e = rem_e if rem_e < acc_chunk_elems else acc_chunk_elems
                    step_b = step_e * elem_b
                    _recv_exact(rsock, rbuf_mv[:step_b])
                    if is_bf16:
                        if flat_bf16 is not None:
                            flat_bf16[pos:pos + step_e].add_(rbuf_bf16[:step_e])
                        else:
                            _bf16_add_inplace(flat[pos:pos + step_e], np.frombuffer(rbuf, dtype=np.uint16, count=step_e))
                    else:
                        flat[pos:pos + step_e] += np.frombuffer(rbuf, dtype=np.float32, count=step_e)
                    pos += step_e
                    rem_e -= step_e
                _quickack(rsock)
                sender.wait(rank, seq)
                bsent += _RING_HDR.size + len(smv)
                brecv += _RING_HDR.size + rlen
                seq += 1

            # Phase 2: All-gather (H - 1 steps), zero-copy receive directly into flat[r0:r1].
            for step in range(H - 1):
                send_idx = (rank + 1 - step) % H
                recv_idx = (rank - step) % H
                s0, s1 = slices[send_idx]
                r0, r1 = slices[recv_idx]
                smv = memoryview(flat[s0:s1]).cast("B")
                shdr = _RING_HDR.pack(seq, send_idx, len(smv))
                sender.start(shdr, smv)

                _recv_exact(rsock, rhdr_mv)
                _quickack(rsock)
                rseq, rchunk, rlen = _RING_HDR.unpack(rhdr)
                exp_b = (r1 - r0) * elem_b
                if rseq != seq:
                    raise RuntimeError(
                        f"TCP ring sequence mismatch on rank {rank}: expected {seq}, got {rseq}")
                if rchunk != recv_idx:
                    raise RuntimeError(
                        f"TCP ring allgather chunk mismatch on rank {rank}: expected {recv_idx}, got {rchunk}")
                if rlen != exp_b:
                    raise RuntimeError(
                        f"TCP ring frame size mismatch on rank {rank}: expected {exp_b}, got {rlen}")
                if rlen:
                    _recv_exact(rsock, memoryview(flat[r0:r1]).cast("B"))
                    _quickack(rsock)
                sender.wait(rank, seq)
                bsent += _RING_HDR.size + len(smv)
                brecv += _RING_HDR.size + rlen
                seq += 1
        except BaseException as exc:
            if _is_peer_error(exc):
                self.abort_io()
                raise RingPeerError(
                    f"TCP ring stream {sid} peer error on rank {rank} (seq={seq}): {exc}"
                ) from exc
            raise

        return bsent, brecv

    def allreduce_sum(self, arr: np.ndarray, *, in_place: bool = False) -> np.ndarray:
        """Sum float32 array ``arr`` across all hosts in the ring. Returns a contiguous float32 array."""
        if in_place and isinstance(arr, np.ndarray) and arr.dtype == np.float32 and arr.flags.c_contiguous:
            out = arr
        else:
            out = np.array(arr, dtype=np.float32, copy=True, order="C")
        if self.world <= 1 or out.size == 0:
            return out
        t0 = time.perf_counter()
        flat = out.ravel()
        n = flat.size
        H = self.world
        S = self.streams
        base, rem = divmod(n, H)
        offsets = [0]
        for i in range(H):
            offsets.append(offsets[-1] + base + (1 if i < rem else 0))

        if S > 1 and self._stream_pool is not None and n >= _STRIPE_THRESHOLD_ELEMS:
            # Independent barrier-free per-stream rings across S sockets (bit-identical to streams=1).
            base_seq = self._seq + 1
            self._seq += 2 * (H - 1)
            futs = [
                self._stream_pool.submit(
                    self._run_stream_ring, sid, base_seq, flat, offsets, is_bf16=False)
                for sid in range(S)
            ]
            err: Optional[BaseException] = None
            for f in futs:
                try:
                    bs, br = f.result()
                    self.bytes_sent += bs
                    self.bytes_recv += br
                except BaseException as e:
                    if err is None:
                        err = e
            if err is not None:
                raise err
            self.reduce_s += time.perf_counter() - t0
            return out

        # Single-stream / small-payload fast path (stream 0, zero threadpool fan-out).

        for step in range(H - 1):
            send_idx = (self.rank - step) % H
            recv_idx = (self.rank - step - 1) % H
            s0, s1 = offsets[send_idx], offsets[send_idx + 1]
            r0, r1 = offsets[recv_idx], offsets[recv_idx + 1]
            self._seq += 1
            self._exchange_striped_f32(
                self._seq, send_idx, recv_idx, flat[s0:s1], flat[r0:r1], accumulate=True)

        for step in range(H - 1):
            send_idx = (self.rank + 1 - step) % H
            recv_idx = (self.rank - step) % H
            s0, s1 = offsets[send_idx], offsets[send_idx + 1]
            r0, r1 = offsets[recv_idx], offsets[recv_idx + 1]
            self._seq += 1
            self._exchange_striped_f32(
                self._seq, send_idx, recv_idx, flat[s0:s1], flat[r0:r1], accumulate=False)

        self.reduce_s += time.perf_counter() - t0
        return out

    def _exchange_striped_bf16(
        self,
        seq: int,
        send_chunk_idx: int,
        expected_recv_idx: int,
        send_u16: np.ndarray,
        recv_target_u16: np.ndarray,
        *,
        accumulate: bool,
    ) -> None:
        """Stripe a bfloat16 (uint16 bit-pattern) ring hop across ``self.streams`` parallel TCP sockets.

        During reduce-scatter (``accumulate=True``), widens both local and received stripes to
        float32, sums in float32, and rounds back to bfloat16 (round-to-nearest-even) in parallel
        across streams. During all-gather (``accumulate=False``), receives directly into
        ``recv_target_u16`` with zero intermediate copy so all hosts hold bit-identical uint16 bytes.
        """
        assert self._pool is not None
        S = self.streams
        n_send = send_u16.size
        n_recv = recv_target_u16.size
        if S == 1 or max(n_send, n_recv) < _STRIPE_THRESHOLD_ELEMS:
            send_mv = memoryview(send_u16).cast("B")
            if accumulate:
                if len(self._recv_buf) < n_recv * 2:
                    self._recv_buf = bytearray(n_recv * 2)
                got_idx = self._exchange(seq, send_chunk_idx, send_mv, self._recv_buf)
                if got_idx != expected_recv_idx:
                    raise RuntimeError(
                        f"TCP ring chunk mismatch on rank {self.rank}: "
                        f"expected {expected_recv_idx}, got {got_idx}")
                if n_recv:
                    r_u16 = np.frombuffer(self._recv_buf, dtype=np.uint16, count=n_recv)
                    _bf16_add_inplace(recv_target_u16, r_u16)
            else:
                assert self._send_sock is not None and self._recv_sock is not None
                hdr = _RING_HDR.pack(seq, send_chunk_idx, len(send_mv))

                def _send0():
                    self._send_sock.sendall(hdr)
                    if len(send_mv):
                        _send_all_chunked(self._send_sock, send_mv, self._send_chunk_bytes)

                fut = self._pool.submit(_send0)
                rhdr = bytearray(_RING_HDR.size)
                _recv_exact(self._recv_sock, memoryview(rhdr))
                rseq, rchunk, rlen = _RING_HDR.unpack(rhdr)
                if rseq != seq:
                    raise RuntimeError(
                        f"TCP ring sequence mismatch on rank {self.rank}: expected {seq}, got {rseq}")
                if rchunk != expected_recv_idx:
                    raise RuntimeError(
                        f"TCP ring allgather chunk mismatch on rank {self.rank}: "
                        f"expected {expected_recv_idx}, got {rchunk}")
                if rlen != n_recv * 2:
                    raise RuntimeError(
                        f"TCP ring frame size mismatch on rank {self.rank}: "
                        f"expected {n_recv * 2}, got {rlen}")
                if rlen:
                    _recv_exact(self._recv_sock, memoryview(recv_target_u16).cast("B"))
                try:
                    fut.result()
                except BaseException as e:
                    raise ConnectionError(
                        f"TCP ring send failed on rank {self.rank} (seq={seq}): {e}") from e
                self.bytes_sent += _RING_HDR.size + len(send_mv)
                self.bytes_recv += _RING_HDR.size + rlen
            return

        if accumulate and len(self._recv_buf) < n_recv * 2:
            self._recv_buf = bytearray(n_recv * 2)

        sb, sr = divmod(n_send, S)
        rb, rr = divmod(n_recv, S)
        send_offs = [0]
        recv_offs = [0]
        for i in range(S):
            send_offs.append(send_offs[-1] + sb + (1 if i < sr else 0))
            recv_offs.append(recv_offs[-1] + rb + (1 if i < rr else 0))

        def _send_stripe(sid: int) -> int:
            sock = self._send_socks[sid]
            s0, s1 = send_offs[sid], send_offs[sid + 1]
            mv = memoryview(send_u16[s0:s1]).cast("B")
            sock.sendall(_RING_HDR.pack(seq, send_chunk_idx, len(mv)))
            if len(mv):
                _send_all_chunked(sock, mv, self._send_chunk_bytes)
            return _RING_HDR.size + len(mv)

        def _recv_stripe(sid: int) -> int:
            sock = self._recv_socks[sid]
            r0, r1 = recv_offs[sid], recv_offs[sid + 1]
            cnt = r1 - r0
            exp_bytes = cnt * 2
            rhdr = bytearray(_RING_HDR.size)
            _recv_exact(sock, memoryview(rhdr))
            rseq, rchunk, rlen = _RING_HDR.unpack(rhdr)
            if rseq != seq:
                raise RuntimeError(
                    f"TCP ring sequence mismatch on rank {self.rank}: expected {seq}, got {rseq}")
            if rchunk != expected_recv_idx:
                raise RuntimeError(
                    f"TCP ring chunk mismatch on rank {self.rank}: "
                    f"expected {expected_recv_idx}, got {rchunk}")
            if rlen != exp_bytes:
                raise RuntimeError(
                    f"TCP ring frame size mismatch on rank {self.rank}: "
                    f"expected {exp_bytes}, got {rlen}")
            if cnt:
                if accumulate:
                    off_b = r0 * 2
                    _recv_exact(sock, memoryview(self._recv_buf)[off_b:off_b + exp_bytes])
                    r_u16 = np.frombuffer(self._recv_buf, dtype=np.uint16, count=cnt, offset=off_b)
                    _bf16_add_inplace(recv_target_u16[r0:r1], r_u16)
                else:
                    _recv_exact(sock, memoryview(recv_target_u16[r0:r1]).cast("B"))
            return _RING_HDR.size + rlen

        send_futs = [self._pool.submit(_send_stripe, sid) for sid in range(S)]
        recv_futs = [self._pool.submit(_recv_stripe, sid) for sid in range(S)]

        recv_err: Optional[BaseException] = None
        for f in recv_futs:
            try:
                self.bytes_recv += f.result()
            except BaseException as e:
                if recv_err is None:
                    recv_err = e
        send_err: Optional[BaseException] = None
        for f in send_futs:
            try:
                self.bytes_sent += f.result()
            except BaseException as e:
                if send_err is None:
                    send_err = e
        if recv_err is not None:
            raise recv_err
        if send_err is not None:
            raise ConnectionError(
                f"TCP ring send failed on rank {self.rank} (seq={seq}): {send_err}") from send_err

    def allreduce_sum_bf16(self, arr_u16: np.ndarray, *, in_place: bool = False) -> np.ndarray:
        """Sum raw bfloat16 (``uint16`` bit-pattern) array across all hosts with fp32 accumulation.

        Cuts wire volume 2x vs float32 while guaranteeing bit-identical uint16 output across every
        host in the ring.
        """
        if in_place and isinstance(arr_u16, np.ndarray) and arr_u16.dtype == np.uint16 and arr_u16.flags.c_contiguous:
            out = arr_u16
        else:
            out = np.array(arr_u16, dtype=np.uint16, copy=True, order="C")
        if self.world <= 1 or out.size == 0:
            return out
        t0 = time.perf_counter()
        flat = out.ravel()
        n = flat.size
        H = self.world
        S = self.streams
        base, rem = divmod(n, H)
        offsets = [0]
        for i in range(H):
            offsets.append(offsets[-1] + base + (1 if i < rem else 0))

        if S > 1 and self._stream_pool is not None and n >= _STRIPE_THRESHOLD_ELEMS:
            _init_bf16_backend()
            base_seq = self._seq + 1
            self._seq += 2 * (H - 1)
            futs = [
                self._stream_pool.submit(
                    self._run_stream_ring, sid, base_seq, flat, offsets, is_bf16=True)
                for sid in range(S)
            ]
            err: Optional[BaseException] = None
            for f in futs:
                try:
                    bs, br = f.result()
                    self.bytes_sent += bs
                    self.bytes_recv += br
                except BaseException as e:
                    if err is None:
                        err = e
            if err is not None:
                raise err
            self.reduce_s += time.perf_counter() - t0
            return out

        for step in range(H - 1):
            send_idx = (self.rank - step) % H
            recv_idx = (self.rank - step - 1) % H
            s0, s1 = offsets[send_idx], offsets[send_idx + 1]
            r0, r1 = offsets[recv_idx], offsets[recv_idx + 1]
            self._seq += 1
            self._exchange_striped_bf16(
                self._seq, send_idx, recv_idx, flat[s0:s1], flat[r0:r1], accumulate=True)

        for step in range(H - 1):
            send_idx = (self.rank + 1 - step) % H
            recv_idx = (self.rank - step) % H
            s0, s1 = offsets[send_idx], offsets[send_idx + 1]
            r0, r1 = offsets[recv_idx], offsets[recv_idx + 1]
            self._seq += 1
            self._exchange_striped_bf16(
                self._seq, send_idx, recv_idx, flat[s0:s1], flat[r0:r1], accumulate=False)

        self.reduce_s += time.perf_counter() - t0
        return out

    def check_equal(self, digest: bytes) -> None:
        """Verify all hosts hold the exact same consensus ``digest`` bytes."""
        if self.world <= 1:
            return
        cur = bytearray(digest)
        recv_buf = bytearray(len(digest))
        for _ in range(self.world - 1):
            self._seq += 1
            self._exchange(self._seq, self.rank, memoryview(cur), recv_buf)
            if bytes(recv_buf) != digest:
                raise RuntimeError(
                    f"multi-Galaxy consensus diverged on rank {self.rank}: "
                    f"local={digest.hex()} != peer={bytes(recv_buf).hex()}")
            cur[:] = recv_buf

    def abort_io(self) -> None:
        """Immediately shut down all ring sockets to unblock stalled send/recv threads."""
        self._aborted = True
        for s in (*self._send_socks, *self._recv_socks):
            try:
                s.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                s.close()
            except OSError:
                pass

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        # Shut down sockets BEFORE joining sender threads so a stalled peer never blocks close().
        self.abort_io()
        for sender in self._stream_senders:
            sender.close()
        self._stream_senders = []
        self._send_socks = []
        self._recv_socks = []
        self._send_sock = None
        self._recv_sock = None
        if self._stream_pool is not None:
            self._stream_pool.shutdown(wait=False)
            self._stream_pool = None
        if self._pool is not None:
            self._pool.shutdown(wait=False)
            self._pool = None


class AsyncRingReducer:
    """Overlaps cross-Galaxy :class:`TcpRingAllReduce` with device compute on a background thread.

    Callers :meth:`submit` parameter gradient buckets as soon as intra-Galaxy CCL finishes,
    continue computing subsequent buckets, and :meth:`wait` to collect the bit-identical reduced
    arrays in deterministic order. :meth:`check_equal` and :meth:`barrier` serialize cleanly through
    the same worker queue so consensus checks never race in-flight bucket transfers.
    """

    def __init__(self, ring: TcpRingAllReduce, *, max_inflight: int = 32):
        self.ring = ring
        self._max_inflight = int(max_inflight)
        self._prior_reduce_s = 0.0
        self._prior_bytes_sent = 0
        self._prior_bytes_recv = 0
        self._q: queue.Queue = queue.Queue(maxsize=max_inflight)
        self._results: Dict[str, object] = {}
        self._errors: Dict[str, BaseException] = {}
        self._cv = threading.Condition()
        self._op_seq = 0
        self._closed = False
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    @property
    def rank(self) -> int:
        return self.ring.rank

    @property
    def world(self) -> int:
        return self.ring.world

    @property
    def reduce_s(self) -> float:
        return self._prior_reduce_s + self.ring.reduce_s

    @property
    def bytes_sent(self) -> int:
        return self._prior_bytes_sent + self.ring.bytes_sent

    @property
    def bytes_recv(self) -> int:
        return self._prior_bytes_recv + self.ring.bytes_recv

    def abort_io(self) -> None:
        self.ring.abort_io()

    def rebuild(
        self,
        new_rank: int,
        new_hosts: Sequence[tuple[str, int]],
        *,
        epoch: int = 0,
        connect_timeout: float = 10.0,
    ) -> None:
        """Close the old TCP ring and rebuild cleanly on ``new_hosts`` without restarting the process."""
        old_ring = self.ring
        self._prior_reduce_s += old_ring.reduce_s
        self._prior_bytes_sent += old_ring.bytes_sent
        self._prior_bytes_recv += old_ring.bytes_recv
        old_ring.abort_io()
        try:
            self._q.put(None, timeout=1.0)
        except Exception:
            pass
        self._thread.join(timeout=5.0)
        old_ring.close()
        new_ring = TcpRingAllReduce(
            new_rank,
            new_hosts,
            timeout=old_ring.timeout,
            connect_timeout=connect_timeout,
            bind_addr=old_ring.bind_addr,
            send_chunk_bytes=old_ring._send_chunk_bytes,
            streams=old_ring.streams,
            epoch=epoch,
        )
        self.ring = new_ring
        self._q = queue.Queue(maxsize=self._max_inflight)
        with self._cv:
            self._results.clear()
            self._errors.clear()
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def _worker(self) -> None:
        while True:
            item = self._q.get()
            if item is None:
                return
            op, key, payload = item
            try:
                if op == "reduce":
                    res = self.ring.allreduce_sum(payload)
                elif op == "reduce_inplace":
                    res = self.ring.allreduce_sum(payload, in_place=True)
                elif op == "reduce_bf16":
                    res = self.ring.allreduce_sum_bf16(payload)
                elif op == "reduce_bf16_inplace":
                    res = self.ring.allreduce_sum_bf16(payload, in_place=True)
                elif op == "check":
                    self.ring.check_equal(payload)
                    res = None
                else:
                    raise RuntimeError(f"unknown AsyncRingReducer op {op!r}")
                with self._cv:
                    self._results[key] = res
                    self._cv.notify_all()
            except BaseException as e:
                with self._cv:
                    self._errors[key] = e
                    self._cv.notify_all()

    def submit(self, key: str, arr: np.ndarray, *, in_place: bool = False) -> None:
        self._q.put(("reduce_inplace" if in_place else "reduce", key, arr))

    def submit_bf16(self, key: str, arr_u16: np.ndarray, *, in_place: bool = False) -> None:
        self._q.put(("reduce_bf16_inplace" if in_place else "reduce_bf16", key, arr_u16))

    def allreduce_sum_bf16(self, arr_u16: np.ndarray, *, in_place: bool = False) -> np.ndarray:
        self._op_seq += 1
        k = f"__sync_bf16_{self._op_seq}"
        self.submit_bf16(k, arr_u16, in_place=in_place)
        return self.wait(k)

    def wait(self, key: str) -> np.ndarray:
        with self._cv:
            while key not in self._results and key not in self._errors:
                self._cv.wait()
            if key in self._errors:
                raise self._errors.pop(key)
            return self._results.pop(key)

    def allreduce_sum(self, arr: np.ndarray, *, in_place: bool = False) -> np.ndarray:
        self._op_seq += 1
        k = f"__sync_{self._op_seq}"
        self.submit(k, arr, in_place=in_place)
        return self.wait(k)

    def check_equal(self, digest: bytes) -> None:
        self._op_seq += 1
        k = f"__chk_{self._op_seq}"
        self._q.put(("check", k, bytes(digest)))
        self.wait(k)

    def barrier(self, token: bytes = b"\x00" * 8) -> None:
        self.check_equal(token)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._q.put(None)
        self._thread.join(timeout=10.0)
        self.ring.close()


def _subproc_ring_worker(
    rank: int,
    hosts: list[tuple[str, int]],
    timeout: float,
    bind_addr: Optional[str],
    streams: int,
    shm_name: str,
    ctrl_conn,
    done_conn,
    torch_threads: int,
    epoch: int = 0,
    connect_timeout: float = 60.0,
) -> None:
    """Dedicated OS process owning ``TcpRingAllReduce`` with zero Python GIL contention."""
    shm = None
    ring = None
    try:
        try:
            import torch
            torch.set_num_threads(max(1, int(torch_threads)))
        except Exception:
            pass
        shm = _shm.SharedMemory(name=shm_name)
        shm_mv = memoryview(shm.buf)
        ring = TcpRingAllReduce(
            rank,
            hosts,
            timeout=timeout,
            connect_timeout=connect_timeout,
            bind_addr=bind_addr,
            streams=streams,
            epoch=epoch,
        )
        done_conn.send(("READY", None, 0.0, 0, 0, None))
        while True:
            try:
                msg = ctrl_conn.recv()
            except EOFError:
                break
            if msg is None:
                break
            op, key, arg, nbytes = msg
            if op == "close":
                break
            try:
                r0 = ring.reduce_s
                s0 = ring.bytes_sent
                b0 = ring.bytes_recv
                out_bytes = None
                if op == "reduce_fp32":
                    arr = np.frombuffer(shm_mv, dtype=np.float32, count=nbytes // 4, offset=arg)
                    ring.allreduce_sum(arr, in_place=True)
                elif op == "reduce_bf16":
                    arr = np.frombuffer(shm_mv, dtype=np.uint16, count=nbytes // 2, offset=arg)
                    ring.allreduce_sum_bf16(arr, in_place=True)
                elif op == "reduce_fp32_inline":
                    arr = np.frombuffer(bytearray(arg), dtype=np.float32)
                    ring.allreduce_sum(arr, in_place=True)
                    out_bytes = arr.tobytes()
                elif op == "reduce_bf16_inline":
                    arr = np.frombuffer(bytearray(arg), dtype=np.uint16)
                    ring.allreduce_sum_bf16(arr, in_place=True)
                    out_bytes = arr.tobytes()
                elif op == "check":
                    ring.check_equal(arg)
                else:
                    raise RuntimeError(f"unknown SubprocessRingReducer op {op!r}")
                done_conn.send((
                    "OK",
                    key,
                    ring.reduce_s - r0,
                    ring.bytes_sent - s0,
                    ring.bytes_recv - b0,
                    out_bytes,
                ))
            except BaseException as exc:
                tag = "PEER_ERR" if _is_peer_error(exc) else "ERR"
                try:
                    done_conn.send((tag, key, f"{type(exc).__name__}: {exc}", 0, 0, None))
                except Exception:
                    pass
                if tag == "PEER_ERR":
                    ring.abort_io()
                    break
    except BaseException as exc:
        try:
            tag = "INIT_PEER_ERR" if _is_peer_error(exc) else "INIT_ERR"
            done_conn.send((tag, "", f"{type(exc).__name__}: {exc}", 0, 0, None))
        except Exception:
            pass
    finally:
        if ring is not None:
            try:
                ring.close()
            except Exception:
                pass
        if "shm_mv" in locals() and shm_mv is not None:
            try:
                shm_mv.release()
            except Exception:
                pass
        if shm is not None:
            try:
                shm.close()
            except Exception:
                pass
        for conn in (ctrl_conn, done_conn):
            try:
                conn.close()
            except Exception:
                pass


class SubprocessRingReducer(AsyncRingReducer):
    """Out-of-process zero-copy POSIX SHM :class:`AsyncRingReducer`.

    Runs :class:`TcpRingAllReduce` in a dedicated spawned OS process so blocking C++ ``ttnn``
    calls in the trainer (``rm.cpu()``, ``put_sharded()``, CCL dispatch) never stall 100 GbE
    TCP streams on the Python GIL. Persistent gradient buffers allocated via
    :meth:`alloc_shared_tensor` live directly inside the shared memory arena for zero-copy
    in-place reduction.
    """

    def __init__(
        self,
        rank: int,
        hosts: Sequence[tuple[str, int]],
        *,
        timeout: float = 300.0,
        connect_timeout: float = 60.0,
        bind_addr: Optional[str] = None,
        streams: int = 8,
        shm_mib: Optional[int] = None,
        torch_threads: Optional[int] = None,
        epoch: int = 0,
    ):
        self._rank = int(rank)
        self._world = len(hosts)
        self._timeout = float(timeout)
        self._connect_timeout = float(connect_timeout)
        self._bind_addr = bind_addr
        self._streams = max(1, int(streams))
        self._reduce_s = 0.0
        self._bytes_sent = 0
        self._bytes_recv = 0
        self._op_seq = 0
        self._closed = False
        self._aborted = False
        self.ring = self

        if shm_mib is None:
            shm_mib = max(128, int(os.environ.get("TT_BIO_XHOST_SHM_MIB", "1280") or 1280))
        if torch_threads is None:
            env_tt = os.environ.get("TT_BIO_XHOST_PROC_TORCH_THREADS", "").strip()
            torch_threads = int(env_tt) if env_tt else (1 if int(streams) >= 8 else 4)
        self._torch_threads = int(torch_threads)

        total_bytes = int(shm_mib) << 20
        scratch_bytes = min(256 << 20, total_bytes // 4)
        self._main_bytes = total_bytes - scratch_bytes
        self._scratch_start = (self._main_bytes + 63) & ~63
        self._scratch_end = total_bytes
        self._scratch_bytes = self._scratch_end - self._scratch_start
        self._scratch_pos = self._scratch_start
        self._scratch_inflight = 0

        self._shm = _shm.SharedMemory(create=True, size=total_bytes)
        self._shm_addr = ctypes.addressof(ctypes.c_char.from_buffer(self._shm.buf))
        self._alloc_pos = 0
        self._alloc_map: Dict[object, tuple[int, int, tuple[int, ...], object, object]] = {}

        self._inflight: Dict[str, tuple] = {}
        self._ready: Dict[str, np.ndarray] = {}
        self._errors: Dict[str, BaseException] = {}
        self._ctrl_send = None
        self._done_recv = None
        self._proc = None
        atexit.register(self.close)

        if self._world > 1:
            self._spawn_worker(list(hosts), epoch=epoch, connect_timeout=self._connect_timeout)

    def _spawn_worker(
        self,
        hosts: list[tuple[str, int]],
        *,
        epoch: int = 0,
        connect_timeout: float = 60.0,
    ) -> None:
        ctx = _mp.get_context("spawn")
        p_ctrl, c_ctrl = ctx.Pipe(duplex=False)
        c_done, p_done = ctx.Pipe(duplex=False)
        # Note: Pipe(duplex=False) returns (recv_conn, send_conn)
        self._ctrl_send = c_ctrl
        self._done_recv = c_done
        self._aborted = False
        self._proc = ctx.Process(
            target=_subproc_ring_worker,
            args=(
                self._rank,
                list(hosts),
                float(self._timeout),
                self._bind_addr,
                self._streams,
                self._shm.name,
                p_ctrl,
                p_done,
                self._torch_threads,
                int(epoch),
                float(connect_timeout),
            ),
            daemon=True,
        )
        self._proc.start()
        p_ctrl.close()
        p_done.close()

        try:
            tag, _k, err, _s, _r, _ob = self._done_recv.recv()
        except (EOFError, OSError) as exc:
            self._stop_worker()
            raise RingPeerError("SubprocessRingReducer worker exited during startup") from exc
        if tag == "INIT_PEER_ERR":
            self._stop_worker()
            raise RingPeerError(f"SubprocessRingReducer startup peer error: {err}")
        if tag != "READY":
            self._stop_worker()
            raise RuntimeError(f"SubprocessRingReducer startup failed: {err}")

    def _stop_worker(self, *, fast: bool = False) -> None:
        if not fast and self._ctrl_send is not None:
            try:
                self._ctrl_send.send(("close", "", 0, 0))
            except Exception:
                pass
        if self._proc is not None:
            try:
                if fast:
                    if self._proc.is_alive():
                        self._proc.terminate()
                    self._proc.join(timeout=1.0)
                    if self._proc.is_alive():
                        self._proc.kill()
                        self._proc.join(timeout=1.0)
                else:
                    self._proc.join(timeout=2.0)
                    if self._proc.is_alive():
                        self._proc.terminate()
                        self._proc.join(timeout=1.0)
                    if self._proc.is_alive():
                        self._proc.kill()
                        self._proc.join(timeout=1.0)
            except Exception:
                pass
            self._proc = None
        for attr in ("_ctrl_send", "_done_recv"):
            conn = getattr(self, attr, None)
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
                setattr(self, attr, None)

    def abort_io(self) -> None:
        """Immediately terminate the worker process to unblock stalled TCP I/O while keeping SHM intact."""
        self._aborted = True
        if self._proc is not None:
            try:
                if self._proc.is_alive():
                    self._proc.terminate()
            except Exception:
                pass

    def rebuild(
        self,
        new_rank: int,
        new_hosts: Sequence[tuple[str, int]],
        *,
        epoch: int = 0,
        connect_timeout: float = 10.0,
    ) -> None:
        """Rebuild the ring worker on ``new_hosts`` while keeping the POSIX SHM arena and cached views."""
        self._stop_worker(fast=True)
        self._inflight.clear()
        self._ready.clear()
        self._errors.clear()
        self._scratch_pos = self._scratch_start
        self._scratch_inflight = 0
        self._rank = int(new_rank)
        self._world = len(new_hosts)
        self._aborted = False
        if self._world > 1:
            self._spawn_worker(list(new_hosts), epoch=epoch, connect_timeout=connect_timeout)

    @property
    def rank(self) -> int:
        return self._rank

    @property
    def world(self) -> int:
        return self._world

    @property
    def reduce_s(self) -> float:
        return self._reduce_s

    @property
    def bytes_sent(self) -> int:
        return self._bytes_sent

    @property
    def bytes_recv(self) -> int:
        return self._bytes_recv

    def alloc_shared_tensor(self, key: object, shape: tuple[int, ...], dtype):
        """Allocate or reuse a 64-byte-aligned persistent tensor inside the SHM arena."""
        import math
        import torch

        shape_t = tuple(int(d) for d in shape)
        prev = self._alloc_map.get(key)
        if prev is not None and prev[2] == shape_t and prev[3] == dtype:
            return prev[4]
        numel = int(math.prod(shape_t))
        elem_b = int(torch.empty((), dtype=dtype).element_size())
        nbytes = numel * elem_b
        off = (self._alloc_pos + 63) & ~63
        if nbytes == 0 or off + nbytes > self._main_bytes:
            return torch.empty(shape_t, dtype=dtype)
        t = torch.frombuffer(self._shm.buf, dtype=dtype, count=numel, offset=off).reshape(shape_t)
        self._alloc_pos = off + nbytes
        self._alloc_map[key] = (off, nbytes, shape_t, dtype, t)
        return t

    def _poll_one(self) -> None:
        if self._done_recv is None or self._aborted:
            raise RingPeerError("SubprocessRingReducer worker is not active")
        try:
            tag, key, val, d_sent, d_recv, out_bytes = self._done_recv.recv()
        except (EOFError, OSError, ValueError) as exc:
            raise RingPeerError(f"SubprocessRingReducer worker pipe closed: {exc}") from exc
        meta = self._inflight.pop(key, None)
        if meta is not None and meta[0] == "scratch":
            self._scratch_inflight = max(0, self._scratch_inflight - 1)
            if self._scratch_inflight == 0:
                self._scratch_pos = self._scratch_start
        if tag == "PEER_ERR":
            self._errors[key] = RingPeerError(str(val))
            return
        if tag != "OK":
            self._errors[key] = RuntimeError(str(val))
            return
        self._reduce_s += float(val)
        self._bytes_sent += int(d_sent)
        self._bytes_recv += int(d_recv)
        if meta is None or meta[0] == "check":
            self._ready[key] = None
            return
        kind = meta[0]
        if kind == "shm":
            _, arr, in_place = meta
            self._ready[key] = arr if in_place else arr.copy()
        elif kind == "scratch":
            _, arr, off, nbytes, np_dt, shp, in_place = meta
            view = np.frombuffer(self._shm.buf, dtype=np_dt, count=nbytes // np.dtype(np_dt).itemsize, offset=off).reshape(shp)
            if in_place:
                np.copyto(arr, view)
                self._ready[key] = arr
            else:
                self._ready[key] = view.copy()
        elif kind == "inline":
            _, arr, np_dt, shp, in_place = meta
            view = np.frombuffer(out_bytes, dtype=np_dt).reshape(shp)
            if in_place:
                np.copyto(arr, view)
                self._ready[key] = arr
            else:
                self._ready[key] = view.copy()

    def _submit_array(self, op: str, key: str, arr: np.ndarray, np_dt, *, in_place: bool) -> None:
        a = np.ascontiguousarray(arr, dtype=np_dt)
        orig = arr if (in_place and arr.dtype == np.dtype(np_dt) and arr.flags.c_contiguous) else a
        nbytes = int(orig.nbytes)
        if self._world <= 1 or nbytes == 0:
            self._ready[key] = orig if in_place else orig.copy()
            return
        if self._ctrl_send is None or self._aborted:
            raise RingPeerError("SubprocessRingReducer worker is not active")
        ptr = int(orig.__array_interface__["data"][0])
        try:
            if in_place and self._shm_addr <= ptr and ptr + nbytes <= self._shm_addr + self._main_bytes:
                off = ptr - self._shm_addr
                self._inflight[key] = ("shm", orig, True)
                self._ctrl_send.send((op, key, off, nbytes))
                return
            if nbytes <= self._scratch_bytes:
                off = (self._scratch_pos + 63) & ~63
                if off + nbytes > self._scratch_end:
                    while self._scratch_inflight > 0:
                        self._poll_one()
                    off = self._scratch_start
                self._scratch_pos = off + nbytes
                self._scratch_inflight += 1
                dst = np.frombuffer(self._shm.buf, dtype=np_dt, count=orig.size, offset=off).reshape(orig.shape)
                np.copyto(dst, orig)
                self._inflight[key] = ("scratch", orig, off, nbytes, np_dt, orig.shape, in_place)
                self._ctrl_send.send((op, key, off, nbytes))
                return
            self._inflight[key] = ("inline", orig, np_dt, orig.shape, in_place)
            self._ctrl_send.send((op + "_inline", key, orig.tobytes(), nbytes))
        except (BrokenPipeError, EOFError, OSError, ValueError) as exc:
            raise RingPeerError(f"SubprocessRingReducer submit failed: {exc}") from exc

    def submit(self, key: str, arr: np.ndarray, *, in_place: bool = False) -> None:
        self._submit_array("reduce_fp32", key, arr, np.float32, in_place=in_place)

    def submit_bf16(self, key: str, arr_u16: np.ndarray, *, in_place: bool = False) -> None:
        self._submit_array("reduce_bf16", key, arr_u16, np.uint16, in_place=in_place)

    def wait(self, key: str) -> np.ndarray:
        while key not in self._ready and key not in self._errors:
            self._poll_one()
        if key in self._errors:
            raise self._errors.pop(key)
        return self._ready.pop(key)

    def check_equal(self, digest: bytes) -> None:
        if self._world <= 1:
            return
        if self._ctrl_send is None or self._aborted:
            raise RingPeerError("SubprocessRingReducer worker is not active")
        self._op_seq += 1
        k = f"__chk_{self._op_seq}"
        self._inflight[k] = ("check",)
        try:
            self._ctrl_send.send(("check", k, bytes(digest), 0))
        except (BrokenPipeError, EOFError, OSError, ValueError) as exc:
            raise RingPeerError(f"SubprocessRingReducer check_equal failed: {exc}") from exc
        self.wait(k)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._stop_worker(fast=False)
        self._alloc_map.clear()
        self._inflight.clear()
        self._ready.clear()
        self._errors.clear()
        try:
            self._shm.close()
        except Exception:
            pass
        try:
            self._shm.unlink()
        except FileNotFoundError:
            pass
        except Exception:
            pass


def reduce_named_arrays(
    ring,
    arrays: Dict[str, Optional[np.ndarray]],
    shapes: Dict[str, tuple[int, ...]],
    *,
    keys: Optional[Sequence[str]] = None,
    buckets: int = 1,
    dtype: str = "fp32",
) -> Dict[str, np.ndarray]:
    """All-reduce a named dict of float32 arrays across ``ring`` in deterministic key order.

    Keys missing from ``arrays`` or mapped to ``None`` are zero-filled to ``shapes[k]`` so every
    host sends identical byte lengths even when a parameter had no local gradient on one rank.
    When ``ring`` is an :class:`AsyncRingReducer` and ``buckets > 1``, keys are partitioned into
    roughly equal-element buckets and pipelined through ``submit``/``wait`` with zero redundant
    intermediate buffer copies. Set ``dtype="bf16"`` (opt-in) to halve TCP wire volume with fp32
    accumulation and bit-identical output across all hosts.
    """
    import math as _math

    if dtype not in ("fp32", "bf16"):
        raise ValueError(f"reduce_named_arrays dtype must be 'fp32' or 'bf16', got {dtype!r}")
    ordered = sorted(shapes) if keys is None else list(keys)
    if not ordered:
        return {}
    if ring.world <= 1:
        out: Dict[str, np.ndarray] = {}
        for k in ordered:
            arr = arrays.get(k)
            shp = tuple(int(d) for d in shapes[k])
            if arr is None:
                out[k] = np.zeros(shp, dtype=np.float32)
            else:
                out[k] = np.ascontiguousarray(arr, dtype=np.float32).reshape(shp).copy()
        return out

    sizes = [int(_math.prod(shapes[k])) for k in ordered]
    n_buckets = max(1, min(int(buckets), len(ordered))) if isinstance(ring, AsyncRingReducer) else 1
    groups: list[list[tuple[str, tuple[int, ...], int]]] = []
    if n_buckets <= 1:
        groups.append([(k, tuple(int(d) for d in shapes[k]), sz) for k, sz in zip(ordered, sizes)])
    else:
        total = sum(sizes)
        target = max(1, (total + n_buckets - 1) // n_buckets)
        cur: list[tuple[str, tuple[int, ...], int]] = []
        cur_sz = 0
        for k, sz in zip(ordered, sizes):
            if cur and cur_sz >= target and len(groups) < n_buckets - 1:
                groups.append(cur)
                cur = []
                cur_sz = 0
            cur.append((k, tuple(int(d) for d in shapes[k]), sz))
            cur_sz += sz
        if cur:
            groups.append(cur)

    use_bf16 = (dtype == "bf16")

    def _pack_f32(grp):
        tot = sum(sz for _, _, sz in grp)
        flat = np.empty(tot, dtype=np.float32)
        off = 0
        for k, _shp, sz in grp:
            arr = arrays.get(k)
            if arr is None:
                flat[off:off + sz] = 0.0
            else:
                flat[off:off + sz] = np.asarray(arr, dtype=np.float32).ravel()
            off += sz
        return flat

    def _pack_bf16(grp):
        return _f32_to_bf16_u16(_pack_f32(grp))

    def _unpack_f32(grp, flat, dst):
        off = 0
        for k, shp, sz in grp:
            dst[k] = flat[off:off + sz].reshape(shp)
            off += sz

    def _unpack_bf16(grp, flat_u16, dst):
        flat = _bf16_u16_to_f32(flat_u16)
        _unpack_f32(grp, flat, dst)

    out = {}
    if isinstance(ring, AsyncRingReducer) and len(groups) > 1:
        bkeys = []
        for bi, grp in enumerate(groups):
            bk = f"__rna_{bi}"
            if use_bf16:
                ring.submit_bf16(bk, _pack_bf16(grp), in_place=True)
            else:
                ring.submit(bk, _pack_f32(grp), in_place=True)
            bkeys.append((bk, grp))
        for bk, grp in bkeys:
            res = ring.wait(bk)
            if use_bf16:
                _unpack_bf16(grp, res, out)
            else:
                _unpack_f32(grp, res, out)
    else:
        for grp in groups:
            if use_bf16:
                _unpack_bf16(grp, ring.allreduce_sum_bf16(_pack_bf16(grp), in_place=True), out)
            else:
                _unpack_f32(grp, ring.allreduce_sum(_pack_f32(grp), in_place=True), out)
    return out


def sync_step_finite_vec(
    local_ok: bool,
    host_ring=None,
    *,
    break_reduce: bool = False,
) -> tuple[bool, list[int]]:
    """Return ``(all_ok, nan_ranks)`` across all active hosts in ``host_ring``.

    Uses a tiny ``4 * H``-byte fp32 ring all-reduce so every Galaxy sees the exact same
    per-host finiteness mask (enabling deterministic single-host NaN culprit eviction).
    """
    ok = bool(local_ok)
    if host_ring is None or getattr(host_ring, "world", 1) <= 1 or break_reduce:
        return ok, ([] if ok else [0])
    world = int(host_ring.world)
    rank = int(host_ring.rank)
    vec = np.zeros(world, dtype=np.float32)
    if not ok:
        vec[rank] = 1.0
    reduced = host_ring.allreduce_sum(vec)
    nan_ranks = [i for i in range(world) if float(reduced[i]) != 0.0]
    return (len(nan_ranks) == 0), nan_ranks


def sync_step_finite(
    local_ok: bool,
    host_ring=None,
    *,
    break_reduce: bool = False,
) -> bool:
    """Return True iff every rank in ``host_ring`` reports ``local_ok=True``.

    Uses a tiny fp32 ring all-reduce so every Galaxy makes the exact same skip/step
    decision (matching PyTorch AMP GradScaler semantics across a distributed ring).
    """
    all_ok, _ = sync_step_finite_vec(local_ok, host_ring, break_reduce=break_reduce)
    return all_ok


def sync_step_commit(
    local_ok: bool,
    host_ring=None,
    *,
    break_reduce: bool = False,
) -> bool:
    """Two-phase commit barrier executed BEFORE ``optimizer.step()`` mutates any state.

    Phase 1 exchanges per-host readiness/finiteness votes across the active ring.
    Phase 2 confirms via a consensus ring barrier that every active host observed the
    exact same commit/abort decision. If any peer fails before Phase 2 completes,
    :class:`RingPeerError` is raised before any weight, moment, or EMA tensor is mutated.
    """
    ok = bool(local_ok)
    if host_ring is None or getattr(host_ring, "world", 1) <= 1 or break_reduce:
        return ok
    all_ok, _ = sync_step_finite_vec(ok, host_ring, break_reduce=False)
    token = b"COMMIT_1" if all_ok else b"ABORT_00"
    host_ring.check_equal(token)
    return all_ok


def compute_elastic_grad_scale(
    world: int,
    micro_bs: int,
    serial_accum: int,
    active_hosts: int,
) -> float:
    """Exact ``1 / global_batch_size`` gradient divisor for the current active ring size."""
    gbs = max(1, int(world) * int(micro_bs) * int(serial_accum) * int(active_hosts))
    return 1.0 / float(gbs)


def compute_elastic_examples(
    world: int,
    micro_bs: int,
    serial_accum: int,
    active_hosts: int,
) -> int:
    """Exact global examples processed in one optimizer step by ``active_hosts`` Galaxies."""
    return int(max(1, int(world)) * max(1, int(micro_bs)) * max(1, int(serial_accum)) * max(1, int(active_hosts)))


class ElasticShardTracker:
    """Monotonic epoch-offset DataLoader sharder with zero duplicate batches across shrinks.

    In epoch 0 (no shrinks), ``slot(step_idx) == step_idx * host_world + host_rank`` (exact
    parity with static multi-host runs). On every ``ring_shrink``, the epoch base advances by
    all slots consumed in the prior epoch so shrinking ``6 -> 5 -> 4`` never rewinds into
    already-consumed batch indices and never assigns duplicate batches across surviving hosts.
    """

    def __init__(self, host_rank: int, host_world: int, *, start_step: int = 0):
        self.host_rank = int(host_rank)
        self.host_world = max(1, int(host_world))
        self.epoch_start_step = int(start_step)
        self.shard_offset = int(start_step) * self.host_world

    def slot(self, step_idx: int) -> int:
        return self.shard_offset + (int(step_idx) - self.epoch_start_step) * self.host_world + self.host_rank

    def on_shrink(self, next_step: int, new_host_rank: int, new_host_world: int) -> None:
        nxt = int(next_step)
        delta_steps = max(0, nxt - self.epoch_start_step)
        self.shard_offset += delta_steps * self.host_world
        self.epoch_start_step = nxt
        self.host_rank = int(new_host_rank)
        self.host_world = max(1, int(new_host_world))


def _ctrl_rpc(
    host: str,
    port: int,
    msg: dict[str, Any],
    *,
    timeout: float = 0.5,
) -> tuple[Optional[dict[str, Any]], Optional[BaseException]]:
    """Send one newline-delimited JSON RPC to a peer's elastic control server."""
    raw = (json.dumps(msg, separators=(",", ":")) + "\n").encode("utf-8")
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.settimeout(max(0.05, float(timeout)))
        s.connect((host, int(port)))
        s.sendall(raw)
        buf = bytearray()
        while True:
            chunk = s.recv(4096)
            if not chunk:
                break
            nl = chunk.find(b"\n")
            if nl >= 0:
                buf.extend(chunk[:nl])
                break
            buf.extend(chunk)
            if len(buf) > 1 << 20:
                raise RuntimeError("elastic control response exceeded 1 MiB")
        if not buf:
            return None, ConnectionError("empty control response")
        return json.loads(buf.decode("utf-8")), None
    except BaseException as exc:
        return None, exc
    finally:
        try:
            s.close()
        except OSError:
            pass


def _is_conn_refused(exc: Optional[BaseException]) -> bool:
    if isinstance(exc, ConnectionRefusedError):
        return True
    if isinstance(exc, OSError) and getattr(exc, "errno", None) == errno.ECONNREFUSED:
        return True
    return False


class _ElasticControlServer:
    """Lightweight background TCP JSON control server for elastic membership agreement."""

    def __init__(
        self,
        bind_host: str,
        bind_port: int,
        *,
        on_shrink_notify: Optional[Callable[[int], None]] = None,
    ):
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self.epoch: int = 0
        self.in_shrink_epoch: int = -1
        self.joined: dict[int, dict[int, dict[str, Any]]] = {}
        self.committed: dict[int, dict[str, Any]] = {}
        self.aborted: dict[int, dict[str, Any]] = {}
        self._on_shrink_notify = on_shrink_notify
        self._closed = False

        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        bh = bind_host if bind_host not in ("", "*") else "0.0.0.0"
        try:
            srv.bind((bh, int(bind_port)))
        except OSError as e:
            if e.errno == errno.EADDRNOTAVAIL and bh != "0.0.0.0":
                bh = "0.0.0.0"
                srv.bind((bh, int(bind_port)))
            else:
                srv.close()
                raise
        self.bound_endpoint = (bh, int(bind_port))
        srv.listen(64)
        srv.settimeout(0.5)
        self._srv = srv
        self._thread = threading.Thread(target=self._serve, name=f"elastic-ctrl-{bind_port}", daemon=True)
        self._thread.start()

    def enter_shrink(self, epoch: int, self_id: int, info: dict[str, Any]) -> None:
        with self._cv:
            self.in_shrink_epoch = int(epoch)
            self.joined.setdefault(int(epoch), {})[int(self_id)] = dict(info)
            self._cv.notify_all()

    def leave_shrink(self, new_epoch: int) -> None:
        with self._cv:
            self.epoch = int(new_epoch)
            self.in_shrink_epoch = -1
            self._cv.notify_all()

    def _serve(self) -> None:
        while not self._closed:
            try:
                conn, _ = self._srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            try:
                conn.settimeout(1.5)
                buf = bytearray()
                while True:
                    chunk = conn.recv(4096)
                    if not chunk:
                        break
                    nl = chunk.find(b"\n")
                    if nl >= 0:
                        buf.extend(chunk[:nl])
                        break
                    buf.extend(chunk)
                    if len(buf) > 1 << 20:
                        break
                if buf:
                    msg = json.loads(buf.decode("utf-8"))
                    resp = self._handle(msg)
                    conn.sendall((json.dumps(resp, separators=(",", ":")) + "\n").encode("utf-8"))
            except Exception:
                pass
            finally:
                try:
                    conn.close()
                except OSError:
                    pass

    def _handle(self, msg: dict[str, Any]) -> dict[str, Any]:
        mtype = str(msg.get("type", ""))
        ep = int(msg.get("epoch", -1))
        notify_ep: Optional[int] = None
        with self._cv:
            if mtype == "shrink_req":
                if ep >= self.epoch and self.in_shrink_epoch != ep:
                    notify_ep = ep
                resp: dict[str, Any] = {
                    "ok": True,
                    "epoch": self.epoch,
                    "in_shrink": (self.in_shrink_epoch == ep),
                }
            elif mtype == "probe":
                if ep < self.epoch:
                    resp = {"ok": False, "status": "stale_epoch", "current_epoch": self.epoch}
                elif ep in self.committed:
                    resp = {"ok": True, "status": "committed", "commit": self.committed[ep]}
                elif ep in self.aborted:
                    resp = {"ok": True, "status": "aborted", "abort": self.aborted[ep]}
                else:
                    st = "in_shrink" if self.in_shrink_epoch == ep else "not_in_shrink"
                    resp = {"ok": True, "status": st, "epoch": self.epoch}
            elif mtype == "join":
                if ep < self.epoch:
                    resp = {"ok": False, "status": "stale_epoch", "current_epoch": self.epoch}
                elif ep in self.committed:
                    resp = {"ok": True, "status": "committed", "commit": self.committed[ep]}
                elif ep in self.aborted:
                    resp = {"ok": True, "status": "aborted", "abort": self.aborted[ep]}
                elif self.in_shrink_epoch != ep:
                    if ep >= self.epoch:
                        notify_ep = ep
                    resp = {"ok": True, "status": "not_in_shrink", "epoch": self.epoch}
                else:
                    src = int(msg["from"])
                    self.joined.setdefault(ep, {})[src] = {
                        "step": int(msg.get("step", 0)),
                        "opt_step": int(msg.get("opt_step", 0)),
                        "reason": str(msg.get("reason", "peer_dropped")),
                        "exclude": [int(x) for x in (msg.get("exclude") or ())],
                    }
                    self._cv.notify_all()
                    resp = {"ok": True, "status": "joined", "epoch": ep}
            elif mtype == "commit":
                self.committed[ep] = dict(msg)
                self._cv.notify_all()
                resp = {"ok": True, "status": "commit_ack"}
            elif mtype == "abort":
                self.aborted[ep] = dict(msg)
                self._cv.notify_all()
                resp = {"ok": True, "status": "abort_ack"}
            else:
                resp = {"ok": False, "status": "unknown_type"}
        if notify_ep is not None and self._on_shrink_notify is not None:
            try:
                self._on_shrink_notify(notify_ep)
            except Exception:
                pass
        return resp

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._srv.close()
        except OSError:
            pass
        self._thread.join(timeout=2.0)


class ElasticRingReducer(AsyncRingReducer):
    """Elastic cross-Galaxy TCP ring reducer supporting fast zero-restart host drop-out.

    Subclasses :class:`AsyncRingReducer` so all pipelined callers in ``spmd_rfd4.py``,
    ``ccl.py``, and ``rfd4_run.py`` transparently reuse zero-copy POSIX SHM buffers across
    ring shrinks without resetting TT-Metal or recapturing device traces.
    """

    def __init__(
        self,
        rank: int,
        hosts: Sequence[tuple[str, int]],
        *,
        timeout: float = 45.0,
        connect_timeout: float = 60.0,
        bind_addr: Optional[str] = None,
        streams: int = _DEFAULT_RING_STREAMS,
        use_subproc: bool = True,
        use_async: bool = True,
        min_healthy_galaxies: int = 1,
        max_consecutive_nan_skips: int = 3,
        ctrl_hosts: Optional[Sequence[tuple[str, int]]] = None,
        ctrl_port_offset: int = 100,
        handshake_timeout: float = 15.0,
        probe_window_s: float = 1.5,
        shm_mib: Optional[int] = None,
        torch_threads: Optional[int] = None,
    ):
        self.initial_hosts: list[tuple[str, int]] = [(str(h), int(p)) for h, p in hosts]
        if not (0 <= int(rank) < len(self.initial_hosts)):
            raise ValueError(f"rank {rank} outside initial hosts {len(self.initial_hosts)}")
        self.self_id: int = int(rank)
        self.alive_ids: list[int] = list(range(len(self.initial_hosts)))
        self.epoch: int = 0
        self.timeout = float(timeout)
        self.connect_timeout = float(connect_timeout)
        self.bind_addr = bind_addr
        self.streams = max(1, int(streams))
        self.use_subproc = bool(use_subproc)
        self.use_async = bool(use_async)
        self.min_healthy_galaxies = max(1, int(min_healthy_galaxies))
        self.max_consecutive_nan_skips = max(1, int(max_consecutive_nan_skips))
        self.handshake_timeout = max(1.0, float(handshake_timeout))
        self.probe_window_s = max(0.05, float(probe_window_s))
        self._consecutive_nan: dict[int, int] = {}
        self._sync_results: Dict[str, np.ndarray] = {}
        self._closed = False
        self._op_seq = 0
        self._prior_reduce_s = 0.0
        self._prior_bytes_sent = 0
        self._prior_bytes_recv = 0
        self.ring = self

        # Format host identifiers as bare IP when all IPs are unique (matches cluster_supervisor.py),
        # or 'ip:port' when multiple logical hosts share loopback IP in unit tests.
        ips = [h for h, _ in self.initial_hosts]
        self._unique_ips = (len(set(ips)) == len(ips))

        if ctrl_hosts is not None:
            self.initial_ctrl_hosts = [(str(h), int(p)) for h, p in ctrl_hosts]
            if len(self.initial_ctrl_hosts) != len(self.initial_hosts):
                raise ValueError("ctrl_hosts length must match hosts length")
        else:
            off = int(ctrl_port_offset)
            self.initial_ctrl_hosts = [(h, p + off) for h, p in self.initial_hosts]

        self_ctrl_host, self_ctrl_port = self.initial_ctrl_hosts[self.self_id]
        if bind_addr is not None:
            bh, _ = parse_bind_addr(bind_addr, self.initial_hosts[self.self_id][1])
            ctrl_bind_host = bh
        else:
            ctrl_bind_host = self_ctrl_host
        self._ctrl = _ElasticControlServer(
            ctrl_bind_host,
            self_ctrl_port,
            on_shrink_notify=self._on_remote_shrink_notify,
        )

        self._backend = self._create_backend(
            self.self_id,
            self.initial_hosts,
            epoch=0,
            connect_timeout=self.connect_timeout,
            shm_mib=shm_mib,
            torch_threads=torch_threads,
        )
        atexit.register(self.close)

    def _create_backend(
        self,
        rank: int,
        hosts: Sequence[tuple[str, int]],
        *,
        epoch: int,
        connect_timeout: float,
        shm_mib: Optional[int] = None,
        torch_threads: Optional[int] = None,
    ):
        if self.use_async and self.use_subproc:
            return SubprocessRingReducer(
                rank,
                hosts,
                timeout=self.timeout,
                connect_timeout=connect_timeout,
                bind_addr=self.bind_addr,
                streams=self.streams,
                shm_mib=shm_mib,
                torch_threads=torch_threads,
                epoch=epoch,
            )
        raw = TcpRingAllReduce(
            rank,
            hosts,
            timeout=self.timeout,
            connect_timeout=connect_timeout,
            bind_addr=self.bind_addr,
            streams=self.streams,
            epoch=epoch,
        )
        return AsyncRingReducer(raw) if self.use_async else raw

    def _on_remote_shrink_notify(self, req_epoch: int) -> None:
        if req_epoch >= self.epoch:
            self.abort_io()

    def format_host_id(self, orig_id: int) -> str:
        h, p = self.initial_hosts[int(orig_id)]
        return h if self._unique_ips else f"{h}:{p}"

    @property
    def rank(self) -> int:
        return self.alive_ids.index(self.self_id)

    @property
    def world(self) -> int:
        return len(self.alive_ids)

    @property
    def alive_hosts(self) -> list[tuple[str, int]]:
        return [self.initial_hosts[i] for i in self.alive_ids]

    @property
    def reduce_s(self) -> float:
        return self._prior_reduce_s + float(getattr(self._backend, "reduce_s", 0.0))

    @property
    def bytes_sent(self) -> int:
        return self._prior_bytes_sent + int(getattr(self._backend, "bytes_sent", 0))

    @property
    def bytes_recv(self) -> int:
        return self._prior_bytes_recv + int(getattr(self._backend, "bytes_recv", 0))

    def alloc_shared_tensor(self, key: object, shape: tuple[int, ...], dtype):
        if hasattr(self._backend, "alloc_shared_tensor"):
            return self._backend.alloc_shared_tensor(key, shape, dtype)
        import torch
        return torch.empty(tuple(int(d) for d in shape), dtype=dtype)

    def abort_io(self) -> None:
        b = getattr(self, "_backend", None)
        if b is not None and hasattr(b, "abort_io"):
            b.abort_io()

    def submit(self, key: str, arr: np.ndarray, *, in_place: bool = False) -> None:
        if isinstance(self._backend, AsyncRingReducer):
            self._backend.submit(key, arr, in_place=in_place)
        else:
            res = self._backend.allreduce_sum(arr, in_place=in_place)
            self._sync_results[key] = res

    def submit_bf16(self, key: str, arr_u16: np.ndarray, *, in_place: bool = False) -> None:
        if isinstance(self._backend, AsyncRingReducer):
            self._backend.submit_bf16(key, arr_u16, in_place=in_place)
        else:
            res = self._backend.allreduce_sum_bf16(arr_u16, in_place=in_place)
            self._sync_results[key] = res

    def wait(self, key: str) -> np.ndarray:
        if isinstance(self._backend, AsyncRingReducer):
            return self._backend.wait(key)
        return self._sync_results.pop(key)

    def allreduce_sum(self, arr: np.ndarray, *, in_place: bool = False) -> np.ndarray:
        return self._backend.allreduce_sum(arr, in_place=in_place)

    def allreduce_sum_bf16(self, arr_u16: np.ndarray, *, in_place: bool = False) -> np.ndarray:
        return self._backend.allreduce_sum_bf16(arr_u16, in_place=in_place)

    def check_equal(self, digest: bytes) -> None:
        self._backend.check_equal(digest)

    def observe_nan_ranks(self, nan_ranks: Sequence[int]) -> Optional[int]:
        """Track consecutive single-host NaN skips; return evicted ``orig_id`` if threshold hit.

        Only blames a peer when EXACTLY ONE active host reported ``nan_local=True`` while all
        other active hosts reported ``nan_local=False``. Resets all counters on any clean step
        or multi-host NaN spike.
        """
        if len(nan_ranks) == 1 and len(self.alive_ids) > 1:
            culprit_orig = self.alive_ids[int(nan_ranks[0])]
            cnt = self._consecutive_nan.get(culprit_orig, 0) + 1
            self._consecutive_nan = {culprit_orig: cnt}
            if cnt >= self.max_consecutive_nan_skips:
                return culprit_orig
            return None
        self._consecutive_nan.clear()
        return None

    def _broadcast_ctrl(
        self,
        target_ids: Sequence[int],
        msg: dict[str, Any],
        *,
        timeout: float = 0.5,
    ) -> dict[int, tuple[Optional[dict[str, Any]], Optional[BaseException]]]:
        targets = [int(i) for i in target_ids if int(i) != self.self_id]
        if not targets:
            return {}
        out: dict[int, tuple[Optional[dict[str, Any]], Optional[BaseException]]] = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(16, len(targets))) as ex:
            futs = {
                ex.submit(_ctrl_rpc, self.initial_ctrl_hosts[i][0], self.initial_ctrl_hosts[i][1], msg, timeout=timeout): i
                for i in targets
            }
            for f, tid in futs.items():
                try:
                    out[tid] = f.result()
                except BaseException as exc:
                    out[tid] = (None, exc)
        return out

    def shrink(
        self,
        *,
        step: int,
        opt_step: int,
        reason: str = "peer_timeout",
        exclude_ids: Sequence[int] = (),
    ) -> dict[str, Any]:
        """Run lightweight control-plane membership handshake and rebuild data ring on survivors.

        Guarantees zero split-brain (single deterministic lowest-index coordinator commits
        ``alive_ids``, verifies identical ``opt_step`` across survivors, rebuilds ring with
        epoch-tagged handshake, and verifies ``check_equal(membership_sig)``).
        Raises :class:`ElasticMinHostsError` if survivors fall below ``min_healthy_galaxies``,
        or :class:`ElasticEvictedError` if this host was left behind by a higher epoch.
        """
        t0 = time.monotonic()
        ep = self.epoch
        excluded = {int(x) for x in exclude_ids if int(x) != self.self_id}
        self_info = {
            "step": int(step),
            "opt_step": int(opt_step),
            "reason": str(reason),
            "exclude": sorted(excluded),
        }
        self._ctrl.enter_shrink(ep, self.self_id, self_info)
        self.abort_io()

        # Immediately wake all other active peers so non-adjacent hosts exit blocked ring I/O in < 5 ms.
        other_alive = [i for i in self.alive_ids if i != self.self_id and i not in excluded]
        self._broadcast_ctrl(
            other_alive,
            {
                "type": "shrink_req",
                "epoch": ep,
                "step": int(step),
                "from": self.self_id,
                "reason": str(reason),
                "exclude": sorted(excluded),
            },
            timeout=0.4,
        )

        deadline = t0 + self.handshake_timeout
        refused_counts: dict[int, int] = {}
        commit_msg: Optional[dict[str, Any]] = None
        coord_started_at: Optional[float] = None

        while time.monotonic() < deadline:
            with self._ctrl._lock:
                if ep in self._ctrl.committed:
                    commit_msg = dict(self._ctrl.committed[ep])
                    break
                if ep in self._ctrl.aborted:
                    ab = dict(self._ctrl.aborted[ep])
                    raise ElasticMinHostsError(
                        f"elastic shrink aborted at step {step}: {len(ab.get('alive_ids', []))} "
                        f"survivors < min_healthy_galaxies={ab.get('min_healthy_galaxies', self.min_healthy_galaxies)}"
                    )

            candidates = [i for i in self.alive_ids if i not in excluded]
            lower = [i for i in candidates if i < self.self_id]

            # Step 1: Try joining any lower-indexed surviving host (lowest live host coordinates).
            active_lower_coord: Optional[int] = None
            if lower:
                join_msg = {
                    "type": "join",
                    "epoch": ep,
                    "from": self.self_id,
                    "step": int(step),
                    "opt_step": int(opt_step),
                    "reason": str(reason),
                    "exclude": sorted(excluded),
                }
                res_map = self._broadcast_ctrl(lower, join_msg, timeout=0.35)
                lower_all_refused = True
                for lid in lower:
                    resp, exc = res_map.get(lid, (None, ConnectionError("no response")))
                    if resp is not None:
                        st = resp.get("status")
                        if st == "stale_epoch":
                            raise ElasticEvictedError(
                                f"host {self.format_host_id(self.self_id)} evicted: peer {lid} already at epoch {resp.get('current_epoch')}"
                            )
                        if st == "committed":
                            commit_msg = dict(resp["commit"])
                            break
                        if st == "aborted":
                            ab = dict(resp["abort"])
                            raise ElasticMinHostsError(
                                f"elastic shrink aborted at step {step}: {len(ab.get('alive_ids', []))} "
                                f"survivors < min_healthy_galaxies={ab.get('min_healthy_galaxies', self.min_healthy_galaxies)}"
                            )
                        if st == "joined":
                            lower_all_refused = False
                            if active_lower_coord is None:
                                active_lower_coord = lid
                        else:
                            # Peer control server answered not_in_shrink (wedged or lagging).
                            lower_all_refused = False
                    elif _is_conn_refused(exc):
                        refused_counts[lid] = refused_counts.get(lid, 0) + 1
                        if refused_counts[lid] < 2:
                            lower_all_refused = False
                    else:
                        lower_all_refused = False
                if commit_msg is not None:
                    break
                if active_lower_coord is not None:
                    # Wait briefly for coordinator commit; loop re-checks if coordinator dies.
                    with self._ctrl._cv:
                        self._ctrl._cv.wait(timeout=0.12)
                    continue
                if not lower_all_refused and (time.monotonic() - t0) < self.probe_window_s:
                    time.sleep(0.05)
                    continue
                # All lower hosts are dead (ECONNREFUSED) or failed to enter shrink within probe_window_s.
                for lid in lower:
                    excluded.add(lid)

            # Step 2: This host is the deterministic lowest surviving host (Coordinator / new rank-0).
            if coord_started_at is None:
                coord_started_at = time.monotonic()
            higher = [i for i in self.alive_ids if i > self.self_id and i not in excluded]
            with self._ctrl._lock:
                joined_now = dict(self._ctrl.joined.get(ep, {}))
            missing = [i for i in higher if i not in joined_now]
            all_missing_dead = True
            if missing:
                probe_res = self._broadcast_ctrl(
                    missing,
                    {"type": "probe", "epoch": ep, "from": self.self_id},
                    timeout=0.35,
                )
                for hid in missing:
                    resp, exc = probe_res.get(hid, (None, ConnectionError("no response")))
                    if resp is not None and resp.get("status") == "stale_epoch":
                        raise ElasticEvictedError(
                            f"host {self.format_host_id(self.self_id)} evicted: peer {hid} already at epoch {resp.get('current_epoch')}"
                        )
                    if _is_conn_refused(exc):
                        refused_counts[hid] = refused_counts.get(hid, 0) + 1
                        if refused_counts[hid] < 2:
                            all_missing_dead = False
                    else:
                        all_missing_dead = False

            elapsed_coord = time.monotonic() - coord_started_at
            if missing and not all_missing_dead and elapsed_coord < self.probe_window_s:
                with self._ctrl._cv:
                    self._ctrl._cv.wait(timeout=0.08)
                continue

            # Freeze membership!
            with self._ctrl._lock:
                joined_final = dict(self._ctrl.joined.get(ep, {}))
            joined_final[self.self_id] = self_info
            new_alive_ids = sorted(i for i in joined_final.keys() if i in self.alive_ids and i not in excluded)
            dropped_ids = [i for i in self.alive_ids if i not in new_alive_ids]

            # Verify zero split-brain on optimizer step counter across all surviving hosts.
            opt_steps = {int(joined_final[i]["opt_step"]) for i in new_alive_ids}
            if len(opt_steps) != 1:
                raise RuntimeError(
                    f"elastic shrink split-brain detected at step {step}: survivor opt_steps={opt_steps}"
                )

            if len(new_alive_ids) < self.min_healthy_galaxies:
                ab_msg = {
                    "type": "abort",
                    "epoch": ep,
                    "alive_ids": new_alive_ids,
                    "min_healthy_galaxies": self.min_healthy_galaxies,
                    "reason": "below_min_healthy_galaxies",
                }
                self._broadcast_ctrl(new_alive_ids, ab_msg, timeout=0.5)
                raise ElasticMinHostsError(
                    f"elastic shrink aborted at step {step}: {len(new_alive_ids)} survivors "
                    f"({[self.format_host_id(i) for i in new_alive_ids]}) < min_healthy_galaxies={self.min_healthy_galaxies}"
                )

            # Pick deterministic reason (prefer nan_culprit if any survivor reported it).
            reasons = [str(joined_final[i].get("reason") or "") for i in new_alive_ids]
            chosen_reason = "nan_culprit" if "nan_culprit" in reasons else (str(reason) or "peer_dropped")
            cand_commit = {
                "type": "commit",
                "epoch": ep,
                "new_epoch": ep + 1,
                "step": int(step),
                "alive_ids": new_alive_ids,
                "dropped_ids": dropped_ids,
                "reason": chosen_reason,
            }
            ack_map = self._broadcast_ctrl(new_alive_ids, cand_commit, timeout=1.0)
            failed_acks = [
                pid for pid in new_alive_ids
                if pid != self.self_id and (ack_map.get(pid, (None, None))[0] or {}).get("status") != "commit_ack"
            ]
            if failed_acks:
                for pid in failed_acks:
                    excluded.add(pid)
                continue

            with self._ctrl._lock:
                self._ctrl.committed[ep] = cand_commit
            commit_msg = cand_commit
            break

        if commit_msg is None:
            raise TimeoutError(
                f"elastic membership handshake timed out after {self.handshake_timeout:.1f}s at step {step}"
            )

        new_alive_ids = [int(i) for i in commit_msg["alive_ids"]]
        if self.self_id not in new_alive_ids:
            raise ElasticEvictedError(
                f"host {self.format_host_id(self.self_id)} excluded by elastic commit at step {step}"
            )

        old_num_hosts = len(self.alive_ids)
        dropped_ids = [int(i) for i in commit_msg["dropped_ids"]]
        self.epoch = int(commit_msg["new_epoch"])
        self.alive_ids = list(new_alive_ids)
        self._consecutive_nan.clear()
        self._ctrl.leave_shrink(self.epoch)

        new_rank = self.rank
        new_hosts = self.alive_hosts
        rebuild_timeout = max(2.0, min(10.0, deadline - time.monotonic() + 2.0))
        if hasattr(self._backend, "rebuild"):
            self._backend.rebuild(new_rank, new_hosts, epoch=self.epoch, connect_timeout=rebuild_timeout)
        else:
            self._prior_reduce_s += float(getattr(self._backend, "reduce_s", 0.0))
            self._prior_bytes_sent += int(getattr(self._backend, "bytes_sent", 0))
            self._prior_bytes_recv += int(getattr(self._backend, "bytes_recv", 0))
            self._backend.close()
            self._backend = self._create_backend(
                new_rank, new_hosts, epoch=self.epoch, connect_timeout=rebuild_timeout,
            )

        if len(new_hosts) > 1:
            sig = hashlib.sha256(f"{self.epoch}:{self.alive_ids}:{step}".encode("utf-8")).digest()[:16]
            self.check_equal(sig)

        recovery_s = round(time.monotonic() - t0, 4)
        alive_host_strs = [self.format_host_id(i) for i in self.alive_ids]
        dropped_host_strs = [self.format_host_id(i) for i in dropped_ids]
        return {
            "event": "ring_shrink",
            "step": int(step),
            "dropped_hosts": dropped_host_strs,
            "alive_hosts": alive_host_strs,
            "new_rank0": alive_host_strs[0],
            "reason": str(commit_msg["reason"]),
            "old_num_hosts": int(old_num_hosts),
            "new_num_hosts": int(len(self.alive_ids)),
            "new_host_rank": int(new_rank),
            "epoch": int(self.epoch),
            "recovery_s": float(recovery_s),
        }

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._ctrl.close()
        except Exception:
            pass
        try:
            self._backend.close()
        except Exception:
            pass



