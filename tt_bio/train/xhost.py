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
from typing import Dict, Optional, Sequence

import numpy as np

__all__ = ["parse_rendezvous", "SshPeers", "PEER_SEP", "local_clean",
           "TcpRingAllReduce", "AsyncRingReducer", "SubprocessRingReducer",
           "parse_host_ring", "parse_bind_addr", "reduce_named_arrays", "sync_step_finite"]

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
            raise ConnectionError(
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
        n = sock.recv_into(view)
        if n == 0:
            raise ConnectionError("peer closed TCP ring connection mid-frame")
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
                 streams: int = _DEFAULT_RING_STREAMS):
        self.world = len(hosts)
        if not (0 <= rank < self.world):
            raise ValueError(f"rank {rank} outside world {self.world}")
        self.rank = int(rank)
        self.hosts = [(str(h), int(p)) for h, p in hosts]
        self.timeout = float(timeout)
        self.bind_addr = bind_addr
        self._send_chunk_bytes = max(1, int(send_chunk_bytes))
        self.streams = max(1, int(streams))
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

        def _accept():
            try:
                for _ in range(self.streams):
                    conn, _ = srv.accept()
                    _tune_socket(conn, self.timeout)
                    shdr = bytearray(_STREAM_HDR.size)
                    _recv_exact(conn, memoryview(shdr))
                    (sid,) = _STREAM_HDR.unpack(shdr)
                    if not (0 <= sid < self.streams) or accepted[sid] is not None:
                        conn.close()
                        raise RuntimeError(
                            f"rank {self.rank} received invalid or duplicate stream id {sid}")
                    accepted[sid] = conn
            except BaseException as e:
                acc_err[0] = e
            finally:
                srv.close()

        t_acc = threading.Thread(target=_accept, daemon=True)
        t_acc.start()

        deadline = time.monotonic() + connect_timeout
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
                    s.sendall(_STREAM_HDR.pack(sid))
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
            raise ConnectionError(
                f"rank {self.rank} could not connect to right peer rank {nxt_rank} "
                f"({nxt_host}:{nxt_port}) within {connect_timeout:.1f}s ({last_err}). "
                f"Check that rank {nxt_rank} is running and that firewalls allow TCP port {nxt_port}.")
        if acc_err[0] is not None or any(s is None for s in accepted):
            for s in send_socks:
                s.close()
            for s in accepted:
                if s is not None:
                    s.close()
            raise ConnectionError(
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
        assert self._send_sock is not None and self._recv_sock is not None
        hdr = _RING_HDR.pack(seq, send_chunk_idx, len(send_bytes))

        def _do_send():
            self._send_sock.sendall(hdr)
            if len(send_bytes):
                _send_all_chunked(self._send_sock, send_bytes, self._send_chunk_bytes)

        fut = self._pool.submit(_do_send) if self._pool is not None else None
        if fut is None:
            _do_send()

        rhdr = bytearray(_RING_HDR.size)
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

        if fut is not None:
            try:
                fut.result()
            except BaseException as e:
                raise ConnectionError(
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

        acc_chunk_bytes = _RECV_ACC_CHUNK_BF16 if is_bf16 else _RECV_ACC_CHUNK_F32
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

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for sender in self._stream_senders:
            sender.close()
        self._stream_senders = []
        for s in (*self._send_socks, *self._recv_socks):
            try:
                s.close()
            except OSError:
                pass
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
        return self.ring.reduce_s

    @property
    def bytes_sent(self) -> int:
        return self.ring.bytes_sent

    @property
    def bytes_recv(self) -> int:
        return self.ring.bytes_recv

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
            bind_addr=bind_addr,
            streams=streams,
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
                done_conn.send(("ERR", key, f"{type(exc).__name__}: {exc}", 0, 0, None))
    except BaseException as exc:
        try:
            done_conn.send(("INIT_ERR", "", f"{type(exc).__name__}: {exc}", 0, 0, None))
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
        bind_addr: Optional[str] = None,
        streams: int = 8,
        shm_mib: Optional[int] = None,
        torch_threads: Optional[int] = None,
    ):
        self._rank = int(rank)
        self._world = len(hosts)
        self._reduce_s = 0.0
        self._bytes_sent = 0
        self._bytes_recv = 0
        self._op_seq = 0
        self._closed = False
        self.ring = self

        if shm_mib is None:
            shm_mib = max(128, int(os.environ.get("TT_BIO_XHOST_SHM_MIB", "640") or 640))
        if torch_threads is None:
            env_tt = os.environ.get("TT_BIO_XHOST_PROC_TORCH_THREADS", "").strip()
            torch_threads = int(env_tt) if env_tt else (1 if int(streams) >= 8 else 4)

        total_bytes = int(shm_mib) << 20
        scratch_bytes = min(64 << 20, total_bytes // 4)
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

        ctx = _mp.get_context("spawn")
        p_ctrl, c_ctrl = ctx.Pipe(duplex=False)
        c_done, p_done = ctx.Pipe(duplex=False)
        # Note: Pipe(duplex=False) returns (recv_conn, send_conn)
        self._ctrl_send = c_ctrl
        self._done_recv = c_done
        self._proc = ctx.Process(
            target=_subproc_ring_worker,
            args=(
                self._rank,
                list(hosts),
                float(timeout),
                bind_addr,
                max(1, int(streams)),
                self._shm.name,
                p_ctrl,
                p_done,
                int(torch_threads),
            ),
            daemon=True,
        )
        self._proc.start()
        p_ctrl.close()
        p_done.close()
        atexit.register(self.close)

        try:
            tag, _k, err, _s, _r, _ob = self._done_recv.recv()
        except EOFError as exc:
            self.close()
            raise RuntimeError("SubprocessRingReducer worker exited during startup") from exc
        if tag != "READY":
            self.close()
            raise RuntimeError(f"SubprocessRingReducer startup failed: {err}")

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
        tag, key, val, d_sent, d_recv, out_bytes = self._done_recv.recv()
        meta = self._inflight.pop(key, None)
        if meta is not None and meta[0] == "scratch":
            self._scratch_inflight = max(0, self._scratch_inflight - 1)
            if self._scratch_inflight == 0:
                self._scratch_pos = self._scratch_start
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
        if nbytes == 0:
            self._ready[key] = orig if in_place else orig.copy()
            return
        ptr = int(orig.__array_interface__["data"][0])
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
        self._op_seq += 1
        k = f"__chk_{self._op_seq}"
        self._inflight[k] = ("check",)
        self._ctrl_send.send(("check", k, bytes(digest), 0))
        self.wait(k)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._ctrl_send.send(("close", "", 0, 0))
        except Exception:
            pass
        try:
            self._proc.join(timeout=5.0)
            if self._proc.is_alive():
                self._proc.terminate()
                self._proc.join(timeout=2.0)
        except Exception:
            pass
        for conn in (self._ctrl_send, self._done_recv):
            try:
                conn.close()
            except Exception:
                pass
        self._alloc_map.clear()
        self._inflight.clear()
        self._ready.clear()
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


def sync_step_finite(
    local_ok: bool,
    host_ring=None,
    *,
    break_reduce: bool = False,
) -> bool:
    """Return True iff every rank in ``host_ring`` reports ``local_ok=True``.

    Uses a 4-byte fp32 ring all-reduce so every Galaxy makes the exact same skip/step
    decision (matching PyTorch AMP GradScaler semantics across a distributed ring).
    """
    ok = bool(local_ok)
    if host_ring is None or getattr(host_ring, "world", 1) <= 1 or break_reduce:
        return ok
    flag = np.array([0.0 if ok else 1.0], dtype=np.float32)
    reduced = host_ring.allreduce_sum(flag)
    return bool(float(reduced[0]) == 0.0)


