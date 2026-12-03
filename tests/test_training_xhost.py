"""The cross-host transport, tested where it can fail: the frames and the protocol above them.

The real two-host run is measured in `perf/train_xhost/`; what belongs in a test is everything
that does not need a second box. `SshPeers(local=True)` runs the SAME receiver program over a
real pipe with ssh left out, so a malformed frame, a missing atomic rename or a retirement that
does not cross fails here instead of 40 minutes into a run.
"""
from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np
import pytest

from tt_bio.train.hostreduce import HostReduce, master_hash
from tt_bio.train.xhost import SshPeers, parse_rendezvous


def test_plain_path_parses_to_itself_and_no_peers():
    d, peers = parse_rendezvous("/dev/shm/abb3-dp")
    assert d == Path("/dev/shm/abb3-dp") and peers == []


def test_peers_come_off_the_rendezvous_spec():
    d, peers = parse_rendezvous("/dev/shm/abb3-dp+ttuser@tt-quietbox2,ttuser@pc")
    assert d == Path("/dev/shm/abb3-dp")
    assert peers == ["ttuser@tt-quietbox2", "ttuser@pc"]


def test_single_host_reduce_opens_no_transport(tmp_path):
    comm = HostReduce(tmp_path / "rv", 0, 2)
    assert comm.transport is None and comm.peers == []


def _wait_for(path: Path, timeout: float = 30.0):
    t0 = time.monotonic()
    while not path.exists():
        if time.monotonic() - t0 > timeout:
            raise AssertionError(f"{path} never appeared")
        time.sleep(0.01)


def test_put_rm_and_rmtree_cross_the_channel(tmp_path):
    far = tmp_path / "far"
    peers = SshPeers(["stand-in"], far, local=True)
    try:
        blob = np.arange(1000, dtype=np.float32).tobytes()
        peers.put("grad-000000001/0.npy", blob)
        landed = far / "grad-000000001" / "0.npy"
        _wait_for(landed)
        assert landed.read_bytes() == blob
        # No temporary left behind: the reader polls for existence, so a `.xhost` file that
        # survived would be a half-written array waiting to be loaded as a whole one.
        assert not list(landed.parent.glob(".*"))
        peers.remove("grad-000000001/0.npy")
        t0 = time.monotonic()
        while landed.exists() and time.monotonic() - t0 < 30:
            time.sleep(0.01)
        assert not landed.exists()
        peers.put("hash-000000002/0.bin", b"digest")
        _wait_for(far / "hash-000000002" / "0.bin")
        peers.remove_tree()
        t0 = time.monotonic()
        while far.exists() and time.monotonic() - t0 < 30:
            time.sleep(0.01)
        assert not far.exists()
        assert peers.bytes_sent == len(blob) + len(b"digest")
    finally:
        peers.close()


def test_a_name_that_escapes_the_rendezvous_is_refused(tmp_path):
    far = tmp_path / "far"
    peers = SshPeers(["stand-in"], far, local=True)
    try:
        peers.put("../escaped.npy", b"x")
        t0 = time.monotonic()
        while peers.peers[0].proc.poll() is None and time.monotonic() - t0 < 30:
            time.sleep(0.01)
        assert peers.peers[0].proc.poll() == 1
        assert not (tmp_path / "escaped.npy").exists()
        with pytest.raises(RuntimeError, match="exited 1"):
            peers.check()
    finally:
        peers.close()


def test_two_disjoint_rendezvous_reduce_to_the_same_bits(tmp_path):
    """Two ranks, two separate directories, one sum: the cross-host arrangement without ssh.

    Each rank writes only into its OWN directory and sees the other's file only because the
    transport mirrors it, which is what two boxes do. A rank that quietly read the peer's
    directory would pass a shared-directory test and stall on a real second box.
    """
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    comms = {
        0: HostReduce(a, 0, 2, timeout=60.0, transport=SshPeers(["to-b"], b, local=True)),
        1: HostReduce(b, 1, 2, timeout=60.0, transport=SshPeers(["to-a"], a, local=True)),
    }
    results: dict = {}

    def one(rank):
        comm = comms[rank]
        for step in (1, 2, 3):
            vec = np.arange(4096, dtype=np.float32) * (rank + 1) + step
            total = comm.allreduce(vec, step=step)
            digest = master_hash([total])
            comm.check_equal(digest, step=step)
            results.setdefault(rank, []).append(digest.hex())

    threads = [threading.Thread(target=one, args=(r,)) for r in (0, 1)]
    for th in threads:
        th.start()
    for th in threads:
        th.join(timeout=120)
        assert not th.is_alive(), "a rank is still waiting: the mirror never delivered"
    assert results[0] == results[1], "the two ranks summed to different bits"
    base = np.arange(4096, dtype=np.float32)
    assert results[0][0] == master_hash([(base + 1) + (base * 2 + 1)]).hex()
    for step in (1, 2):
        # Retirement crosses the wire too, or every peer accumulates a gradient per step.
        for d in (a / f"grad-{step:09d}", b / f"grad-{step:09d}"):
            assert not d.exists() or not list(d.iterdir()), f"{d} was not retired"
    for comm in comms.values():
        comm.transport.close()


def _free_ports(n: int) -> list[int]:
    import socket
    socks = []
    ports = []
    for _ in range(n):
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.bind(("127.0.0.1", 0))
        ports.append(s.getsockname()[1])
        socks.append(s)
    for s in socks:
        s.close()
    return ports


def test_parse_host_ring():
    from tt_bio.train.xhost import parse_host_ring
    assert parse_host_ring("10.0.0.1:29500, 10.0.0.2:29501") == [
        ("10.0.0.1", 29500), ("10.0.0.2", 29501)]
    with pytest.raises(ValueError):
        parse_host_ring("bad-entry-no-port")
    with pytest.raises(ValueError):
        parse_host_ring("")


@pytest.mark.parametrize("world", [2, 4, 8])
def test_tcp_ring_allreduce_bit_exact_and_consensus(world):
    """2/4/8-host TCP ring all-reduce produces bit-identical fp32 sums across all hosts."""
    from tt_bio.train.xhost import TcpRingAllReduce
    ports = _free_ports(world)
    hosts = [("127.0.0.1", p) for p in ports]
    rng = np.random.default_rng(1234 + world)
    # Uneven length (not divisible by 2, 4, or 8)
    inputs = [rng.standard_normal(4099).astype(np.float32) for _ in range(world)]
    expected = sum(x.astype(np.float64) for x in inputs).astype(np.float32)

    outputs: dict[int, np.ndarray] = {}
    digests: dict[int, str] = {}
    errs: list[BaseException] = []

    def worker(rank: int):
        ring = TcpRingAllReduce(rank, hosts, timeout=15.0, connect_timeout=15.0)
        try:
            out = ring.allreduce_sum(inputs[rank])
            d = master_hash([out])
            ring.check_equal(d)
            outputs[rank] = out
            digests[rank] = d.hex()
        except BaseException as e:
            errs.append(e)
        finally:
            ring.close()

    threads = [threading.Thread(target=worker, args=(r,)) for r in range(world)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30.0)
        assert not t.is_alive()
    assert not errs, f"ring worker errors: {errs}"
    # Every host holds bit-identical fp32 output
    assert len(set(digests.values())) == 1
    for r in range(world):
        np.testing.assert_allclose(outputs[r], expected, rtol=1e-5, atol=1e-5)


def test_tcp_ring_broken_arm_consensus_fails():
    """A diverged host is caught immediately by TcpRingAllReduce.check_equal."""
    from tt_bio.train.xhost import TcpRingAllReduce
    ports = _free_ports(2)
    hosts = [("127.0.0.1", p) for p in ports]
    errs: dict[int, BaseException] = {}

    def worker(rank: int):
        ring = TcpRingAllReduce(rank, hosts, timeout=10.0, connect_timeout=10.0)
        try:
            d = b"\x01" * 16 if rank == 0 else b"\x02" * 16
            ring.check_equal(d)
        except BaseException as e:
            errs[rank] = e
        finally:
            ring.close()

    threads = [threading.Thread(target=worker, args=(r,)) for r in (0, 1)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=15.0)
    assert len(errs) == 2
    assert all("diverged" in str(e) for e in errs.values())


def test_async_ring_reducer_overlapped_buckets():
    """AsyncRingReducer pipelines multiple parameter buckets and returns bit-identical sums."""
    from tt_bio.train.xhost import AsyncRingReducer, TcpRingAllReduce
    ports = _free_ports(4)
    hosts = [("127.0.0.1", p) for p in ports]
    rng = np.random.default_rng(99)
    buckets = {f"b{i}": [rng.standard_normal(1027 + i * 13).astype(np.float32) for _ in range(4)]
               for i in range(6)}
    results: dict[int, dict[str, bytes]] = {}
    errs: list[BaseException] = []

    def worker(rank: int):
        ring = TcpRingAllReduce(rank, hosts, timeout=15.0, connect_timeout=15.0)
        ar = AsyncRingReducer(ring, max_inflight=4)
        try:
            for k, arrs in buckets.items():
                ar.submit(k, arrs[rank])
            results[rank] = {k: master_hash([ar.wait(k)]) for k in buckets}
        except BaseException as e:
            errs.append(e)
        finally:
            ar.close()

    threads = [threading.Thread(target=worker, args=(r,)) for r in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30.0)
        assert not t.is_alive()
    assert not errs, f"async ring errors: {errs}"
    for k in buckets:
        assert len({results[r][k] for r in range(4)}) == 1


def test_tcp_ring_peer_disconnect_fails_cleanly():
    """If a peer host dies mid-step, the survivor raises ConnectionError rather than hanging."""
    from tt_bio.train.xhost import TcpRingAllReduce
    ports = _free_ports(2)
    hosts = [("127.0.0.1", p) for p in ports]
    err0: list[BaseException] = []

    def worker(rank: int):
        ring = TcpRingAllReduce(rank, hosts, timeout=5.0, connect_timeout=10.0)
        try:
            if rank == 1:
                ring.close()
                return
            ring.allreduce_sum(np.ones(1024, dtype=np.float32))
        except BaseException as e:
            if rank == 0:
                err0.append(e)
        finally:
            ring.close()

    threads = [threading.Thread(target=worker, args=(r,)) for r in (0, 1)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=15.0)
        assert not t.is_alive()
    assert len(err0) == 1
    assert isinstance(err0[0], (ConnectionError, OSError))

