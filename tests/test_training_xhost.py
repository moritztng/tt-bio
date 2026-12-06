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



def test_parse_bind_addr():
    from tt_bio.train.xhost import parse_bind_addr
    assert parse_bind_addr("0.0.0.0", 29500) == ("0.0.0.0", 29500)
    assert parse_bind_addr("0.0.0.0:29600", 29500) == ("0.0.0.0", 29600)
    assert parse_bind_addr(":29601", 29500) == ("0.0.0.0", 29601)
    assert parse_bind_addr("*", 29500) == ("0.0.0.0", 29500)
    assert parse_bind_addr("127.0.0.1:29602", 29500) == ("127.0.0.1", 29602)
    with pytest.raises(ValueError):
        parse_bind_addr("0.0.0.0:99999", 29500)


def test_tcp_ring_bind_addr_and_timeout_diagnostic():
    from tt_bio.train.xhost import TcpRingAllReduce
    ports = _free_ports(2)
    # Explicit bind_addr works on a live 2-rank ring
    hosts = [("127.0.0.1", ports[0]), ("127.0.0.1", ports[1])]
    errs: list[BaseException] = []

    def worker(rank: int):
        ring = TcpRingAllReduce(
            rank, hosts, timeout=10.0, connect_timeout=10.0,
            bind_addr=f"0.0.0.0:{ports[rank]}",
        )
        try:
            assert ring.bound_endpoint == ("0.0.0.0", ports[rank])
            ring.check_equal(b"\xab" * 8)
        except BaseException as e:
            errs.append(e)
        finally:
            ring.close()

    threads = [threading.Thread(target=worker, args=(r,)) for r in (0, 1)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=15.0)
    assert not errs, f"bind_addr ring errors: {errs}"

    # Unreachable peer raises ConnectionError with actionable firewall/peer diagnostic
    dead_ports = _free_ports(2)
    with pytest.raises(ConnectionError, match=r"right peer rank 1.*firewalls allow TCP port"):
        TcpRingAllReduce(0, [("127.0.0.1", dead_ports[0]), ("127.0.0.1", dead_ports[1])],
                         timeout=1.0, connect_timeout=0.3)


def test_reduce_named_arrays_device_and_host_cond_grads_with_missing_keys():
    """Device trunk + host glue + cond.* grads reduce bit-identically even when a key is None on one rank."""
    from tt_bio.train.xhost import AsyncRingReducer, TcpRingAllReduce, reduce_named_arrays

    ports = _free_ports(2)
    hosts = [("127.0.0.1", p) for p in ports]
    rng = np.random.default_rng(77)
    shapes = {
        "trunk.block0.q_w": (16, 16),
        "trunk.block0.k_w": (16, 16),
        "glue.init_repr.weight": (8, 4),
        "cond.charge.weight": (16, 3),
        "cond.charge.bias": (16,),
        "cond.hydrophobicity.weight": (16, 2),
    }
    g0 = {k: rng.standard_normal(shp).astype(np.float32) for k, shp in shapes.items()}
    g1 = {k: rng.standard_normal(shp).astype(np.float32) for k, shp in shapes.items()}
    # Simulate a conditional feature absent on rank 0 and a glue param absent on rank 1
    g0["cond.hydrophobicity.weight"] = None
    g1["glue.init_repr.weight"] = None

    sync_out: dict[int, dict[str, np.ndarray]] = {}
    async_out: dict[int, dict[str, np.ndarray]] = {}
    errs: list[BaseException] = []

    def run_mode(use_async: bool, dst: dict):
        ps = _free_ports(2)
        hs = [("127.0.0.1", p) for p in ps]

        def worker(rank: int):
            raw = TcpRingAllReduce(rank, hs, timeout=10.0, connect_timeout=10.0)
            ring = AsyncRingReducer(raw, max_inflight=4) if use_async else raw
            try:
                local = g0 if rank == 0 else g1
                red = reduce_named_arrays(ring, local, shapes, buckets=3 if use_async else 1)
                dig = master_hash([red[k] for k in sorted(shapes)])
                ring.check_equal(dig)
                dst[rank] = red
            except BaseException as e:
                errs.append(e)
            finally:
                ring.close()

        ts = [threading.Thread(target=worker, args=(r,)) for r in (0, 1)]
        for t in ts:
            t.start()
        for t in ts:
            t.join(timeout=20.0)
            assert not t.is_alive()

    run_mode(False, sync_out)
    run_mode(True, async_out)
    assert not errs, f"reduce_named_arrays errors: {errs}"

    for k, shp in shapes.items():
        # Bit-identical across ranks AND between sync and async bucketed reduction
        assert np.array_equal(sync_out[0][k], sync_out[1][k]), f"sync rank mismatch on {k}"
        assert np.array_equal(async_out[0][k], async_out[1][k]), f"async rank mismatch on {k}"
        assert np.array_equal(sync_out[0][k], async_out[0][k]), f"sync vs async mismatch on {k}"
        a0 = np.zeros(shp, dtype=np.float32) if g0[k] is None else g0[k]
        a1 = np.zeros(shp, dtype=np.float32) if g1[k] is None else g1[k]
        np.testing.assert_allclose(async_out[0][k], a0 + a1, rtol=1e-6, atol=1e-6)


def test_host_ring_mesh_8x4_tier0_dryrun_and_validation(tmp_path, monkeypatch):
    """--mesh 8x4 + --host-ring + --host-rank + --ring-bind validates cleanly on --dry-run."""
    from click.testing import CliRunner
    from tt_bio.train import cli, rfd4_tier0

    monkeypatch.setattr(rfd4_tier0, "host_topology", lambda: ("blackhole", 32))

    ring = "glx0:29500,glx1:29500,glx2:29500,glx3:29500"
    assert rfd4_tier0.validate_host_ring(ring, 0, ring_bind="0.0.0.0:29500") == [
        ("glx0", 29500), ("glx1", 29500), ("glx2", 29500), ("glx3", 29500),
    ]
    with pytest.raises(Exception, match=r"outside|0\.\.3"):
        rfd4_tier0.validate_host_ring(ring, 4)
    with pytest.raises(Exception, match="requires --host-ring"):
        rfd4_tier0.validate_host_ring(None, 0)
    with pytest.raises(Exception, match="requires --host-ring"):
        rfd4_tier0.validate_host_ring(None, None, ring_bind="0.0.0.0:29500")

    data_dir = tmp_path / "batches"
    data_dir.mkdir()
    (data_dir / "b0.npz").write_bytes(b"")

    runner = CliRunner()
    res = runner.invoke(cli.train, [
        str(data_dir), "--model", "rfd4", "--mesh", "8x4", "--tokens", "256",
        "--host-ring", ring, "--host-rank", "1", "--ring-bind", "0.0.0.0:29500",
        "--dry-run",
    ])
    assert res.exit_code == 0, res.output

    bad = runner.invoke(cli.train, [
        str(data_dir), "--model", "rfd4", "--mesh", "8x4", "--tokens", "256",
        "--host-ring", ring, "--host-rank", "9", "--dry-run",
    ])
    assert bad.exit_code != 0


def test_multihost_fault_tolerant_checkpoint_and_resume_bit_exact(tmp_path):
    """Atomic rank-0 checkpoint + check_equal + all-rank resume matches unbroken 2-host run bit for bit."""
    import torch
    from tt_bio.train.bridge import HostParam
    from tt_bio.train.checkpoint import Checkpointer, load_adapter
    from tt_bio.train.optim import AdamW
    from tt_bio.train.xhost import AsyncRingReducer, TcpRingAllReduce, reduce_named_arrays

    rng_init = np.random.default_rng(2026)
    init_arrays = {
        "trunk.w": rng_init.standard_normal((12, 12)).astype(np.float32),
        "cond.charge.weight": rng_init.standard_normal((12, 4)).astype(np.float32),
        "cond.charge.bias": np.zeros((12,), dtype=np.float32),
    }
    shapes = {k: v.shape for k, v in init_arrays.items()}

    # Pre-generate 4 steps x 2 ranks of deterministic synthetic gradients
    step_grads = []
    for s in range(4):
        rg = np.random.default_rng(100 + s)
        step_grads.append([
            {k: rg.standard_normal(shp).astype(np.float32) * 0.1 for k, shp in shapes.items()},
            {k: rg.standard_normal(shp).astype(np.float32) * 0.1 for k, shp in shapes.items()},
        ])

    def run_world(steps_range, ckpt_dir: Path, *, save_at: int = 0, resume_path: Path | None = None):
        ports = _free_ports(2)
        hosts = [("127.0.0.1", p) for p in ports]
        digests: dict[int, str] = {}
        saved: list[Path] = []
        errs: list[BaseException] = []

        def worker(rank: int):
            raw = TcpRingAllReduce(rank, hosts, timeout=15.0, connect_timeout=15.0)
            ring = AsyncRingReducer(raw, max_inflight=4)
            try:
                params = {
                    k: HostParam(torch.nn.Parameter(torch.from_numpy(v.copy())))
                    for k, v in init_arrays.items()
                }
                opt = AdamW(params, lr=1e-3, clip_norm=1.0, weight_decay=0.0)
                if resume_path is not None:
                    load_adapter(resume_path, params, device=None, opt=opt)
                    rmd = master_hash([opt.master[k] for k in sorted(opt.master)])
                    ring.check_equal(rmd)
                ck = Checkpointer(ckpt_dir, every=10**9, keep=2)
                for s in steps_range:
                    red = reduce_named_arrays(ring, step_grads[s][rank], shapes, buckets=2)
                    for k, p in params.items():
                        p.grad = red[k]
                    opt.step()
                    md = master_hash([opt.master[k] for k in sorted(opt.master)])
                    ring.check_equal(md)
                    if save_at and (s + 1) == save_at:
                        if rank == 0:
                            saved.append(ck.save(s + 1, opt, metrics={"loss": 1.0}, force=True))
                        ring.check_equal(md)
                digests[rank] = master_hash([opt.master[k] for k in sorted(opt.master)]).hex()
            except BaseException as e:
                errs.append(e)
            finally:
                ring.close()

        ts = [threading.Thread(target=worker, args=(r,)) for r in (0, 1)]
        for t in ts:
            t.start()
        for t in ts:
            t.join(timeout=30.0)
            assert not t.is_alive()
        assert not errs, f"checkpoint/resume worker errors: {errs}"
        assert digests[0] == digests[1]
        return digests[0], (saved[0] if saved else None)

    unbroken_digest, _ = run_world(range(0, 4), tmp_path / "unbroken")
    _, ckpt_path = run_world(range(0, 2), tmp_path / "split", save_at=2)
    assert ckpt_path is not None and ckpt_path.exists()
    resumed_digest, _ = run_world(range(2, 4), tmp_path / "split", resume_path=ckpt_path)
    assert resumed_digest == unbroken_digest


def test_send_all_chunked_splits_large_buffers_and_preserves_bytes():
    """_send_all_chunked splits large payloads into bounded slices so PEP 475 timeouts track progress."""
    from tt_bio.train.xhost import TcpRingAllReduce, _send_all_chunked

    sent_chunks: list[bytes] = []

    class _FakeSock:
        def sendall(self, data):
            b = bytes(data)
            sent_chunks.append(b)

    payload = bytes(range(256)) * 50  # 12800 bytes
    _send_all_chunked(_FakeSock(), memoryview(payload), chunk_bytes=4096)
    assert [len(c) for c in sent_chunks] == [4096, 4096, 4096, 512]
    assert b"".join(sent_chunks) == payload

    # End-to-end 2-rank TCP ring with small send_chunk_bytes exercises multi-chunk wire framing.
    ports = _free_ports(2)
    hosts = [("127.0.0.1", p) for p in ports]
    arrs = [
        np.arange(10_000, dtype=np.float32) * 0.25,
        np.arange(10_000, dtype=np.float32) * -0.75 + 3.0,
    ]
    out: dict[int, np.ndarray] = {}
    errs: list[BaseException] = []

    def worker(rank: int):
        ring = TcpRingAllReduce(rank, hosts, timeout=15.0, connect_timeout=15.0,
                                send_chunk_bytes=4096)
        try:
            out[rank] = ring.allreduce_sum(arrs[rank])
        except BaseException as e:
            errs.append(e)
        finally:
            ring.close()

    ts = [threading.Thread(target=worker, args=(r,)) for r in (0, 1)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(timeout=20.0)
        assert not t.is_alive()
    assert not errs
    np.testing.assert_array_equal(out[0], out[1])
    np.testing.assert_allclose(out[0], arrs[0] + arrs[1], rtol=0, atol=0)


def test_validate_host_ring_timeout():
    """--ring-timeout requires --host-ring and must be positive."""
    import click
    from tt_bio.train.rfd4_tier0 import validate_host_ring

    assert validate_host_ring("127.0.0.1:29500,127.0.0.1:29501", 0, ring_timeout=300.0)
    with pytest.raises(click.BadParameter):
        validate_host_ring("127.0.0.1:29500,127.0.0.1:29501", 0, ring_timeout=0.0)
    with pytest.raises(click.UsageError):
        validate_host_ring(None, None, ring_timeout=300.0)


@pytest.mark.parametrize("world", [2, 3, 4])
def test_tcp_ring_striped_matches_single_stream_bit_exact(world):
    """Multi-stream striped ring all-reduce is bit-identical to streams=1 across small & large sizes."""
    from tt_bio.train.xhost import TcpRingAllReduce

    rng = np.random.default_rng(700 + world)
    # Mix sizes below and above _STRIPE_THRESHOLD_ELEMS (65536), including prime/non-divisible shapes.
    shapes = [(17,), (65535,), (65537,), (world * 90001 + 3,)]
    inputs = [[rng.standard_normal(sh, dtype=np.float32) for sh in shapes] for _ in range(world)]

    def _run(streams: int):
        ports = _free_ports(world)
        hosts = [("127.0.0.1", p) for p in ports]
        outs = [None] * world
        errs = []

        def worker(rank: int):
            ring = TcpRingAllReduce(rank, hosts, timeout=15.0, connect_timeout=10.0, streams=streams)
            try:
                outs[rank] = [ring.allreduce_sum(a) for a in inputs[rank]]
                ring.check_equal(b"consensus-digest")
            except BaseException as e:
                errs.append(e)
            finally:
                ring.close()

        ts = [threading.Thread(target=worker, args=(r,)) for r in range(world)]
        for t in ts:
            t.start()
        for t in ts:
            t.join(timeout=30.0)
            assert not t.is_alive()
        assert not errs, f"errors for streams={streams}: {errs}"
        return outs

    ref = _run(streams=1)
    striped = _run(streams=4)
    for si in range(len(shapes)):
        for r in range(world):
            np.testing.assert_array_equal(striped[r][si], striped[0][si])
            np.testing.assert_array_equal(striped[r][si], ref[0][si])


@pytest.mark.parametrize("world", [2, 3, 4])
def test_tcp_ring_allreduce_bf16_bit_exact_and_accurate(world):
    """BF16 ring all-reduce (1-stream & 4-stream striped) is bit-identical across all hosts and matches fp32."""
    from tt_bio.train.xhost import AsyncRingReducer, TcpRingAllReduce

    rng = np.random.default_rng(900 + world)
    # Mix sizes below and above _STRIPE_THRESHOLD_ELEMS and _RECV_ACC_CHUNK_BF16 (2 MiB = 1M elems).
    shapes = [(19,), (65535,), (65537,), (world * 90001 + 5,), (1_150_003,)]
    fp32_inputs = [[rng.standard_normal(sh).astype(np.float32) for sh in shapes] for _ in range(world)]
    # Round to bf16 uint16 (RNE)
    def _to_bf16_u16(a: np.ndarray) -> np.ndarray:
        u = a.astype(np.float32, copy=False).view(np.uint32)
        rounding = np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))
        return ((u + rounding) >> np.uint32(16)).astype(np.uint16)

    bf16_inputs = [[_to_bf16_u16(a) for a in fp32_inputs[r]] for r in range(world)]

    def _run(streams: int, use_async: bool = False):
        ports = _free_ports(world)
        hosts = [("127.0.0.1", p) for p in ports]
        outs = [None] * world
        errs = []

        def worker(rank: int):
            ring = TcpRingAllReduce(rank, hosts, timeout=15.0, connect_timeout=10.0, streams=streams)
            ar = AsyncRingReducer(ring, max_inflight=8) if use_async else None
            try:
                if ar is not None:
                    for i, a in enumerate(bf16_inputs[rank]):
                        ar.submit_bf16(f"k{i}", a.copy())
                    outs[rank] = [ar.wait(f"k{i}") for i in range(len(shapes))]
                else:
                    outs[rank] = [ring.allreduce_sum_bf16(a.copy(), in_place=True) for a in bf16_inputs[rank]]
                ring.check_equal(b"bf16-consensus")
            except BaseException as e:
                errs.append(e)
            finally:
                (ar or ring).close()

        ts = [threading.Thread(target=worker, args=(r,)) for r in range(world)]
        for t in ts:
            t.start()
        for t in ts:
            t.join(timeout=30.0)
            assert not t.is_alive()
        assert not errs, f"bf16 ring errors (streams={streams}, async={use_async}): {errs}"
        return outs

    ref1 = _run(streams=1, use_async=False)
    striped4 = _run(streams=4, use_async=False)
    async4 = _run(streams=4, use_async=True)
    for si in range(len(shapes)):
        expected_fp32 = sum(
            (bf16_inputs[r][si].astype(np.uint32) << np.uint32(16)).view(np.float32)
            for r in range(world)
        )
        for r in range(world):
            # Bit-identical uint16 across all hosts, streams, and sync vs async
            np.testing.assert_array_equal(ref1[r][si], ref1[0][si])
            np.testing.assert_array_equal(striped4[r][si], ref1[0][si])
            np.testing.assert_array_equal(async4[r][si], ref1[0][si])
        got_fp32 = (striped4[0][si].astype(np.uint32) << np.uint32(16)).view(np.float32)
        np.testing.assert_allclose(got_fp32, expected_fp32, rtol=2e-2, atol=2e-2)

