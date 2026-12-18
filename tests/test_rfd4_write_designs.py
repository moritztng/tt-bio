"""`write_designs` writes a batch on worker processes and the files match a serial `write_design`;
`writer_count` sizes the pool by the batch, a cap, the CPUs and the memory available.

Card-free. The file test needs the PD-L1 benchmark spec (`RFD4_SPEC`, default ~/rfd4-inputs/pdl1-128.yaml) and stands in an engine
output: residue types legal per token, the decoder's atom37 table, input coordinates plus noise.
"""
import os
from pathlib import Path

import pytest
import torch

SPEC = Path(os.environ.get("RFD4_SPEC", Path.home() / "rfd4-inputs" / "pdl1-128.yaml"))

needs_spec = pytest.mark.skipif(not SPEC.exists(), reason=f"no RFD4 spec at {SPEC}")


def _stand_in(features, n_designs):
    from tt_bio._vendor.rfd4_prep._cif.model_masks import compute_ae_masks
    from tt_bio.rfd4 import ae_fold as AF, network as N
    from tt_bio.rfd4.engine import DesignOutput

    tab = AF.tables()
    b = N._broadcast_batch(dict(features), n_designs)
    _, emit = compute_ae_masks(b)
    g = torch.Generator().manual_seed(0)
    seq = b[AF.C_SEQ].long()
    rt = torch.where((seq >= 1) & (seq <= 20), seq, torch.randint(1, 21, seq.shape, generator=g))
    atoms = tab["atom_mask"][rt] & emit[..., None]
    atoms[..., 1] |= b["padding_mask"].bool()
    xyz = (b["coords"].float() / 10 + 0.05 * torch.randn(*b["coords"].shape, generator=g)) * atoms[..., None]
    n = features["padding_mask"].shape[1]
    return DesignOutput(coords_nm=xyz, residue_type=torch.where(emit, rt, torch.full_like(rt, -1)),
                        atom_mask=atoms, insertion_logits=torch.randn(n_designs, n, n, generator=g))


def _body(path):
    return [line for line in Path(path).read_text().splitlines() if "time" not in line.split(" ")[0]]


@needs_spec
def test_a_pooled_batch_writes_the_same_files_as_a_serial_one(tmp_path, monkeypatch):
    from tt_bio import rfd4
    from tt_bio.rfd4 import io

    monkeypatch.setattr(io, "_available_mib", lambda: 1 << 20)  # the pool, whatever this host has free

    ex = rfd4.prepare_examples(str(SPEC), str(tmp_path / "inputs"))[0]
    features, atom_array = rfd4.featurize(ex.cif, seed=0)
    output = _stand_in(features, 3)
    serial = [rfd4.write_design(output, features, atom_array, tmp_path / "a" / f"d{k}.cif", row=k) for k in range(3)]
    pooled = rfd4.write_designs(output, features, atom_array, [tmp_path / "b" / f"d{k}.cif" for k in range(3)])
    assert [p.name for p in pooled] == ["d0.cif", "d1.cif", "d2.cif"]
    assert [_body(p) for p in pooled] == [_body(p) for p in serial]
    # A writer forks from a single-threaded server and stays single-threaded itself.
    assert len(io.writer_pool(3).submit(os.listdir, "/proc/self/task").result()) == 1


@pytest.mark.parametrize("n_designs, cpus, available_mib, expected", [
    (1, 12, 1 << 20, 1),      # one design is written here, no pool
    (3, 12, 1 << 20, 3),      # never more writers than designs
    (16, 12, 1 << 20, 8),     # the fixed cap
    (16, 4, 1 << 20, 4),      # one per CPU
    (16, 12, None, 2),        # what fits in half the memory, beside the server
    (16, 12, 0, 1),           # nothing free: write here
])
def test_writer_count(monkeypatch, n_designs, cpus, available_mib, expected):
    from tt_bio.rfd4 import io

    if available_mib is None:
        available_mib = 2 * (io.SERVER_MIB + 2 * io.WRITER_MIB) + 1
    monkeypatch.setattr(os, "cpu_count", lambda: cpus)
    assert io.writer_count(n_designs, available_mib) == expected


_PROBE = '''
import os


def threads_after_torch():
    import torch
    torch.ones(256, 256) @ torch.ones(256, 256)
    return len(os.listdir("/proc/self/task"))
'''


def test_a_writer_stays_single_threaded_when_the_forkserver_started_without_the_preload(tmp_path):
    """A forkserver started before the writer's (another library, or Python 3.14's default start
    method) never runs the preload, so the writer has to load it itself before it touches torch.
    In a subprocess: a forkserver started here would outlive the test."""
    import subprocess
    import sys

    (tmp_path / "relprobe.py").write_text(_PROBE)
    script = f'''
import os, sys
sys.path.insert(0, {str(tmp_path)!r})
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
ProcessPoolExecutor(1, mp_context=mp.get_context("forkserver")).submit(os.getpid).result()
import relprobe
from tt_bio.rfd4 import io
io._available_mib = lambda: 1 << 20
os.cpu_count = lambda: 2
print(io.writer_pool(2).submit(relprobe.threads_after_torch).result())
'''
    env = {k: v for k, v in os.environ.items() if not k.endswith("_NUM_THREADS")}
    out = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=600,
                         env=env, cwd=Path(__file__).resolve().parents[1])
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.split()[-1] == "1"


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:
        state = Path(f"/proc/{pid}/stat").read_text().split(") ", 1)[1][0]
        return state != "Z"
    except OSError:
        return False


def _wait_gone(pids: list[int], timeout: float = 5.0) -> list[int]:
    import time

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        alive = [p for p in pids if _pid_alive(p)]
        if not alive:
            return []
        time.sleep(0.05)
    return [p for p in pids if _pid_alive(p)]


def test_writer_scope_tears_down_pool_and_forkserver_on_exception_and_normal_return():
    """A forced exception mid-batch (and normal return) leaves neither writer workers nor
    the forkserver alive within 5 s. Runs in a subprocess so it owns its forkserver."""
    import json
    import subprocess
    import sys

    script = '''
import json, multiprocessing.forkserver as fs, os, time
from tt_bio.rfd4 import io

io._available_mib = lambda: 1 << 20
os.cpu_count = lambda: 4
out = {}

with io.writer_scope():
    pool = io.writer_pool(2)
    wpids = [pool.submit(os.getpid).result() for _ in range(2)]
    out["normal"] = sorted(set(wpids) | {fs._forkserver._forkserver_pid})

try:
    with io.writer_scope():
        pool = io.writer_pool(2)
        wpids = [pool.submit(os.getpid).result() for _ in range(2)]
        # Keep writers busy when the exception hits
        futs = [pool.submit(time.sleep, 30) for _ in range(2)]
        out["exc"] = sorted(set(wpids) | {fs._forkserver._forkserver_pid})
        raise RuntimeError("mid-batch boom")
except RuntimeError:
    pass

# Check from inside this still-alive parent (like a long-lived JapanFold worker)
def alive(pids):
    res = []
    for p in pids:
        try:
            os.kill(p, 0)
            res.append(p)
        except ProcessLookupError:
            pass
    return res

deadline = time.monotonic() + 5.0
while time.monotonic() < deadline:
    if not alive(out["normal"]) and not alive(out["exc"]):
        break
    time.sleep(0.05)
out["alive_normal"] = alive(out["normal"])
out["alive_exc"] = alive(out["exc"])
print(json.dumps(out))
'''
    res = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=60,
                         cwd=Path(__file__).resolve().parents[1])
    assert res.returncode == 0, res.stderr[-2000:]
    data = json.loads(res.stdout.strip().splitlines()[-1])
    assert len(data["normal"]) >= 2 and len(data["exc"]) >= 2
    assert data["alive_normal"] == [], f"leaked on normal return: {data}"
    assert data["alive_exc"] == [], f"leaked on exception: {data}"


def test_writer_scope_tears_down_pool_and_forkserver_on_sigterm():
    """SIGTERM mid-batch (worker timeout) tears down the writer pool and forkserver within 5 s."""
    import json
    import signal
    import subprocess
    import sys

    script = '''
import json, multiprocessing.forkserver as fs, os, time
from tt_bio.rfd4 import io

io._available_mib = lambda: 1 << 20
os.cpu_count = lambda: 4
with io.writer_scope():
    pool = io.writer_pool(2)
    wpids = [pool.submit(os.getpid).result() for _ in range(2)]
    futs = [pool.submit(time.sleep, 30) for _ in range(2)]
    pids = sorted(set(wpids) | {fs._forkserver._forkserver_pid})
    print(json.dumps(pids), flush=True)
    time.sleep(30)
'''
    proc = subprocess.Popen([sys.executable, "-c", script], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, cwd=Path(__file__).resolve().parents[1])
    try:
        line = proc.stdout.readline()
        assert line, f"child died early: {proc.stderr.read()}"
        pids = json.loads(line)
        assert len(pids) >= 2
        proc.send_signal(signal.SIGTERM)
        rc = proc.wait(timeout=10)
        assert rc == -signal.SIGTERM, f"expected -SIGTERM, got {rc}; stderr={proc.stderr.read()}"
        still = _wait_gone(pids, timeout=5.0)
        assert still == [], f"writer/forkserver pids survived SIGTERM: {still}"
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


def test_a_kept_scope_leaves_warm_writers_for_the_next_run_and_close_writers_ends_them():
    """`writer_scope(keep=True)` (a serving worker) keeps the pool and its server across runs:
    the next run writes on the same processes, and `close_writers` ends them."""
    import json
    import subprocess
    import sys

    script = '''
import json, multiprocessing.forkserver as fs, os, time
from tt_bio.rfd4 import io

io._available_mib = lambda: 1 << 20
os.cpu_count = lambda: 4
runs = []
for _ in range(2):
    with io.writer_scope(keep=True):
        io.start_writer(2)
        pool = io.writer_pool(2)
        runs.append(sorted({pool.submit(os.getpid).result() for _ in range(8)} | {fs._forkserver._forkserver_pid}))
io.close_writers()
deadline = time.monotonic() + 5.0
def alive(pids):
    out = []
    for p in pids:
        try:
            os.kill(p, 0)
            out.append(p)
        except ProcessLookupError:
            pass
    return out
while alive(runs[0]) and time.monotonic() < deadline:
    time.sleep(0.05)
print(json.dumps({"runs": runs, "alive": alive(runs[0] + runs[1])}))
'''
    res = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=120,
                         cwd=Path(__file__).resolve().parents[1])
    assert res.returncode == 0, res.stderr[-2000:]
    data = json.loads(res.stdout.strip().splitlines()[-1])
    assert set(data["runs"][1]) <= set(data["runs"][0]), f"second run did not reuse the pool: {data}"
    assert data["alive"] == [], f"close_writers left processes: {data}"


@pytest.mark.parametrize("sig", ["SIGKILL", "SIGTERM"])
def test_kept_writers_and_their_server_die_with_a_killed_worker(sig):
    """A worker holding a kept pool between runs has no SIGTERM handler installed and none at
    all for SIGKILL; its writers and forkserver must still go with it, not live on."""
    import json
    import signal
    import subprocess
    import sys

    script = '''
import json, multiprocessing.forkserver as fs, os, time
from tt_bio.rfd4 import io

io._available_mib = lambda: 1 << 20
os.cpu_count = lambda: 4
with io.writer_scope(keep=True):
    io.start_writer(2)
    pool = io.writer_pool(2)
    futs = [pool.submit(time.sleep, 0.5) for _ in range(2)]
    pids = sorted({f.result() or 0 for f in futs} - {0} | {pool.submit(os.getpid).result() for _ in range(8)}
                  | {fs._forkserver._forkserver_pid})
print(json.dumps(pids), flush=True)
time.sleep(60)
'''
    proc = subprocess.Popen([sys.executable, "-c", script], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, cwd=Path(__file__).resolve().parents[1])
    pids = []
    try:
        line = proc.stdout.readline()
        assert line, f"child died early: {proc.stderr.read()}"
        pids = json.loads(line)
        assert len(pids) >= 2
        proc.send_signal(getattr(signal, sig))
        proc.wait(timeout=10)
        still = _wait_gone(pids, timeout=5.0)
        assert still == [], f"writer/forkserver pids outlived the worker ({sig}): {still}"
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        for p in pids:
            if _pid_alive(p):
                os.kill(p, signal.SIGKILL)
