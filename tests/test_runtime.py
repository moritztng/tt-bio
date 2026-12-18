"""Regression: detect_tenstorrent_devices must validate an explicit --device_ids against the
cards actually present, raising a clear error instead of passing a bad id straight through to a
deep, opaque ttnn device-open crash. Host-only; device discovery is monkeypatched (no hardware).
"""
from __future__ import annotations

import os

import pytest

from tt_bio import runtime


@pytest.fixture
def two_cards(monkeypatch):
    monkeypatch.setattr(runtime.glob, "glob",
                        lambda pat: ["/dev/tenstorrent/0", "/dev/tenstorrent/1"])
    # detect_tenstorrent_devices also filters by ambient TT_VISIBLE_DEVICES, so a suite run
    # from a shell pinned to one card would see through the fake two-card box and fail.
    monkeypatch.delenv("TT_VISIBLE_DEVICES", raising=False)
    return None


def test_explicit_ids_selected_when_present(two_cards):
    assert runtime.detect_tenstorrent_devices("0,1", 0, max_workers=10) == [0, 1]
    assert runtime.detect_tenstorrent_devices("1", 0, max_workers=10) == [1]


def test_missing_id_raises_clear_error(two_cards):
    with pytest.raises(ValueError) as ei:
        runtime.detect_tenstorrent_devices("7", 0, max_workers=10)
    msg = str(ei.value)
    assert "7" in msg and "0, 1" in msg  # names the bad id and the available ones


def test_missing_id_when_no_cards(monkeypatch):
    monkeypatch.setattr(runtime.glob, "glob", lambda pat: [])
    with pytest.raises(ValueError) as ei:
        runtime.detect_tenstorrent_devices("0", 0, max_workers=10)
    assert "none detected" in str(ei.value)


def test_num_devices_and_default(two_cards):
    assert runtime.detect_tenstorrent_devices(None, 1, max_workers=10) == [0]
    assert runtime.detect_tenstorrent_devices(None, 0, max_workers=10) == [0, 1]
    assert runtime.detect_tenstorrent_devices(None, 0, max_workers=1) == [0]  # max_workers cap honored


def test_ids_are_dense_umd_indices_when_nodes_have_holes(monkeypatch):
    # .114 after a PCIe error: nodes 0-1 and 3 present, node 2 gone; UMD still numbers 0-2.
    monkeypatch.setattr(runtime.glob, "glob", lambda pat: [
        "/dev/tenstorrent/0", "/dev/tenstorrent/1", "/dev/tenstorrent/3"])
    monkeypatch.setattr(runtime, "tt_bdf_to_index",
                        lambda: {"0000:01:00.0": 0, "0000:02:00.0": 1, "0000:03:00.0": 2})
    monkeypatch.setenv("TT_VISIBLE_DEVICES", "2")
    assert runtime.detect_tenstorrent_devices(None, 0, max_workers=10) == [2]
    monkeypatch.delenv("TT_VISIBLE_DEVICES")
    assert runtime.detect_tenstorrent_devices(None, 0, max_workers=10) == [0, 1, 2]


def test_duplicate_stem_inputs_rejected(tmp_path):
    (tmp_path / "target.fasta").write_text(">A|protein\nMK\n")
    (tmp_path / "target.yaml").write_text("sequences: []\n")
    struct = tmp_path / "structures"
    struct.mkdir()
    with pytest.raises(ValueError, match="share a name stem"):
        runtime.discover_jobs(tmp_path, struct, "cif", override=True)


def test_unique_stems_discovered(tmp_path):
    (tmp_path / "a.fasta").write_text(">A|protein\nMK\n")
    (tmp_path / "b.yaml").write_text("sequences: []\n")
    struct = tmp_path / "structures"
    struct.mkdir()
    jobs = runtime.discover_jobs(tmp_path, struct, "cif", override=True)
    assert sorted(j.id for j in jobs) == ["a", "b"]


def test_host_thread_cap_splits_the_budget_across_cards():
    assert runtime.host_thread_cap(4, 32) == 8
    assert runtime.host_thread_cap(1, 32) == 32
    # never zero, however lopsided the split
    assert runtime.host_thread_cap(64, 4) == 1
    assert runtime.host_thread_cap(0, 8) == 8


def test_host_thread_cap_defaults_to_the_whole_host():
    assert runtime.host_thread_cap(2) == max(1, (os.cpu_count() or 1) // 2)


def test_host_thread_cap_env_caps_every_pool(monkeypatch):
    for var in runtime.HOST_THREAD_VARS:
        monkeypatch.delenv(var, raising=False)
    env = runtime.host_thread_cap_env(4, 32)
    assert env == {var: "8" for var in runtime.HOST_THREAD_VARS}


def test_host_thread_cap_env_leaves_an_operator_value_alone(monkeypatch):
    for var in runtime.HOST_THREAD_VARS:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("OMP_NUM_THREADS", "3")
    # no explicit budget: the operator knows best, only fill in what they left unset
    assert "OMP_NUM_THREADS" not in runtime.host_thread_cap_env(4)
    # explicit budget: the launcher knows how many siblings it started, so it wins
    assert runtime.host_thread_cap_env(4, 32)["OMP_NUM_THREADS"] == "8"


def test_host_thread_cap_env_parks_idle_threads_only_when_cores_are_scarce(monkeypatch):
    for var in runtime.HOST_THREAD_VARS + tuple(runtime.IDLE_THREADS_PARK):
        monkeypatch.delenv(var, raising=False)
    # 64 threads over 32 or 24 concurrent folds is 2 each: no core is left to absorb a spinning
    # pool thread, so the children park theirs. Measured 1.014x and 1.004x on folds per hour.
    assert runtime.IDLE_THREADS_PARK.items() <= runtime.host_thread_cap_env(32, 64).items()
    assert runtime.IDLE_THREADS_PARK.items() <= runtime.host_thread_cap_env(24, 64).items()
    # Width 20 is the boundary, and it is measured, not assumed: 3 threads each reads 0.990x, so
    # one share above the line the lever is a LOSS and has to stay off. Width 16 likewise (0.993x).
    assert not set(runtime.IDLE_THREADS_PARK) & set(runtime.host_thread_cap_env(20, 64))
    assert not set(runtime.IDLE_THREADS_PARK) & set(runtime.host_thread_cap_env(16, 64))
    assert not set(runtime.IDLE_THREADS_PARK) & set(runtime.host_thread_cap_env(1, 64))


def test_host_thread_cap_env_leaves_an_operator_wait_policy_alone(monkeypatch):
    for var in runtime.HOST_THREAD_VARS + tuple(runtime.IDLE_THREADS_PARK):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("OMP_WAIT_POLICY", "ACTIVE")
    env = runtime.host_thread_cap_env(32, 64)
    # all three, not just the one they named: GOMP_SPINCOUNT=0 would undo their ACTIVE anyway
    assert not set(runtime.IDLE_THREADS_PARK) & set(env)
    assert env["OMP_NUM_THREADS"] == "2"         # the thread cap is still ours


def test_host_thread_cap_env_is_byte_identical_above_the_line(monkeypatch):
    """A caller above the parking line gets exactly the env it got before parking existed.

    This is the perf-regression argument for the single-fold and low-concurrency paths, and it is
    mechanical rather than timed: a lone ``tt-bio predict`` sees n_workers == 1, so its share is
    every thread on the box and nothing about its environment moves. Timing it could only measure
    noise.
    """
    for var in runtime.HOST_THREAD_VARS + tuple(runtime.IDLE_THREADS_PARK):
        monkeypatch.delenv(var, raising=False)
    for n_workers, host_threads in ((1, 64), (1, None), (4, 64), (16, 64), (20, 64), (2, 8)):
        env = runtime.host_thread_cap_env(n_workers, host_threads)
        cap = runtime.host_thread_cap(n_workers, host_threads)
        if cap > runtime.IDLE_PARK_THREAD_SHARE:
            assert env == {var: str(cap) for var in runtime.HOST_THREAD_VARS}


def _boltzgen_child_envs(monkeypatch, tmp_path, n_devices, cores, operator_env=None):
    """Run BoltzGen's multi-device fan-out far enough to capture each child's environment.

    ``--debug`` is the branch with no progress view, so a fake Popen that reports success is
    enough to reach the end of the function. Nothing here opens a device.
    """
    import argparse
    import subprocess as _subprocess
    from tt_bio.boltzgen.cli import boltzgen as bg
    import tt_bio.main as bg_main

    for var in runtime.HOST_THREAD_VARS + tuple(runtime.IDLE_THREADS_PARK):
        monkeypatch.delenv(var, raising=False)
    for var, val in (operator_env or {}).items():
        monkeypatch.setenv(var, val)
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(range(cores)))
    monkeypatch.setattr(bg_main, "_detect_p300_devices", lambda: [])
    monkeypatch.setattr(bg.sys, "argv", ["boltzgen", "run", "--output", str(tmp_path)])

    captured = []

    class _Launched(Exception):
        """Every worker is up and its environment recorded; the merge past here is not our subject."""

    class _Proc:
        returncode = 0

        def wait(self):
            # _run_distributed launches all N workers before it waits on any, so the first wait
            # is the exact point where the captured environments are complete.
            raise _Launched

    def _fake_popen(cmd, env=None, **kwargs):
        captured.append(env)
        return _Proc()

    monkeypatch.setattr(_subprocess, "Popen", _fake_popen)
    args = argparse.Namespace(output=tmp_path, num_designs=n_devices, device_ids=None, debug=True)
    with pytest.raises(_Launched):
        bg._run_distributed(args, list(range(n_devices)))
    assert len(captured) == n_devices
    return captured


def test_boltzgen_fanout_uses_the_one_thread_cap_builder(monkeypatch, tmp_path):
    """BoltzGen's per-card fan-out is a DP path and must get the same child env ``predict`` does.

    It used to build that env itself -- a second copy of ``cores // workers`` that never picked up
    idle-thread parking, so the one dispatch path that routinely starves the host (32 single-chip
    design workers on whglx's 64 threads, a 2-thread share) kept spinning its pool threads through
    every device sync. Same builder now, so the rule lands in one place.
    """
    for env in _boltzgen_child_envs(monkeypatch, tmp_path, n_devices=32, cores=64):
        assert env["OMP_NUM_THREADS"] == "2"
        assert runtime.IDLE_THREADS_PARK.items() <= env.items()


def test_boltzgen_fanout_leaves_the_thread_cap_unchanged_above_the_line(monkeypatch, tmp_path):
    """The cap itself must not move: 64 threads over 4 workers is still 16 each, and a fan-out
    with cores to spare still spins, exactly as it did before the builder was shared."""
    for env in _boltzgen_child_envs(monkeypatch, tmp_path, n_devices=4, cores=64):
        assert env["OMP_NUM_THREADS"] == "16"
        assert all(env[var] == "16" for var in runtime.HOST_THREAD_VARS)
        assert not set(runtime.IDLE_THREADS_PARK) & set(env)


def test_boltzgen_fanout_still_respects_an_explicit_operator_setting(monkeypatch, tmp_path):
    """The old code used ``setdefault`` so an operator's OMP_NUM_THREADS survived. Keep that."""
    for env in _boltzgen_child_envs(monkeypatch, tmp_path, n_devices=32, cores=64,
                                    operator_env={"OMP_NUM_THREADS": "7"}):
        assert env["OMP_NUM_THREADS"] == "7"
        # They capped threads, not the wait policy, so parking is still ours to set.
        assert runtime.IDLE_THREADS_PARK.items() <= env.items()


def _hinted_bytes(env):
    """Bytes of this process flagged for huge pages after numpy fills a 32 MB array."""
    import subprocess
    import sys

    code = (
        "import tt_bio, numpy as np; a = np.ones(1 << 25, np.uint8); f = open('/proc/self/smaps').read().split('\\n');"
        "size = 0; total = 0\n"
        "for l in f:\n"
        "    if l.startswith('Size:'): size = int(l.split()[1])\n"
        "    if l.startswith('VmFlags:') and ' hg' in l: total += size\n"
        "print(total)"
    )
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
    return int(out.stdout.split()[-1])


@pytest.mark.skipif(not os.path.exists("/proc/self/smaps"), reason="Linux only")
def test_numpy_arrays_carry_no_hugepage_hint_by_default():
    env = {k: v for k, v in os.environ.items() if k != "NUMPY_MADVISE_HUGEPAGE"}
    assert _hinted_bytes(env) == 0
    assert _hinted_bytes({**env, "NUMPY_MADVISE_HUGEPAGE": "1"}) >= 1 << 14  # an operator's own value wins


def test_hugepage_hint_is_dropped_when_numpy_is_already_loaded(monkeypatch):
    import numpy as np

    multiarray = np.core.multiarray if np.__version__ < "2" else np._core.multiarray
    monkeypatch.delenv("NUMPY_MADVISE_HUGEPAGE", raising=False)
    multiarray._set_madvise_hugepage(True)
    runtime.drop_numpy_hugepage_hint()
    assert multiarray._set_madvise_hugepage(False) is False  # returns the previous setting


def _fake_epyc_galaxy_topo():
    """Single-socket 32-core / 64-thread Zen 4 Galaxy (8 CCDs x 4 cores, NPS1 node 0)."""
    return {
        0: [
            [(ccd * 4 + i, ccd * 4 + i + 32) for i in range(4)]
            for ccd in range(8)
        ]
    }


def _ccd_cpus(ccd: int) -> tuple[int, ...]:
    return tuple(sorted(c for i in range(4) for c in (ccd * 4 + i, ccd * 4 + i + 32)))


def test_plan_worker_cpu_affinity_ccd_assigns_full_l3_domains_and_spreads_ccds():
    topo = _fake_epyc_galaxy_topo()
    all_plan = runtime.plan_worker_cpu_affinity(
        list(range(32)), mode="ccd", total_devices=32, topology=topo, device_numa={i: 0 for i in range(32)}
    )
    assert len(all_plan) == 32
    # Every chip gets a full 4-core / 8-thread L3/CCD domain (4 chips per CCD across 32 chips)
    assert all(len(cpus) == 8 for cpus in all_plan.values())
    counts = {ccd: sum(1 for cpus in all_plan.values() if cpus == _ccd_cpus(ccd)) for ccd in range(8)}
    assert counts == {ccd: 4 for ccd in range(8)}
    # Any contiguous root complex of 8 chips spans all 8 distinct CCDs (1 chip per 32 MiB L3)
    for start in (0, 8, 16, 24):
        assert len({all_plan[c] for c in range(start, start + 8)}) == 8
    # Non-contiguous 8-chip subset [18..23, 25, 27] also spans all 8 distinct CCDs (chip 27 avoids chip 19's CCD 3)
    sub = runtime.plan_worker_cpu_affinity(
        [18, 19, 20, 21, 22, 23, 25, 27], mode="auto", total_devices=32,
        topology=topo, device_numa={i: 0 for i in range(32)},
    )
    assert len(set(sub.values())) == 8
    # Sequential independent single-chip processes observing live avoid_masks achieve the exact same 8 distinct CCDs
    live_masks: list[set[int]] = []
    seq = {}
    for c in [18, 19, 20, 21, 22, 23, 25, 27]:
        p = runtime.plan_worker_cpu_affinity(
            [c], mode="auto", total_devices=32, topology=topo,
            device_numa={i: 0 for i in range(32)}, avoid_masks=live_masks,
        )
        seq[c] = p[c]
        live_masks.append(set(p[c]))
    assert seq == sub
    assert len(set(seq.values())) == 8


def test_plan_worker_cpu_affinity_corepair_and_none():
    topo = _fake_epyc_galaxy_topo()
    cp = runtime.plan_worker_cpu_affinity(
        [0, 18, 27], mode="corepair", total_devices=32, topology=topo, device_numa={}
    )
    assert cp == {0: (0, 32), 18: (18, 50), 27: (27, 59)}
    assert runtime.plan_worker_cpu_affinity([0, 1], mode="none", total_devices=32, topology=topo) == {}
    with pytest.raises(ValueError, match="Unknown cpu affinity mode"):
        runtime.plan_worker_cpu_affinity([0], mode="bogus", topology=topo)


def test_plan_worker_cpu_affinity_respects_dual_numa_and_multicore_ccd_locality():
    # Dual-socket host: 2 NUMA nodes x 2 CCDs x 4 cores = 16 cores; 4 chips (2 per node -> 4 cores/chip)
    topo = {
        0: [
            [(0, 16), (1, 17), (2, 18), (3, 19)],
            [(4, 20), (5, 21), (6, 22), (7, 23)],
        ],
        1: [
            [(8, 24), (9, 25), (10, 26), (11, 27)],
            [(12, 28), (13, 29), (14, 30), (15, 31)],
        ],
    }
    dev_numa = {0: 0, 1: 0, 2: 1, 3: 1}
    plan = runtime.plan_worker_cpu_affinity([0, 1, 2, 3], mode="ccd", total_devices=4,
                                            topology=topo, device_numa=dev_numa)
    # Each chip stays strictly in its PCIe NUMA node and inside a single CCD
    assert plan[0] == (0, 1, 2, 3, 16, 17, 18, 19)
    assert plan[1] == (4, 5, 6, 7, 20, 21, 22, 23)
    assert plan[2] == (8, 9, 10, 11, 24, 25, 26, 27)
    assert plan[3] == (12, 13, 14, 15, 28, 29, 30, 31)


def test_host_cpu_topology_parses_sysfs_tree(tmp_path):
    # Fake 2-CCD x 2-core x 2-SMT sysfs tree on node 0
    (tmp_path / "online").write_text("0-7\n")
    for c in range(8):
        core = c % 4
        ccd = core // 2
        cdir = tmp_path / f"cpu{c}"
        (cdir / "node0").mkdir(parents=True)
        (cdir / "topology").mkdir(parents=True)
        (cdir / "cache" / "index3").mkdir(parents=True)
        (cdir / "topology" / "thread_siblings_list").write_text(f"{core},{core + 4}\n")
        l3 = "0-1,4-5" if ccd == 0 else "2-3,6-7"
        (cdir / "cache" / "index3" / "shared_cpu_list").write_text(l3 + "\n")
    topo = runtime.host_cpu_topology(allowed_cpus=set(range(8)), cpu_sysfs=str(tmp_path))
    assert topo == {0: [[(0, 4), (1, 5)], [(2, 6), (3, 7)]]}


def test_externally_pinned_cpu_masks_deduplicates_child_processes(tmp_path):
    # Parent worker (pid 1000) pinned to CCD 0 + child hostproc (pid 1001) inheriting CCD 0 -> 1 mask.
    # Kernel thread (pid 1002, empty cmdline) and unpinned proc (pid 1003) are ignored.
    proc = tmp_path / "proc"
    sysfs = tmp_path / "cpu"
    sysfs.mkdir()
    (sysfs / "online").write_text("0-63\n")
    for pid, ppid, cmd, mask in (
        (1000, 1, b"python\x00cell1.py", "0-3,32-35"),
        (1001, 1000, b"python\x00hostproc", "0-3,32-35"),
        (1002, 2, b"", "0"),
        (1003, 1, b"bash", "0-63"),
        (1004, 1, b"python\x00worker", "4-7,36-39"),
    ):
        d = proc / str(pid)
        d.mkdir(parents=True)
        (d / "cmdline").write_bytes(cmd)
        (d / "status").write_text(f"Name:\tp\nPPid:\t{ppid}\nCpus_allowed_list:\t{mask}\n")
    masks = runtime.externally_pinned_cpu_masks(proc_root=str(proc), cpu_sysfs=str(sysfs))
    assert masks == [set(_ccd_cpus(0)), set(_ccd_cpus(1))]


def test_apply_device_cpu_affinity_respects_external_pin_in_auto_mode(tmp_path, monkeypatch):
    (tmp_path / "online").write_text("0-7\n")
    set_calls = []
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {2, 6})
    monkeypatch.setattr(os, "sched_setaffinity", lambda pid, cpus: set_calls.append(set(cpus)))
    got = runtime.apply_device_cpu_affinity(0, mode="auto", total_devices=4, cpu_sysfs=str(tmp_path))
    assert got == (2, 6)
    assert set_calls == []


def test_worker_apply_tt_environment_clamps_omp_to_pinned_cpus(monkeypatch):
    from tt_bio import worker

    pinned = []
    monkeypatch.setattr(worker.os, "sched_setaffinity", lambda pid, cpus: pinned.append(set(cpus)))
    monkeypatch.setattr(worker.os, "sched_getaffinity", lambda pid: set(_ccd_cpus(2)))
    monkeypatch.setenv("OMP_NUM_THREADS", "16")
    monkeypatch.setenv("MKL_NUM_THREADS", "2")
    worker._apply_tt_environment({
        "accelerator": "tenstorrent",
        "device_id": 18,
        "visible_devices": "18",
        "logical_device_id": 0,
        "cpu_affinity": _ccd_cpus(2),
    })
    assert pinned == [set(_ccd_cpus(2))]
    assert os.environ["OMP_NUM_THREADS"] == "8"
    assert os.environ["MKL_NUM_THREADS"] == "2"
    assert os.environ["TT_VISIBLE_DEVICES"] == "18"


def test_local_workers_sets_cpu_affinity_by_mode(monkeypatch):
    from tt_bio import main as M

    topo = _fake_epyc_galaxy_topo()
    monkeypatch.setattr(M, "_require_ttnn", lambda: None)
    monkeypatch.setattr(M, "_warn_conflicting_mpi_env", lambda: None)
    monkeypatch.setattr(M, "_build_worker_device_assignments",
                        lambda devs: {d: {"visible_devices": str(d), "logical_device_id": 0} for d in devs})
    monkeypatch.setattr(runtime, "tt_bdf_to_index",
                        lambda: {f"0000:{i:02x}:00.0": i for i in range(32)})
    monkeypatch.setattr(M, "tt_bdf_to_index", runtime.tt_bdf_to_index)
    monkeypatch.setattr(runtime.glob, "glob", lambda pat: [f"/dev/tenstorrent/{i}" for i in range(32)])
    monkeypatch.setattr(runtime, "host_cpu_topology", lambda allowed=None: topo)
    monkeypatch.setattr(runtime, "tt_device_numa_nodes", lambda: {i: 0 for i in range(32)})
    monkeypatch.setattr(M, "externally_pinned_cpu_masks", lambda: [])
    monkeypatch.delenv("TT_VISIBLE_DEVICES", raising=False)

    # Multi-card predict (auto) pins each chip to a distinct full L3/CCD domain
    ws = M._local_workers("tenstorrent", 0, "18,19,20,21", max_workers=4, cpu_affinity="auto")
    assert [w.cpu_affinity for w in ws] == [_ccd_cpus(2), _ccd_cpus(3), _ccd_cpus(4), _ccd_cpus(5)]
    # Single-card predict (auto, pin_single=False) stays unpinned
    ws1 = M._local_workers("tenstorrent", 0, "18", max_workers=1, cpu_affinity="auto", pin_single=False)
    assert ws1[0].cpu_affinity is None
    # Single-card worker/controller on a multi-chip host (pin_single=True) pins to its L3/CCD domain
    ws1_srv = M._local_workers("tenstorrent", 0, "18", max_workers=1, cpu_affinity="auto", pin_single=True)
    assert ws1_srv[0].cpu_affinity == _ccd_cpus(2)
    # Explicit none disables pinning
    ws_none = M._local_workers("tenstorrent", 0, "18,19", max_workers=2, cpu_affinity="none", pin_single=True)
    assert [w.cpu_affinity for w in ws_none] == [None, None]
    # Explicit corepair pins chip k -> (k, k+32)
    ws_cp = M._local_workers("tenstorrent", 0, "18,19", max_workers=2, cpu_affinity="corepair")
    assert [w.cpu_affinity for w in ws_cp] == [(18, 50), (19, 51)]


def test_plan_worker_cpu_affinity_avoids_externally_pinned_tenants():
    topo = _fake_epyc_galaxy_topo()
    # Co-resident tenant holds legacy corepair pins on CCDs 1, 3, 4, 7 (CCDs 0, 2, 5, 6 are empty)
    tenant_masks = [{k, k + 32} for k in (7, 13, 14, 16, 17, 28, 30)]
    plan4 = runtime.plan_worker_cpu_affinity(
        [18, 19, 20, 21],
        mode="ccd",
        total_devices=32,
        topology=topo,
        device_numa={i: 0 for i in range(32)},
        avoid_masks=tenant_masks,
    )
    # All 4 chips land strictly on the 4 completely empty CCDs (0, 2, 5, 6)
    assert set(plan4.values()) == {_ccd_cpus(0), _ccd_cpus(2), _ccd_cpus(5), _ccd_cpus(6)}
    # Also test legacy flat avoid_cpus parameter
    tenant_flat = {c for m in tenant_masks for c in m}
    plan4_flat = runtime.plan_worker_cpu_affinity(
        [18, 19, 20, 21],
        mode="ccd",
        total_devices=32,
        topology=topo,
        device_numa={i: 0 for i in range(32)},
        avoid_cpus=tenant_flat,
    )
    assert set(plan4_flat.values()) == {_ccd_cpus(0), _ccd_cpus(2), _ccd_cpus(5), _ccd_cpus(6)}
