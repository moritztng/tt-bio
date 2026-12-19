"""An offline MSA search runs at the lowest CPU priority, so it only takes what folds leave.

Host load has taken the same fold from 158 s to 262 s. The search runs the real
``compute_msa_offline`` in its own process with a stand-in ``colabfold_search`` on PATH that
records the nice value it ran at.
"""
import os
import subprocess
import sys
import textwrap

STUB = """#!/bin/sh
# colabfold_search FASTA DB OUT ...: note the nice value; write an a3m per query.
cut -d' ' -f19 /proc/$$/stat > "$LOG"
out="$3"; mkdir -p "$out"
grep '^>' "$1" | cut -c2- | while read -r n; do printf '>q\\nMK\\n' > "$out/$n.a3m"; done
"""

SEARCH = textwrap.dedent("""
    import sys
    from pathlib import Path
    import os
    from tt_bio import main as m
    before = os.nice(0)
    m.compute_msa_offline({"s0": "MKTAYIAKQR"}, "s0", Path(sys.argv[1]), sys.argv[2], pair=False)
    print(before, os.nice(0))
""")


def test_a_search_runs_at_the_lowest_cpu_priority(tmp_path):
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    stub = bin_ / "colabfold_search"
    stub.write_text(STUB)
    stub.chmod(0o755)
    (tmp_path / "db").mkdir()
    env = {**os.environ, "PATH": f"{bin_}:{os.environ['PATH']}", "LOG": str(tmp_path / "log")}
    r = subprocess.run([sys.executable, "-c", SEARCH, str(tmp_path / "msa"), str(tmp_path / "db")],
                       env=env, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
    assert (tmp_path / "log").read_text().split() == ["19"]
    assert (tmp_path / "msa" / "s0.a3m").exists()
    before, after = r.stdout.split()[-2:]
    assert before == after            # the caller's own priority is untouched


def test_a_search_borrows_idle_cores_above_its_share(monkeypatch):
    from tt_bio import main as m
    monkeypatch.setattr(m.os, "cpu_count", lambda: 64)
    monkeypatch.setenv("OMP_NUM_THREADS", "2")
    for load, want in [(0.0, 8), (58.2, 5), (63.0, 2), (90.0, 2)]:
        monkeypatch.setattr(m.os, "getloadavg", lambda load=load: (load, 0.0, 0.0))
        assert m._search_threads() == want, load
    monkeypatch.delenv("OMP_NUM_THREADS")
    # Without a share: 8 threads per query, up to every core.
    assert [m._search_threads(q) for q in (1, 3, 8, 100)] == [8, 24, 64, 64]


ARGS_STUB = """#!/bin/sh
# colabfold_search FASTA DB OUT ...: record the queries and --threads of this call.
out="$3"; mkdir -p "$out"
t=$(echo "$*" | sed 's/.*--threads \\([0-9]*\\).*/\\1/')
echo "$(grep '^>' "$1" | cut -c2- | tr '\\n' ,) $t" >> "$LOG"
grep '^>' "$1" | cut -c2- | while read -r n; do printf '>q\\nMK\\n' > "$out/$n.a3m"; done
"""

THREE = textwrap.dedent("""
    import sys
    from pathlib import Path
    from tt_bio import main as m
    m.os.cpu_count = lambda: 64     # a Galaxy host, whatever runs the test
    m.compute_msa_offline({"s0": "MKTAYIAKQR", "s1": "MKV", "s2": "MAL"}, "t",
                          Path(sys.argv[1]), sys.argv[2], pair=False)
""")


def _three(tmp_path, **env_extra):
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    stub = bin_ / "colabfold_search"
    stub.write_text(ARGS_STUB)
    stub.chmod(0o755)
    (tmp_path / "db").mkdir()
    env = {k: v for k, v in os.environ.items() if k != "OMP_NUM_THREADS"}
    env.update(PATH=f"{bin_}:{os.environ['PATH']}", LOG=str(tmp_path / "log"), **env_extra)
    r = subprocess.run([sys.executable, "-c", THREE, str(tmp_path / "msa"), str(tmp_path / "db")],
                       env=env, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
    assert sorted(p.name for p in (tmp_path / "msa").glob("*.a3m")) == ["s0.a3m", "s1.a3m", "s2.a3m"]
    return sorted((tmp_path / "log").read_text().split("\n")[:-1])


def test_a_few_queries_search_one_by_one_without_a_share(tmp_path):
    assert _three(tmp_path) == ["s0, 8", "s1, 8", "s2, 8"]


def test_a_worker_share_keeps_one_batched_search(tmp_path):
    calls = _three(tmp_path, OMP_NUM_THREADS="2")
    assert len(calls) == 1 and calls[0].startswith("s0,s1,s2, ")
