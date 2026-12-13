from concat_census import pairs, signature


def _calls(*specs):
    return {signature(shapes, dim): 1 for shapes, dim in specs}


def test_the_measured_pair_is_a_different_dim_group():
    # [N,U] x3 at dim=1 is lifted to [1,1,N,U] at dim 3; [1,1,N,U] x3 at dim=1 stays at dim 1.
    dd, ro = pairs(_calls(([(4096, 64)] * 3, 1), ([(1, 1, 4096, 64)] * 3, 1)))
    assert len(dd) == 1 and dd[0]["dims"] == {"1": [4], "3": [2]} and ro == []


def test_rank_alone_is_reported_apart():
    dd, ro = pairs(_calls(([(4096, 64)] * 3, -1), ([(1, 1, 4096, 64)] * 3, 3), ([(1, 4096, 64)] * 3, 2)))
    assert dd == [] and ro[0]["dims"] == {"3": [2, 3, 4]}


def test_different_parts_never_pair():
    dd, ro = pairs(_calls(([(1, 1, 4096, 64)] * 3, 1), ([(1, 1, 4096, 64)] * 2, 3), ([(1, 1, 4096, 32)] * 3, 3)))
    assert dd == [] and ro == []


def test_a_concat_in_a_spawned_worker_is_seen(tmp_path):
    # `predict` folds in spawned workers. Stand-ins for ttnn and the tt-bio CLI, the tool itself unchanged.
    import json, os, subprocess, sys
    (tmp_path / "ttnn.py").write_text("def concat(tensors, dim=0):\n    return 'stock'\n")
    (tmp_path / "tt_bio").mkdir()
    (tmp_path / "tt_bio" / "__init__.py").write_text("")
    (tmp_path / "tt_bio" / "main.py").write_text(
        "import multiprocessing as mp\n"
        "class T:\n"
        "    dtype, layout = 'bf16', 'TILE'\n"
        "    def __init__(self, *shape): self.shape = shape\n"
        "def fold(parts):\n"
        "    import ttnn\n"
        "    for shape, dim in parts:\n"
        "        assert ttnn.concat([T(*shape)] * 3, dim) == 'stock'\n"
        "class cli:\n"
        "    @staticmethod\n"
        "    def main(args, standalone_mode):\n"
        "        parts = [((4096, 64), 1), ((1, 1, 4096, 64), 1)] if args == ['pair'] else []\n"
        "        p = mp.get_context('spawn').Process(target=fold, args=(parts,)); p.start(); p.join()\n"
        "        raise SystemExit(p.exitcode)\n")
    tool = os.path.join(os.path.dirname(os.path.abspath(__file__)), "concat_census.py")

    def run(arg):
        out = tmp_path / f"{arg}.json"
        r = subprocess.run([sys.executable, tool, "--out", str(out), "--", arg], cwd=tmp_path,
                           env={**os.environ, "PYTHONPATH": str(tmp_path)})
        return r.returncode, json.loads(out.read_text())

    rc, out = run("pair")
    assert rc == 1 and out["concat_processes"] == 1 and out["signatures"] == 2 and len(out["different_dim"]) == 1
    rc, out = run("none")
    assert rc == 3 and out["signatures"] == 0 and out["hooked_processes"] == 1
