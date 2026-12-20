"""Card-free unit tests for Wormhole T1 levers (trimul_t1_lofi, t1_ln_nogb, trimul_t1_xn8, trimul_t1_wpair)."""
import pathlib

import torch

from tt_bio import tenstorrent as T, trimul_tail as TT
from tt_bio.rfd4 import trunk as R


def test_t1_levers_registered_and_dropped_in_training():
    for name in ("trimul_t1_lofi", "t1_ln_nogb", "trimul_t1_xn8", "trimul_t1_wpair", "trimul_t1_gwrp4"):
        assert name in T.LEVERS
        assert name in T.UNGRADED_LEVERS
        assert name in R.TRAIN_DROPS


def test_t1_stack_is_wormhole_only():
    """The graded stack is on by default for RFD4 on Wormhole, normal and --fast, and reaches nothing else."""
    assert R.WH_T1_LEVERS == {"trimul_t1_lofi", "t1_ln_nogb", "trimul_t1_xn8", "trimul_t1_wpair", "trimul_t1_gwrp4"}
    assert R.WH_T1_LEVERS <= R.WH_NORMAL_LEVERS
    assert R.WH_T1_LEVERS <= R.WH_FAST_LEVERS
    # Blackhole's sets, RFD4 training and every other model's set are untouched.
    assert not (R.WH_T1_LEVERS & (R.NORMAL_LEVERS | R.FAST_LEVERS))
    assert R.WH_T1_LEVERS <= R.TRAIN_DROPS
    assert not (R.WH_T1_LEVERS & T.FAST_LEVERS)


def test_t1_host_weights_fold_gamma_exact_fp64():
    gen = torch.Generator().manual_seed(42)
    K, H, C = 384, 256, 384
    g_in = torch.randn(K, 2 * H, generator=gen, dtype=torch.bfloat16)
    p_in = torch.randn(K, 2 * H, generator=gen, dtype=torch.bfloat16)
    g_out = torch.randn(K, C, generator=gen, dtype=torch.bfloat16)
    gamma = (1.2 + 0.4 * torch.randn(K, generator=gen)).to(torch.bfloat16)
    xn = torch.randn(2, 16, K, generator=gen, dtype=torch.bfloat16)

    wp_f, wg_f, wgo_f = TT.t1_host_weights(g_in, p_in, g_out, ln_w=gamma)
    assert tuple(wp_f.shape) == (2 * H, K)
    assert tuple(wg_f.shape) == (2 * H, K)
    assert tuple(wgo_f.shape) == (K, C)

    xn_g = xn.double() * gamma.double().view(1, 1, K)
    ref_p = xn_g @ p_in.double()
    ref_g = xn_g @ g_in.double()
    ref_o = xn_g @ g_out.double()

    got_p = xn.double() @ wp_f.double().t()
    got_g = xn.double() @ wg_f.double().t()
    got_o = xn.double() @ wgo_f.double()

    for got, ref in ((got_p, ref_p), (got_g, ref_g), (got_o, ref_o)):
        rel = float((got - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt())
        assert rel < 1e-6


def test_t1_cb_plan_nogb_xn8_ln_batch_fits_wh_l1():
    wh_l1 = 1_499_136
    # tri_in: nogb drops c_8/c_9, t1_lnf=1 shrinks c_17 to Mb, xn8 halves c_1
    bf, f32 = TT.t1_cb_plan(12, 16, 12, "gather", nb=8, il=8, w8=True, split=True, b8=True, fg=True,
                            plan=(1, 8), stats=False, ln_batch=4, no_gb=1, t1_lnf=1)
    bf_ids = {i for i, _ in bf}
    assert 8 not in bf_ids and 9 not in bf_ids
    f32_map = dict(f32)
    assert f32_map[17] == 4
    b_in = TT.t1_cb_bytes(12, 16, 12, "gather", nb=8, il=8, w8=True, split=True, b8=True, fg=True,
                          plan=(1, 8), ln_batch=4, no_gb=1, t1_lnf=1, xn8=True)
    assert b_in < 0.85 * wh_l1

    # tri_out (stats=True): folded gamma drops the gamma/beta CBs (c_8, c_9) and unused var/tmp (c_13, c_17) under lnf=2
    bf_s, f32_s = TT.t1_cb_plan(12, 16, 12, "gather", nb=8, il=8, w8=True, split=True, b8=True, fg=True,
                                plan=(1, 8), stats=True, ln_batch=2, no_gb=1, t1_lnf=2)
    assert 8 not in {i for i, _ in bf_s} and 9 not in {i for i, _ in bf_s}
    assert 13 not in dict(f32_s) and 17 not in dict(f32_s)
    assert TT._t1_ln_batch_mb(2, 8, False, True, False, no_gb=1) == 2
    assert TT._t1_ln_batch_mb(2, 8, False, True, False, no_gb=0) == 0


def test_t1_gwrp4_promoted_on_wh_and_l1_gate():
    name = "trimul_t1_gwrp4"
    assert name in T.LEVERS
    assert name in T.UNGRADED_LEVERS
    assert name in R.TRAIN_DROPS
    assert name in R.WH_NORMAL_LEVERS
    assert name in R.WH_FAST_LEVERS
    assert name not in R.NORMAL_LEVERS
    assert name not in R.FAST_LEVERS
    wh_gate = 0.85 * 1_395_424
    # tri_in (stats=False) and tri_out (stats=True, t1_lnf=2) both fit real 0.85 WH L1 gate under pair4=True.
    b_in = TT.t1_cb_bytes(12, 16, 12, "gather", nb=8, il=8, w8=True, split=True, b8=True, fg=True,
                          plan=(1, 8), stats=False, no_gb=1, t1_lnf=3, xn8=True,
                          wpair=2, g8=True, x8=True, pair4=True)
    b_out = TT.t1_cb_bytes(12, 16, 12, "gather", nb=8, il=8, w8=True, split=True, b8=True, fg=True,
                           plan=(1, 8), stats=True, no_gb=1, t1_lnf=2, xn8=True,
                           wpair=2, g8=True, x8=True, pair4=True)
    assert b_in == 1_162_752 and b_in <= wh_gate
    assert b_out == 1_181_184 and b_out <= wh_gate
    # cb_var (13) and cb_tmp (17) are only dropped when no_gb and (t1_lnf & 2).
    _, f32_lnf2 = TT.t1_cb_plan(12, 16, 12, "gather", nb=8, il=8, w8=True, split=True, b8=True, fg=True,
                                plan=(1, 8), stats=True, no_gb=1, t1_lnf=2, wpair=2, pair4=True)
    _, f32_lnf0 = TT.t1_cb_plan(12, 16, 12, "gather", nb=8, il=8, w8=True, split=True, b8=True, fg=True,
                                plan=(1, 8), stats=True, no_gb=1, t1_lnf=0, wpair=2, pair4=True)
    assert 13 not in dict(f32_lnf2) and 17 not in dict(f32_lnf2)
    assert 13 in dict(f32_lnf0) and 17 in dict(f32_lnf0)


def test_cell_resume_clears_the_compile_dir_at_every_width(tmp_path):
    """A killed cell compiles at width 1 and at the measured width; a retry must find both dirs gone.

    Two whole-design ABBA cells died with `FileExistsError` on `b1/compile-s1000` after a JapanFold recall,
    because the resume helper only cleared `b{batch}/compile-s<seed>`.
    """
    import importlib.util
    import json

    spec = importlib.util.spec_from_file_location(
        "cell_resume", pathlib.Path(__file__).resolve().parents[1] / "perf/rfd4/whfuse/cell_resume.py")
    cr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cr)

    out = tmp_path / "cand-a"
    for d in ("b1/compile-s1000", "b4/compile-s1000", "b4/measure-s1010"):
        (out / d).mkdir(parents=True)
        (out / d / "x.cif").write_text("x")
    (out / "runs.jsonl").write_text(json.dumps({"kind": "cold", "phase": "compile", "seed": 1000}) + "\n")

    seed, left = cr.resume(out, 1000, 2, 4)
    assert (seed, left) == (1000, 2)  # nothing banked: the measure seed has one CIF of four
    assert not (out / "b1/compile-s1000").exists()
    assert not (out / "b4/compile-s1000").exists()
    assert not (out / "b4/measure-s1010").exists()


def test_cell_resume_keeps_banked_seeds_and_only_clears_the_new_compile(tmp_path):
    import importlib.util
    import json

    spec = importlib.util.spec_from_file_location(
        "cell_resume", pathlib.Path(__file__).resolve().parents[1] / "perf/rfd4/whfuse/cell_resume.py")
    cr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cr)

    out = tmp_path / "base-a"
    banked = out / "b4/measure-s1010"
    banked.mkdir(parents=True)
    for i in range(4):
        (banked / f"d{i}.cif").write_text("x")
    (out / "b1/compile-s1000").mkdir(parents=True)
    (out / "b1/compile-s1001").mkdir(parents=True)
    (out / "runs.jsonl").write_text(
        json.dumps({"kind": "warm", "phase": "measure", "seed": 1010, "designs": 4}) + "\n")

    seed, left = cr.resume(out, 1000, 2, 4)
    assert (seed, left) == (1001, 1)
    assert banked.is_dir() and len(list(banked.glob("*.cif"))) == 4
    assert not (out / "b1/compile-s1001").exists()  # the width-1 compile this attempt will redo
    assert (out / "b1/compile-s1000").is_dir()  # an older attempt's, out of this attempt's way


def test_cell_resume_redoes_a_discarded_batch(tmp_path):
    """A contended batch writes CIFs and a timing record, but it is not data; the retry must redo that seed."""
    import importlib.util
    import json

    spec = importlib.util.spec_from_file_location(
        "cell_resume", pathlib.Path(__file__).resolve().parents[1] / "perf/rfd4/whfuse/cell_resume.py")
    cr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cr)

    out = tmp_path / "cand-b"
    d = out / "b4/measure-s1010"
    d.mkdir(parents=True)
    for i in range(4):
        (d / f"d{i}.cif").write_text("x")
    (out / "runs.jsonl").write_text(json.dumps(
        {"kind": "warm", "phase": "measure", "seed": 1010, "designs": 4,
         "discard": "contended: 71.2 foreign cores > 60"}) + "\n")

    assert cr.resume(out, 1000, 2, 4) == (1000, 2)
    assert not d.exists()


def _load_module(rel):
    import importlib.util
    p = pathlib.Path(__file__).resolve().parents[1] / rel
    spec = importlib.util.spec_from_file_location(pathlib.Path(rel).stem, p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_grade_ab_keeps_a_discarded_batch_out_of_the_timing_mean(tmp_path):
    """A contended batch is a structure, not a timing: it must not move a leg's mean s/design."""
    import json

    ga = _load_module("perf/rfd4/whfuse/grade_ab.py")
    leg = tmp_path / "cand-a"
    leg.mkdir()
    recs = [
        {"kind": "warm", "phase": "measure", "seed": 1010, "designs": 4, "design_s": 64.0, "wall_s": 65.0,
         "aiclk_mhz": 1000, "aiclk_min_mhz": 960, "card": "9"},
        {"kind": "warm", "phase": "measure", "seed": 1011, "designs": 4, "design_s": 96.0, "wall_s": 97.0,
         "aiclk_mhz": 760, "aiclk_min_mhz": 700, "card": "9", "discard": "contended: 81.0 foreign cores > 60"},
    ]
    (leg / "runs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))

    info = ga.load_leg(leg)
    assert info["n_batches"] == 1 and info["n_discarded"] == 1
    assert info["design_s_mean"] == 16.0  # the 24.0 s/design contended batch is out
    assert info["aiclk_median"] == 1000.0  # and so is its depressed clock
    assert 1011 in info["discards"] and 1011 in info["by_seed"]  # still available to the structural grade

def test_grade_ab_pairs_every_counterbalanced_round_on_disk(tmp_path):
    """A second round (c, d) extends the ABBA and the graded population without renaming a leg."""
    import json
    import subprocess
    import sys

    def leg(name, per_design):
        d = tmp_path / name
        d.mkdir()
        recs = [{"kind": "warm", "phase": "measure", "seed": s, "designs": 4, "design_s": 4 * per_design,
                 "wall_s": 4 * per_design + 1, "aiclk_mhz": 1000, "aiclk_min_mhz": 960, "card": "9"}
                for s in (10, 11)]
        (d / "runs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))

    for part in ("a", "b", "c", "d"):
        leg(f"cand-{part}", 16.0)
        leg(f"base-{part}", 16.5)
    out = tmp_path / "grade.json"
    r = subprocess.run([sys.executable, "perf/rfd4/whfuse/grade_ab.py", "--dir", str(tmp_path), "--out", str(out)],
                       capture_output=True, text=True,
                       cwd=str(pathlib.Path(__file__).resolve().parents[1]))
    assert r.returncode == 0, r.stderr
    rep = json.loads(out.read_text())
    assert [p["part"] for p in rep["pairs"]] == ["a", "b", "c", "d"]
    assert rep["abba"]["n_parts"] == 4
    assert rep["abba"]["delta_design_s"] == -0.5


def _runs(path, recs):
    import json
    path.mkdir(parents=True, exist_ok=True)
    (path / "runs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))


def _measure(seed, digests, card, design_s=64.0, designs=4):
    return {"kind": "warm", "phase": "measure", "seed": seed, "designs": designs, "design_s": design_s,
            "design_digests": digests, "card": card, "aiclk_mhz": 1000}


def test_land_check_flip_needs_a_different_chip_and_equal_design_digests(tmp_path):
    """The flip cell proves two things at once, so both have to hold for a pass."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "land_check", pathlib.Path(__file__).resolve().parents[1] / "perf/rfd4/wht1/land_check.py")
    lc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lc)

    digs = ["a", "b", "c", "d"]
    _runs(tmp_path / "ab4/cand-a", [_measure(1010, digs, "26")])
    _runs(tmp_path / "flipx", [_measure(1010, digs, "11")])
    rep = lc.flip_check(tmp_path)
    assert rep["state"] == "pass" and rep["n_designs"] == 4 and rep["equal"] == {1010: True}

    _runs(tmp_path / "flipx", [_measure(1010, digs, "26")])  # same chip proves only determinism on one chip
    assert lc.flip_check(tmp_path)["state"] == "fail"

    _runs(tmp_path / "flipx", [_measure(1010, ["a", "b", "c", "X"], "11")])  # one design moved
    assert lc.flip_check(tmp_path)["state"] == "fail"

    _runs(tmp_path / "flipx", [_measure(9999, digs, "11")])  # a seed the graded arm never ran proves nothing
    assert lc.flip_check(tmp_path)["state"] == "fail"


def test_land_check_reports_a_missing_cell_as_pending_not_pass(tmp_path):
    """An absent file is not evidence: no cell on disk has to read as owed."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "land_check", pathlib.Path(__file__).resolve().parents[1] / "perf/rfd4/wht1/land_check.py")
    lc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lc)

    assert lc.flip_check(tmp_path)["state"] == "pending"
    assert {v["state"] for v in lc.smoke_check(tmp_path).values()} == {"pending"}
    assert lc.pair_check(tmp_path, "ab1")["state"] == "pending"

    (tmp_path / "sm-128b8").mkdir()
    (tmp_path / "sm-128b8/rc").write_text("1\n")
    assert lc.smoke_check(tmp_path)["128b8"]["state"] == "fail"
    _runs(tmp_path / "sm-128b8", [_measure(1200, ["a"] * 8, "3", design_s=24.0, designs=8)])
    (tmp_path / "sm-128b8/rc").write_text("0\n")
    assert lc.smoke_check(tmp_path)["128b8"] == {"state": "pass", "rc": "0", "s_per_design": 3.0,
                                                 "aiclk_median": 1000}


def test_t1_wpair_cb_plan_fits_wh_l1():
    # Actual Wormhole allocator bank bytes reported by get_memory_view(L1).total_bytes_per_bank on .108.
    wh_bank = 1_395_424
    gate = 0.85 * wh_bank
    bf0, _ = TT.t1_cb_plan(12, 16, 12, "gather", nb=8, il=8, w8=True, split=True, b8=True, fg=True,
                           plan=(1, 8), no_gb=1, wpair=0)
    bf1, _ = TT.t1_cb_plan(12, 16, 12, "gather", nb=8, il=8, w8=True, split=True, b8=True, fg=True,
                           plan=(1, 8), no_gb=1, wpair=1)
    assert dict(bf0)[24] == 16 and dict(bf0)[25] == 16
    assert dict(bf1)[24] == 64 and dict(bf1)[25] == 64
    kw = dict(nb=8, il=8, w8=True, split=True, b8=True, fg=True, plan=(1, 8), no_gb=1, xn8=True)
    # RFD4 WH_NORMAL_LEVERS runs x=bfp8 and g_out=bfp8: fits both without and with forwarded stats.
    b0 = TT.t1_cb_bytes(12, 16, 12, "gather", wpair=0, t1_lnf=3, stats=False, g8=True, x8=True, **kw)
    b2 = TT.t1_cb_bytes(12, 16, 12, "gather", wpair=2, t1_lnf=3, stats=False, g8=True, x8=True, **kw)
    b2_st = TT.t1_cb_bytes(12, 16, 12, "gather", wpair=2, t1_lnf=2, stats=True, g8=True, x8=True, **kw)
    assert b0 == 919_040
    assert b2 == 1_146_368 and b2 <= gate
    assert b2_st == 1_164_800 and b2_st <= gate
    # Omitting g8/x8 (the old bug) or running bf16 x exceeds the 0.85 gate on Wormhole.
    assert TT.t1_cb_bytes(12, 16, 12, "gather", wpair=2, t1_lnf=3, **kw) > gate
    assert TT.t1_cb_bytes(12, 16, 12, "gather", wpair=2, t1_lnf=3, g8=True, x8=False, **kw) > gate


def test_land_check_pair_is_cand_minus_base_per_part(tmp_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "land_check", pathlib.Path(__file__).resolve().parents[1] / "perf/rfd4/wht1/land_check.py")
    lc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lc)

    for part, (c, b) in {"a": (96.0, 100.0), "b": (97.0, 100.0)}.items():
        _runs(tmp_path / f"ab1/cand-{part}", [_measure(5000, ["x"], "7", design_s=c, designs=4)])
        _runs(tmp_path / f"ab1/base-{part}", [_measure(5000, ["y"], "7", design_s=b, designs=4)])
    rep = lc.pair_check(tmp_path, "ab1")
    assert rep["state"] == "complete"
    assert [p["delta_design_s"] for p in rep["pairs"]] == [-1.0, -0.75]
    assert rep["delta_design_s"] == -0.875

    _runs(tmp_path / "ab1/cand-b", [dict(_measure(5000, ["x"], "7", design_s=96.0), discard="host contention")])
    assert lc.pair_check(tmp_path, "ab1")["state"] == "partial"  # a discarded batch is not a timing
