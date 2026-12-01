"""perf/pnr/cells_to_page.py puts only protocol-clean cells on the page, and the guard refuses its fake fixture."""
from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "perf" / "pnr"))
import cells_to_page as c2p  # noqa: E402


def test_fake_fixture_builds_every_row_and_the_guard_refuses_it(tmp_path):
    out = tmp_path / "perf.json"
    subprocess.run([sys.executable, str(REPO / "perf/pnr/cells_to_page.py"), "--fake", "--out", str(out)],
                   check=True, capture_output=True)
    d = json.loads(out.read_text())
    assert "mol1" in [m["id"] for m in d["models"]]
    assert {"bindcraft2", "rfd4"} <= {m["id"] for m in d["design"]["models"]}
    g = subprocess.run([sys.executable, str(REPO / "scripts/site_publish_guard.py"), "--data", str(out)],
                       capture_output=True, text=True)
    assert g.returncode == 1 and "fake render fixture" in g.stderr


def test_fake_never_writes_the_published_file():
    r = subprocess.run([sys.executable, str(REPO / "perf/pnr/cells_to_page.py"), "--fake"],
                       capture_output=True, text=True)
    assert r.returncode != 0 and "never writes" in r.stderr


@pytest.mark.parametrize("break_it, msg", [
    (lambda tt, gpu: tt["mol1"].update(aiclk_min=1100), "void"),
    (lambda tt, gpu: tt["bindcraft2"].update(n=4), "n=4"),
    (lambda tt, gpu: tt["rfd4"].pop("batch"), "batch"),
    (lambda tt, gpu: gpu["b200"]["rfd4"]["arms"].update(
        quicker=dict(gpu["b200"]["rfd4"]["arms"]["fake-arm"], s_per_design=0.1)), "slower than quicker"),
])
def test_a_cell_off_protocol_is_refused(break_it, msg):
    tt, gpu = c2p.fake_cells()
    tt, gpu = copy.deepcopy(tt), copy.deepcopy(gpu)
    break_it(tt, gpu)
    with pytest.raises(SystemExit, match=msg):
        c2p.build(tt, gpu, {})


def test_a_faster_screen_rung_below_n5_does_not_outrank_the_chosen_arm():
    tt, gpu = copy.deepcopy(c2p.fake_cells())
    arms = gpu["b200"]["rfd4"]["arms"]
    arms["rung"] = dict(arms["fake-arm"], s_per_design=0.1, n=1)
    c2p.build(tt, gpu, {})


def test_rfd4_cells_carry_each_sides_batch():
    tt, gpu = c2p.fake_cells()
    rows = dict((r["id"], r) for _, r in c2p.build(tt, gpu, {}))
    assert {k: c["batch"] for k, c in rows["rfd4"]["cells"].items()} == \
        {"p150a": 20, "h200": 256, "b200": 256, "a100": 256}
    assert all(c["ref"] == "stock" for k, c in rows["mol1"]["cells"].items() if k != "p150a")


def test_a_row_subset_replaces_only_those_rows(tmp_path):
    out = tmp_path / "perf.json"
    subprocess.run([sys.executable, str(REPO / "perf/pnr/cells_to_page.py"), "--fake", "--rows", "rfd4",
                    "--out", str(out)], check=True, capture_output=True)
    d = json.loads(out.read_text())
    base = json.loads((REPO / "site/data/perf-512aa.json").read_text())
    design, base_design = ({m["id"]: m for m in x["design"]["models"]} for x in (d, base))
    assert design["rfd4"]["cells"]["p150a"]["versions"].startswith("FAKE")
    assert {k: v for k, v in design.items() if k != "rfd4"} == {k: v for k, v in base_design.items() if k != "rfd4"}
    assert d["models"] == base["models"]
    prose = " ".join(d["design"][k] for k in ("cond", "note", "methods"))
    assert "RFD4-Proteina" in prose and "BindCraft 2" in prose
    assert "RFD4-Proteina" in d["scope"]["timed_region"]


def vendor_block(scale):
    """A vendor-published block in GPU-CELLS' shape, each cell `scale` times the fake measured arm."""
    _, gpu = c2p.fake_cells()
    return {"ref": "nim", "build": "Vendor build 9", "impl": "the vendor's build", "note": "theirs, not ours",
            "summary": "the vendor's published timings",
            "source": {"key": "vendor-table", "label": "Vendor table", "url": "https://example.com", "accessed":
                       "1970-01-01", "detail": "published table"},
            "cells": {g: {"s_per_design": gpu[g]["rfd4"]["arms"]["fake-arm"]["s_per_design"] * scale[g], "batch": 4,
                          "when": "1970-01-01", "provenance": f"published by the vendor, {g}"} for g in c2p.GPUS}}


def test_a_faster_vendor_published_build_replaces_our_measured_gpu_arms():
    """The GPU at its best: regenerating a row cannot bring back our slower timing of the open release."""
    tt, gpu = copy.deepcopy(c2p.fake_cells())
    gpu["published"] = {"rfd4": vendor_block(dict.fromkeys(c2p.GPUS, 0.5))}
    rows = dict((r["id"], r) for _, r in c2p.build(tt, gpu, {}))
    cells = rows["rfd4"]["cells"]
    assert all(cells[g]["ref"] == "nim" and cells[g]["provenance"] and "n" not in cells[g] for g in c2p.GPUS)
    assert rows["rfd4"]["nvidia_impl"] == "the vendor's build" and rows["rfd4"]["note"] == "theirs, not ours"
    assert all(c["ref"] == "stock" for k, c in rows["bindcraft2"]["cells"].items() if k != "p150a")
    doc = json.loads((REPO / "site/data/perf-512aa.json").read_text())
    c2p.place(doc, c2p.build(tt, gpu, {}), gpu["published"])
    assert doc["sources"]["vendor-table"]["url"] == "https://example.com"
    assert "the vendor's published timings" in doc["design"]["methods"]
    assert doc["scope"]["timed_region"].count("RFD4-Proteina's Tenstorrent cell") == 1


def test_a_slower_vendor_build_leaves_our_arms_and_a_split_verdict_is_refused():
    tt, gpu = copy.deepcopy(c2p.fake_cells())
    gpu["published"] = {"rfd4": vendor_block(dict.fromkeys(c2p.GPUS, 2.0))}
    rows = dict((r["id"], r) for _, r in c2p.build(tt, gpu, {}))
    assert all(rows["rfd4"]["cells"][g]["ref"] == "stock" for g in c2p.GPUS) and "note" not in rows["rfd4"]
    gpu["published"] = {"rfd4": vendor_block({"h200": 0.5, "b200": 2.0, "a100": 0.5})}
    with pytest.raises(SystemExit, match="one GPU protocol"):
        c2p.build(tt, gpu, {})
    gpu["published"] = {"rfd4": vendor_block(dict.fromkeys(c2p.GPUS, 0.5))}
    del gpu["published"]["rfd4"]["cells"]["b200"]["provenance"]
    with pytest.raises(SystemExit, match="provenance"):
        c2p.build(tt, gpu, {})


def test_the_published_rfd4_row_is_what_the_generator_writes():
    """The page's RFD4-Proteina prose and the generator's agree, so a regeneration changes numbers only."""
    doc = json.loads((REPO / "site/data/perf-512aa.json").read_text())
    row = next(m for m in doc["design"]["models"] if m["id"] == "rfd4")
    assert row["cells"]["h200"]["ref"] == "nim"
    assert row["cells"]["b200"]["ref"] in ("nim", "bioir")
    marker = "its GPU figures are "
    assert marker in doc["design"]["methods"]
    summary = doc["design"]["methods"].split(marker, 1)[1].split(". Figures are warm medians", 1)[0]
    assert summary and ("NIM" in summary or "bionemo-ir" in summary)
    prose = c2p.design_prose({m["id"] for m in doc["design"]["models"]}, {"rfd4": summary})
    assert {k: doc["design"][k] for k in prose} == prose
    assert doc["scope"]["timed_region"].endswith(c2p.TIMED_RFD4 + c2p.TIMED_RFD4_GPU[True])
