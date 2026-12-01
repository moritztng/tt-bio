#!/usr/bin/env python3
"""Put NVIDIA's published RFD4-Proteina NIM timings into GPU-CELLS.json as the row's vendor-published cells.

    python3 perf/pnr/nim_cells.py --released 2026-11-20 --checked 2026-11-29 [--out .../GPU-CELLS.json]

The numbers come from state/rfn/denominator/rebase.json (written by rebase.py from NVIDIA's table,
state/rfn/nim_table.json); nothing here is typed by hand except the two dates: when NVIDIA released the build
and the day somebody last checked that no newer build exists. perf/pnr/cells_to_page.py then shows these cells
on the page wherever they beat our own measured arms, so to re-base the row after a new NIM:

    python3 ~/.coworker/state/rfn/denominator/build_table.py && python3 ~/.coworker/state/rfn/denominator/rebase.py
    python3 perf/pnr/nim_cells.py --released <date> --checked <today>
    python3 perf/pnr/cells_to_page.py --gate ~/gates/rel-<sha> --rows rfd4 --write
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

STATE = Path.home() / ".coworker" / "state"
CARDS = {"b200": "NVIDIA B200", "h200": "NVIDIA H200", "a100": "NVIDIA A100-SXM4-80GB"}
OPEN_COMMIT, OPEN_UNTIL = "2db07bb4", "2026-11-29"   # the open-release timings this row showed before


def published(rebase: dict, table: dict, released: str, checked: str) -> dict:
    (key, site), = ((k, v) for k, v in rebase.items() if k.startswith("site_"))
    tokens = int(key.split("_")[1])
    version = re.search(r"NIM (\d+(?:\.\d+)+)", table["what"]).group(1)
    build, proto = f"RFD4-Proteina NIM {version}", table["protocol"]
    ours = round(proto["trunk_passes"] / rebase["pass_norm"])
    cells = {}
    meas_b200 = site.get("b200_measured_256_packed")
    use_meas_b200 = bool(meas_b200 and meas_b200["s_per_design"] < site["b200"]["per_design_b4_s"])
    for g, card in CARDS.items():
        rows = {r["batch"]: r["bioir_s"] for r in table["cards"][card] if r["tokens"] == tokens}
        batch = max(rows)
        c = site[g]
        assert abs(c[f"b{batch}_s"] - rows[batch]) < 1e-9, (g, c, rows)   # rebase.json and the table agree
        if g == "b200" and use_meas_b200:
            v = meas_b200["versions"]
            cells[g] = {
                "s_per_design": meas_b200["s_per_design"],
                "batch": meas_b200["batch"],
                "when": meas_b200["when"],
                "ref": "bioir",
                "provenance": (
                    f"Our measurement of upstream bionemo-ir=={v['bionemo_ir']} (the {build} backend), "
                    f"{meas_b200['tokens']}-token bucket (conservative upper bound for {tokens}), "
                    f"batch {meas_b200['batch']}, {ours} trunk passes, SM {int(round(meas_b200['sm_mhz_med']))} MHz, "
                    f"{card} ({meas_b200['s_per_design']:.4f} s/design)"
                ),
            }
        else:
            cells[g] = {"s_per_design": c[f"per_design_b{batch}_s"], "batch": batch, "when": table["measured_by_nvidia_on"],
                        "provenance": f"NVIDIA's published timing, not ours: {build}, bioir backend, {tokens}-token "
                                      f"bucket, {rows[batch]:g} s for a batch of {batch}, {card}"}
    if use_meas_b200:
        v = meas_b200["versions"]
        summary = (f"our B200 measurement of bionemo-ir=={v['bionemo_ir']} at {meas_b200['tokens']} tokens "
                   f"(batch {meas_b200['batch']}, conservative upper bound for {tokens}) and NVIDIA's published "
                   f"NIM {version} batch-4 timings on H200 and A100")
        impl = (f"NVIDIA's {build} bioir backend: on B200, our own measurement of upstream bionemo-ir=={v['bionemo_ir']} "
                f"(rfd4-proteina=={v['rfd4_proteina']}, torch {v['torch']}, CUDA {v['cuda']}) at the "
                f"{meas_b200['tokens']}-token bucket and batch {meas_b200['batch']} ({ours} trunk passes, model forward "
                f"alone), used as a conservative upper bound for {tokens} tokens; on H200 and A100, NVIDIA's published "
                f"NIM {version} table at {tokens} tokens and batch 4 ({proto['trunk_passes']} trunk passes, model alone). "
                f"Until {OPEN_UNTIL} this row showed our own timings of the open release at commit {OPEN_COMMIT}, which "
                f"bioir beats.")
        note = (f"B200 is our own measurement of bionemo-ir=={v['bionemo_ir']} at {meas_b200['tokens']} tokens, "
                f"batch {meas_b200['batch']} ({ours} passes, conservative upper bound for {tokens} tokens). "
                f"H200 and A100 are NVIDIA's published NIM {version} timings at batch 4.")
    else:
        batch, = {c["batch"] for c in cells.values()}
        summary = f"NVIDIA's published NIM {version} timings at batch {batch}"
        impl = (f"NVIDIA's {build} on its default bioir backend, from NVIDIA's published performance table at the "
                f"{tokens}-token bucket and batch {batch}, the largest batch NVIDIA publishes. These GPU figures are "
                f"NVIDIA's measurements on a synthetic backbone, timing the model alone, and its default recipe runs "
                f"{proto['trunk_passes']} trunk passes to the {ours} of the open release that Tenstorrent runs. Until "
                f"{OPEN_UNTIL} this row showed our own timings of the open release at commit {OPEN_COMMIT}, which "
                f"the NIM beats.")
        note = (f"GPU figures are NVIDIA's published NIM {version} timings at batch {batch}, not our measurements. "
                "A full GPU may run a larger batch faster; NVIDIA publishes none.")
    return {
        "ref": "nim", "build": build, "released": released, "checked_newest": checked,
        "table_sha256": table["source_sha256"],
        "summary": summary,
        "impl": impl,
        "note": note,
        "source": {"key": "nvidia-nim-rfd4", "label": f"NVIDIA, {build} performance benchmarks",
                   "url": table["source_url"].removesuffix(".md"), "accessed": table["fetched_at"][:10],
                   "detail": "The published table the RFD4-Proteina H200 and A100 GPU cells are taken from, measured by NVIDIA on "
                             f"{table['measured_by_nvidia_on']} (B200 measured directly on upstream bionemo-ir=={meas_b200['versions']['bionemo_ir']} on {meas_b200['when']})."
                             if use_meas_b200 else
                             "The published table the RFD4-Proteina GPU cells are taken from, measured by NVIDIA on "
                             f"{table['measured_by_nvidia_on']}."},
        "cells": cells,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--released", required=True, help="date NVIDIA released this NIM build")
    ap.add_argument("--checked", required=True, help="date this build was last confirmed to be NVIDIA's newest")
    ap.add_argument("--rebase", type=Path, default=STATE / "rfn/denominator/rebase.json")
    ap.add_argument("--table", type=Path, default=STATE / "rfn/nim_table.json")
    ap.add_argument("--out", type=Path, default=STATE / "pnr/GPU-CELLS.json")
    a = ap.parse_args()
    doc = json.loads(a.out.read_text())
    pub = published(json.loads(a.rebase.read_text()), json.loads(a.table.read_text()), a.released, a.checked)
    doc.setdefault("published", {})["rfd4"] = pub
    a.out.write_text(json.dumps(doc, indent=1) + "\n")
    print(json.dumps({g: (c["s_per_design"], c["batch"]) for g, c in pub["cells"].items()}), pub["build"])


if __name__ == "__main__":
    main()
