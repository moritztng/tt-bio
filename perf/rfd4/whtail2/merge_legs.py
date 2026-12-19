"""Fold one-batch ABBA cells (<dir>/<leg>/s<seed>/) into the leg layout perf/rfd4/whfuse/grade_ab.py reads.

usage: python perf/rfd4/whtail2/merge_legs.py --src state/rfn/whtail2/abz --dst state/rfn/whtail2/abz_legs
Each leg gets b4/measure-s* (symlinks to the cells), runs.jsonl (every cell's lines in seed order) and chip (the
chips the cells ran on, comma-joined). A cell without its `done` marker is skipped and named.
"""
import argparse, pathlib, shutil

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True, type=pathlib.Path)
ap.add_argument("--dst", required=True, type=pathlib.Path)
a = ap.parse_args()

for leg in sorted(p for p in a.src.iterdir() if p.is_dir()):
    out = a.dst / leg.name
    shutil.rmtree(out, ignore_errors=True)
    (out / "b4").mkdir(parents=True)
    runs, chips = [], []
    for cell in sorted(leg.glob("s*"), key=lambda p: int(p.name[1:])):
        if not (cell / "done").exists():
            print(f"skip {leg.name}/{cell.name}: not done")
            continue
        runs.append((cell / "runs.jsonl").read_text())
        chips.append((cell / "chip").read_text().strip())
        for m in (cell / "b4").glob("measure-s*"):
            (out / "b4" / m.name).symlink_to(m.resolve())
    (out / "runs.jsonl").write_text("".join(runs))
    (out / "chip").write_text(",".join(dict.fromkeys(chips)))
    (out / "done").touch()
    print(f"{leg.name}: {len(runs)} cells, chips {','.join(dict.fromkeys(chips))}")
