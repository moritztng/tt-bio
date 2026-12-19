"""Resume point for one lend-pool grade cell: what is already banked, what this attempt must still measure.

`write_cif` publishes with `os.link` and never overwrites an existing design (a deliberate guard against a racing
writer), so re-running a seed whose CIF is already on disk raises `FileExistsError` and kills the cell. A cell that a
JapanFold recall SIGINTs mid-way therefore cannot simply be re-run from its own `--seed`: it dies on its own output.

This prints `<seed> <batches>` for the attempt to use. `run.py` measures `seed + 10 + i`, so skipping the `k` seeds
that are already complete means starting at `seed + k` with `batches - k` left. Seed dirs at or past the resume point
are removed, so the attempt only ever writes into clean directories; banked seeds are never touched or re-measured.

    python3 cell_resume.py OUT SEED BATCHES BATCH   ->  "1003 5"   (0 batches left means the cell is done)
"""
import json
import pathlib
import shutil
import sys


def resume(out: pathlib.Path, seed: int, batches: int, batch: int) -> tuple[int, int]:
    b = out / f"b{batch}"
    logged = set()
    rf = out / "runs.jsonl"
    if rf.exists():
        for line in rf.read_text(errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except ValueError:  # a line half written when the cell was killed
                continue
            if rec.get("kind") == "warm" and rec.get("phase") == "measure" and rec.get("designs") == batch:
                # A discarded batch (contention, clock, chunked DRAM) is not data: the next attempt redoes that seed.
                if not rec.get("discard"):
                    logged.add(int(rec["seed"]))

    # A seed counts as banked only with both halves on disk: every CIF of the batch, and the timing record.
    k = 0
    while k < batches:
        s = seed + 10 + k
        d = b / f"measure-s{s}"
        if not (s in logged and d.is_dir() and len(list(d.glob("*.cif"))) == batch):
            break
        k += 1

    for s in range(seed + 10 + k, seed + 10 + batches):
        shutil.rmtree(b / f"measure-s{s}", ignore_errors=True)
    # run.py compiles at width 1 AND at the measured width, both on the bare seed, so the compile output of a killed
    # attempt sits under every b*/ it touched, not just b{batch}: clear them all or the retry dies on b1's leftover.
    for d in out.glob(f"b*/compile-s{seed + k}"):
        shutil.rmtree(d, ignore_errors=True)
    return seed + k, batches - k


if __name__ == "__main__":
    out, seed, batches, batch = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    print("%d %d" % resume(pathlib.Path(out), seed, batches, batch))
