#!/usr/bin/env python3
"""Fold each model AT its published ceiling, with the alignment depth the ceiling was walked at.

The size ladder and the capacity gate fold single-sequence and stop at 1536 tokens, so nothing
checked that the number `tt_bio/size_limits.py` publishes still folds. Boltz-2 published 1920 on
Wormhole while 0.48.0 ran out of device memory there with an 8,192-row alignment, and the first
to find out would have been a user. A served worker also folds more than once: a fix that got the
first 1920 fold through still failed the second one in the same process.

So one leg is: read the ceiling row for this card, build a synthetic alignment of the row's
`msa_rows`, and fold twice in one process (cold, then warm), in normal mode and under --fast.
Both folds of both modes must produce a structure. Nothing here is timed or compared; the walls
and the clock are printed because they are free.

    python scripts/ceiling_gate.py --model boltz2 --out /tmp/ceil
    python scripts/ceiling_gate.py --list          # the legs this card has

The fixture is CDK2 (examples/prot300.yaml) tandem-repeated to the ceiling, and every alignment
row is that query with point mutations: the cost of a fold is set by the alignment's shape, not
by what is in it.
"""
import argparse, json, random, signal, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tt_bio import size_limits  # noqa: E402

HARNESS = ROOT / "perf" / "of3_4xpd" / "xmodel_ab.py"
#: The models the fold harness drives. A ceiling row for any other model is reported as a gap.
HARNESS_MODELS = ("boltz2", "esmfold2", "protenix-v2", "mol1", "opendde", "openfold3")
#: Ceilings the release gate does not fold yet, each with its reason: a leg that is red on every
#: commit gates nothing, and a leg nobody has seen pass would stop a release on its first run.
#: Remove a model once its leg has passed by hand (--model) on the card that publishes the row.
HELD = {"protenix-v2": "2048 x 16,384 fails its warm fold on Wormhole (spd-b2ceil, 11-29)",
        "esmfold2": "1664 x 16,384 runs out of DRAM in the MSA encoder's outer product on Wormhole, "
                    "two minutes into the cold fold (spd-ship, 11-29)",
        **dict.fromkeys(("opendde", "openfold3"), "first run by hand is owed")}
MODES = ("normal", "fast")
STEM = "ceiling"
#: Seconds a stopped fold gets to release its card before it is killed.
STOP_GRACE_S = 20


def legs(arch: str) -> tuple[list, list]:
    """(runnable, gaps): (model, mode, residues, msa_rows) per ceiling row walked with an alignment."""
    run, gaps = [], []
    for model, rows in size_limits.CEILINGS.items():
        row = rows.get(arch)
        if row is None or row.residues is None or not row.msa_rows:
            continue
        for mode in MODES:
            c = row.fast if mode == "fast" and row.fast else row
            leg = (model, mode, c.residues, c.msa_rows or row.msa_rows)
            (run if model in HARNESS_MODELS else gaps).append(leg)
    return run, gaps


def roster() -> list[str]:
    """The models the release gate folds at their ceiling: one leg a model, run on every card type."""
    return sorted({leg[0] for arch in ("wormhole_b0", "blackhole") for leg in legs(arch)[0]} - set(HELD))


def write_fixture(out: Path, residues: int, depth: int) -> None:
    """`ceiling_<residues>.yaml` + `.a3m` in `out`: the query and depth-1 point-mutated copies."""
    head, tail = (ROOT / "examples" / "prot300.yaml").read_text().split("sequence: ", 1)
    base = tail.split()[0]
    seq = (base * -(-residues // len(base)))[:residues]
    rng, aa = random.Random(101), "ACDEFGHIKLMNPQRSTVWY"
    rows = [">101\n" + seq]
    for i in range(depth - 1):
        s = list(seq)
        for _ in range(residues // 12):
            s[rng.randrange(residues)] = aa[rng.randrange(20)]
        rows.append(f">hit{i}\n{''.join(s)}")
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{STEM}_{residues}.a3m").write_text("\n".join(rows) + "\n")
    (out / f"{STEM}_{residues}.yaml").write_text(head + "sequence: " + seq + "\n")


def verdict(result: Path) -> tuple[bool, str]:
    """A leg passes when the cold fold and the warm fold both left a structure behind."""
    try:
        res = json.loads(result.read_text())
    except (OSError, ValueError):
        return False, "no result: the cold fold did not finish"
    folds = [res[k] for k in ("cold",) if k in res] + res.get("folds", [])
    if len(folds) < 2:
        return False, f"{len(folds)} of 2 folds finished"
    if not all(f.get("cif_sha256") for f in folds[:2]):
        return False, "a fold finished without writing a structure"
    cold, warm = folds[:2]
    return True, (f"cold {cold['fold_s']:.1f} s, warm {warm['fold_s']:.1f} s, "
                  f"AICLK median {cold['aiclk'].get('median')} / {warm['aiclk'].get('median')} MHz")


def run_leg(model: str, mode: str, residues: int, depth: int, out: Path, timeout: int) -> tuple[bool, str]:
    fix = out / "fixtures"
    if not (fix / f"{STEM}_{residues}.a3m").exists():
        write_fixture(fix, residues, depth)
    leg_out = out / f"{model}-{mode}"
    result = leg_out / "result.json"
    result.unlink(missing_ok=True)      # never score an earlier run's folds
    leg_out.mkdir(parents=True, exist_ok=True)
    argv = [sys.executable, str(HARNESS), "--model", model, "--tree", str(ROOT), "--size", str(residues),
            "--target", STEM, "--fixtures", str(fix), "--repeat", "1", "--label", f"{model}-{mode}",
            "--out", str(result)] + (["--fast"] if mode == "fast" else [])
    with open(leg_out / "harness.log", "w") as log:
        proc = subprocess.Popen(argv, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        try:
            rc = proc.wait(timeout=timeout)
        except BaseException as stop:      # a timeout, SIGINT or SIGTERM: stop the fold, do not retry
            proc.send_signal(signal.SIGINT)
            try:
                proc.wait(timeout=STOP_GRACE_S)
            except subprocess.TimeoutExpired:
                proc.kill()
            if not isinstance(stop, subprocess.TimeoutExpired):
                raise
            return False, f"no answer in {timeout} s"
    ok, why = verdict(result)
    return (ok and rc == 0), why if ok or rc == 0 else f"{why} (rc {rc}, see {leg_out / 'harness.log'})"


def _stop(signum, frame):
    """SIGTERM stops the leg the way SIGINT does: the fold is told, given STOP_GRACE_S, and not retried."""
    raise KeyboardInterrupt


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", action="append", help="repeatable, default every model with a row")
    ap.add_argument("--mode", action="append", choices=MODES, help="default both")
    ap.add_argument("--arch", default=None, help="default: the card in this host")
    ap.add_argument("--out", type=Path, help="work directory: fixtures, logs, result.json per leg")
    ap.add_argument("--timeout", type=int, default=7200, help="seconds per leg (two folds)")
    ap.add_argument("--list", action="store_true", help="print the legs and exit")
    a = ap.parse_args()
    arch = a.arch or size_limits.current_arch()
    if arch is None:
        ap.error("no card found; pass --arch to list a card's legs")
    run, gaps = legs(arch)
    keep = lambda l: (not a.model or l[0] in a.model) and (not a.mode or l[1] in a.mode)
    run, gaps = [l for l in run if keep(l)], [l for l in gaps if keep(l)]
    for model, mode, n, d in gaps:
        print(f"GAP  {model} {mode}: {n} x {d:,} rows is published and the harness cannot fold it")
    if a.list:
        for model, mode, n, d in run:
            print(f"{model} {mode}: {n} x {d:,} rows")
        return 0
    if not a.out:
        ap.error("--out is required to run")
    signal.signal(signal.SIGTERM, _stop)
    if not run:
        print(f"nothing to fold: no such ceiling was walked with an alignment on {arch}")
    failed = 0
    for model, mode, n, d in run:
        ok, why = run_leg(model, mode, n, d, a.out, a.timeout)
        print(f"{'PASS' if ok else 'FAIL'} {model} {mode} on {arch}: {n} x {d:,} rows, {why}", flush=True)
        failed += not ok
    return 1 if failed else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
