#!/usr/bin/env python3
"""Walk opendde-v2 above its measured ceiling, one rung at a time, on one booked chip.

Each rung is a full `tt-bio predict` at the served defaults (recycles, steps and 5 diffusion samples left to the
model) on scripts/capacity_fixture.py's tandem chain with its committed alignment, the size guard off so the rung
can run at all. A rung counts as clean only if the fold PASSes (rc 0 and a CIF with every residue) AND a fresh
device open on the same chip afterwards dispatches: opendde's 1536 freeze leaves the chip refusing opens, and a
fold that exits cleanly but kills the next job is not a size the platform can take.

The walk stops at the first rung that is not clean. A stalled fold (log silent for --stall s) or one past its
budget gets SIGINT, then SIGKILL; resetting the board is left to the caller, because on a p300 a reset takes the
pair down and only the booking knows the pair is ours. AICLK is sampled during every fold (perf/clocksample.py).

    walk.py --card 2 --checkpoint CK --out DIR [--rungs 1088,1152,...] [--dry-run]

One JSON line per rung in DIR/results.jsonl.
"""
import argparse, json, os, signal, subprocess, sys, time
from pathlib import Path

WT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(WT))
sys.path.insert(0, str(WT / "scripts"))
sys.path.insert(0, str(WT / "perf"))
import capacity_fixture  # noqa: E402
import clocksample  # noqa: E402  (the shared sampler: sysfs on BH and on a WH Galaxy alike)

RUNGS = (1088, 1152, 1216, 1280, 1344, 1408, 1472, 1536)
COLD_1024_S = 486.2   # BH cold fold at 1024 tokens, qb2 p300c @1250 MHz (state/opendde-v2 evidence)

PROBE = ("import torch, ttnn\nfrom tt_bio.main import ensure_p300_mesh_descriptor\nensure_p300_mesh_descriptor()\n"
         "d = ttnn.open_device(device_id=0)\nt = ttnn.from_torch(torch.zeros((32, 32), dtype=torch.bfloat16), "
         "layout=ttnn.TILE_LAYOUT, device=d)\nttnn.add(t, t)\nttnn.synchronize_device(d)\nttnn.close_device(d)\n"
         "print('CARD_HEALTHY', flush=True)\n")


def env_for(card):
    return dict(os.environ, TT_VISIBLE_DEVICES=str(card), TT_BIO_LEASE_CARDS=str(card),
                TT_BIO_LEASE_HOLDER="worker:opendde-v2-ceiling", TT_BIO_SIZE_LIMIT="0", PYTHONPATH=str(WT))


def stop(proc):
    for sig, wait in ((signal.SIGINT, 180), (signal.SIGKILL, 30)):
        if proc.poll() is not None:
            return
        os.killpg(proc.pid, sig)
        try:
            proc.wait(wait)
        except subprocess.TimeoutExpired:
            pass


def ca_count(out):
    cifs = sorted(Path(out).rglob("*.cif"))
    if not cifs:
        return 0
    return sum(1 for ln in cifs[0].read_text().splitlines() if ln.startswith("ATOM") and "CA" in ln.split())


def fold(n, a, work):
    fx = capacity_fixture.build(n, work / "fixtures")
    from tt_bio.cache import seq_hash
    seq = [l for l in fx["yaml"].read_text().splitlines() if "sequence:" in l][0].split("sequence:")[1].strip()
    msa = work / "msa"
    msa.mkdir(parents=True, exist_ok=True)
    (msa / f"{seq_hash(seq)}.a3m").write_text(fx["a3m"].read_text())
    out = work / f"r{n}"
    argv = [a.python, "-m", "tt_bio.main", "predict", str(fx["yaml"]), "--model", "opendde-v2",
            "--checkpoint", a.checkpoint, "--seed", "0", "--msa_dir", str(msa), "--msa_cache_only",
            "--out_dir", str(out)]
    budget = int(3 * COLD_1024_S * (n / 1024) ** 3 + 900)
    rec = {"rung": n, "residues": fx.get("residues", n), "argv": argv[3:], "budget_s": budget}
    if a.dry_run:
        return dict(rec, verdict="DRY")
    log = work / f"r{n}.log"
    t0 = time.time()
    with open(log, "w") as lf, clocksample.during(period=5.0) as clk:
        proc = subprocess.Popen(argv, stdout=lf, stderr=subprocess.STDOUT, env=env_for(a.card),
                                start_new_session=True)
        verdict = None
        while proc.poll() is None:
            time.sleep(10)
            idle = time.time() - log.stat().st_mtime
            if idle > a.stall:
                verdict = "STALL"
            elif time.time() - t0 > budget:
                verdict = "TIMEOUT"
            if verdict:
                stop(proc)
                break
    rc = proc.returncode
    tail = log.read_text(errors="replace").splitlines()[-15:]
    cas = ca_count(out) if verdict is None and rc == 0 else 0
    if verdict is None:
        verdict = "PASS" if rc == 0 and cas >= rec["residues"] else "FAIL"
    c = clk.summary().get(0, {})
    return dict(rec, verdict=verdict, rc=rc, wall_s=round(time.time() - t0, 1), ca_atoms=cas,
                aiclk_median_mhz=c.get("median"), aiclk_min_mhz=c.get("min"), aiclk_samples=c.get("n", 0),
                tail=tail)


def probe(a):
    try:
        p = subprocess.run([a.python, "-u", "-c", PROBE], env=env_for(a.card), capture_output=True, text=True,
                           timeout=300)
        return "CARD_HEALTHY" in p.stdout, (p.stdout + p.stderr)[-1500:]
    except subprocess.TimeoutExpired:
        return False, "probe timed out after 300 s"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--card", type=int, required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--rungs", default=",".join(map(str, RUNGS)))
    ap.add_argument("--stall", type=int, default=1500)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    os.environ["TT_VISIBLE_DEVICES"] = str(a.card)   # what clocksample reads; this process never opens a device
    head = subprocess.run(["git", "-C", str(WT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    for n in map(int, a.rungs.split(",")):
        rec = fold(n, a, a.out)
        rec.update(tree=head, card=a.card, t=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        if not a.dry_run:
            rec["probe_ok"], rec["probe_tail"] = probe(a)
        with open(a.out / "results.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(n, rec["verdict"], rec.get("wall_s"), rec.get("aiclk_median_mhz"), rec.get("probe_ok"), flush=True)
        if not a.dry_run and not (rec["verdict"] == "PASS" and rec["probe_ok"]):
            print("WALK STOPPED at", n, flush=True)
            return 1
    print("WALK DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
