#!/usr/bin/env python3
"""Where one iteration of the trunk tri-att SDPA goes on Blackhole, at OpenDDE v2's served shapes.

model.py splits a call into iterations x (F + tiles x c) and calibrates F from one number. This reads F directly: the
kernel is compiled with TRIATT_ZONES (values unchanged) under a profiler build, and every (batch row, q chunk)
iteration reports TA_ITER (the whole iteration), the stages TA_QK / TA_MAX / TA_SUBEXP / TA_PV, the tail TA_RSUM /
TA_RECIP / TA_NORM, and the waits TA_QWAIT / TA_KWAIT / TA_VWAIT (a wait pulled out of the stage that hid it).
TA_ITER minus the rest is hand-off time. Arms are `S:q:k[:ABL+ABL]` (q 0 = the served ladder); the same S at several
q chunks gives each stage's fixed cost and its slope per q tile row. ABL names a TT_BIO_TRIATT_ABLATE stage removed
for that arm (EXP the SFPU exponential, SUMPACK the row-sum pack): wrong output on purpose, the arm prices the stage.

    TT_BIO_TRIATT_ZONES=1 TT_METAL_DEVICE_PROFILER=1 python zones.py OUT --arms 1024:0:0,1024:64:1024,...

`--batch` rows a call per size, chosen for ~10 iterations a core: a RISC keeps 250 markers a program run and DROPS
zones past that (11 zones x 2 markers an iteration), and an iteration's stage times do not depend on how many a core
runs. Read `iters_per_core` and `n` per zone before trusting an arm. AICLK sampled in-call.
"""
import argparse, collections, csv, json, os, statistics, subprocess, sys, time
from pathlib import Path

ZONES = ("TA_ITER", "TA_QWAIT", "TA_KWAIT", "TA_QK", "TA_MAX", "TA_SUBEXP", "TA_VWAIT", "TA_PV", "TA_CORR",
         "TA_RSUM", "TA_RECIP", "TA_NORM")
ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--arms", default="1024:0:0,1024:64:1024,1024:128:1024,1024:0:0:EXP,1024:0:0:SUMPACK,"
                                   "512:0:0,512:256:512,512:0:0:EXP,512:0:0:SUMPACK,256:0:0")
ap.add_argument("--batch", default="1024=10,512=60,256=60", help="rows a call per size")
ap.add_argument("--heads", type=int, default=16)
ap.add_argument("--reps", type=int, default=3)
A = ap.parse_args()
assert os.environ.get("TT_BIO_TRIATT_ZONES"), "set TT_BIO_TRIATT_ZONES=1 and run under a profiler build"
OUT = Path(A.out); OUT.mkdir(parents=True, exist_ok=True)
LOG = open(OUT / "zones.jsonl", "a")

from tt_bio.main import ensure_p300_mesh_descriptor  # noqa: E402
ensure_p300_mesh_descriptor()
import torch  # noqa: E402
import ttnn  # noqa: E402
import tt_bio.tenstorrent as T  # noqa: E402
from tt_bio import opendde, triatt_sdpa as TS  # noqa: E402

_LCTX = T.levers(opendde.BH_NORMAL_LEVERS)
_LCTX.__enter__()
dev = T.get_device()
node = os.environ.get("TT_VISIBLE_DEVICES", "0").split(",")[0]
CLKF = OUT / "aiclk.tsv"; CLKF.touch()
_SAMPLER = subprocess.Popen([sys.executable, "-c", f"""
import os, time
f = open({str(CLKF)!r}, "a"); parent = os.getppid()
while os.getppid() == parent:
    try: v = open("/sys/class/tenstorrent/tenstorrent!{node}/tt_aiclk").read().split()[0]
    except Exception: v = "-1"
    f.write(f"{{time.monotonic()}}\\t{{v}}\\n"); f.flush(); time.sleep(0.1)
"""])


def aiclk(t0, t1):
    v = [int(m) for ts, m in (l.split("\t") for l in CLKF.read_text().splitlines())
         if t0 - 0.15 <= float(ts) <= t1 + 0.15 and int(m) > 0]
    return (min(v), statistics.median(v), max(v)) if v else None


def find_csv():
    roots = [os.environ.get("TT_METAL_PROFILER_DIR"), os.path.join(os.environ.get("TT_METAL_HOME", ""), "generated", "profiler")]
    hits = [os.path.join(d, "profile_log_device.csv") for r in roots if r and os.path.isdir(r)
            for d, _, fs in os.walk(r) if "profile_log_device.csv" in fs]
    return max(hits, key=os.path.getmtime) if hits else None


def parse(path):
    """Cycles per zone instance of the compute RISC, the chip MHz, and iterations per core."""
    with open(path) as f:
        head = f.readline()
        mhz = float(head.split("CHIP_FREQ[MHz]:")[1].split(",")[0]) if "CHIP_FREQ" in head else None
        rows = csv.reader(f)
        cols = [c.strip() for c in next(rows)]
        ix = {c: cols.index(c) for c in cols}
        t, risc, zone, typ = ix["time[cycles since reset]"], ix["RISC processor type"], ix["zone name"], ix["type"]
        cx, cy = ix["core_x"], ix["core_y"]
        open_, out, units = {}, collections.defaultdict(list), collections.Counter()
        for r in rows:
            z = r[zone].strip()
            if z not in ZONES:
                continue
            key = (r[cx].strip(), r[cy].strip(), r[risc].strip(), z)
            if r[typ].strip() == "ZONE_START":
                open_[key] = int(r[t])
            elif key in open_:
                out[z].append(int(r[t]) - open_.pop(key))
                if z == "TA_ITER":
                    units[key[:3]] += 1
    return out, mhz, units


BATCH = {int(a): int(b) for a, b in (x.split("=") for x in A.batch.split(","))}
H, D = A.heads, 32
put = lambda t: ttnn.from_torch(t, layout=ttnn.TILE_LAYOUT, device=dev, dtype=ttnn.bfloat16,  # noqa: E731
                                memory_config=ttnn.DRAM_MEMORY_CONFIG)
for arm in A.arms.split(","):
    S, qc, kc = (int(x) for x in arm.split(":")[:3])
    B = BATCH[S]
    TS._ABLATE = tuple(filter(None, "".join(arm.split(":")[3:]).split("+")))   # in the program key (defines_extra)
    torch.manual_seed(0)
    q, k, v = (put(torch.randn(B, H, S + 32, D).bfloat16()) for _ in range(3))   # head-pitched, as triatt_ln serves it
    bias = put(torch.randn(1, H, S, S).bfloat16())
    scale = D ** -0.5

    def call():
        if qc:
            return TS.sdpa(q, k, v, bias, scale, qc, kc, ckc_default=None, q_split_cap=0, rows=S)
        return T._tri_att_sdpa_at(q, k, v, bias, scale, None, rows=S)

    row = dict(arm=arm, S=S, B=B, H=H, ablate=list(TS._ABLATE))
    try:
        o = call()
        if o is None:
            row["declined"] = True
        else:
            ttnn.deallocate(o)
            row["pick"] = [qc, kc, "explicit"] if qc else T.SDPA_CHUNK_PICKS.get((S, S))
            ttnn.deallocate(call())
            ttnn.synchronize_device(dev)
            ttnn.ReadDeviceProfiler(dev)   # flush the warm-up: the log's last call is the read one
            t0 = time.monotonic()
            per = []
            for _ in range(A.reps):
                t = time.perf_counter()
                ttnn.deallocate(call())
                ttnn.synchronize_device(dev)
                per.append(time.perf_counter() - t)
                ttnn.ReadDeviceProfiler(dev)
            row.update(ms=round(1e3 * statistics.median(per), 3), aiclk=aiclk(t0, time.monotonic()))
            path = find_csv()
            if path:
                per_z, mhz, units = parse(path)
                row.update(mhz=mhz, cores=len(units), iters_per_core=dict(collections.Counter(units.values())),
                           zones={z: dict(n=len(c), med=statistics.median(c), p10=sorted(c)[len(c) // 10],
                                          p90=sorted(c)[9 * len(c) // 10], sum=sum(c))
                                  for z, c in per_z.items()})
                os.replace(path, OUT / f"profile_{arm.replace(':', '_')}.csv")
            else:
                row["no_csv"] = True
    except Exception as e:   # one arm's failure must not hide the others
        row["error"] = repr(e)[:400]
    s = json.dumps(row); LOG.write(s + "\n"); LOG.flush(); print(s, flush=True)
    for t_ in (q, k, v, bias):
        ttnn.deallocate(t_)
_SAMPLER.terminate()
