#!/usr/bin/env python3
"""Module A/B of the trunk tri-att SDPA at OpenDDE v2's served shapes, arms in one process on one chip.

Each arm is `name` or `name=ATTR:VALUE[+ATTR:VALUE]`: attributes set on tt_bio.triatt_sdpa for that arm (a lever's
module switch; the bare name is the tree as shipped). The call is the served one: head-pitched [S, 16, S+32, 32] bf16
q, k, v and a [1, 16, S, S] bias under OpenDDE v2 BH normal, through `_tri_att_sdpa_at(rows=S)`.
Timing: --reps calls back to back, one synchronize, ms a call = total / reps; arms run ABBA per round and the row
reports the median and min over rounds, AICLK sampled in-call (min, median, max).
Numerics: every arm's output against the first arm (torch.equal, else rel_rms and max abs), and against a float64
softmax((q k^T + bias) * scale) v on --ref-rows batch rows (rel_rms).

    python ab.py OUT --sizes 256,512,1024 --arms base,hoist=_HOIST:1
"""
import argparse, faulthandler, json, os, statistics, subprocess, sys, time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--sizes", default="256,512,1024")
ap.add_argument("--arms", default="base")
ap.add_argument("--heads", type=int, default=16)
ap.add_argument("--rounds", type=int, default=6)
ap.add_argument("--target-s", type=float, default=1.0, help="seconds of calls a timed block")
ap.add_argument("--ref-rows", type=int, default=8)
ap.add_argument("--hang-s", type=float, default=0, help="exit 1 with a traceback when one arm's warm-up or one "
                "timed block takes longer (a hung kernel never returns to Python; faulthandler's watchdog needs no GIL)")
ap.add_argument("--after-hang", help="the log of a run that hung: drop the arm its last '# warm' / '# time' line names "
                "and every arm that carries all of that arm's switches, and start at the size it hung at")
A = ap.parse_args()
OUT = Path(A.out); OUT.mkdir(parents=True, exist_ok=True)
LOG = open(OUT / "ab.jsonl", "a")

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


def aiclk(spans):
    rows = [(float(ts), int(m)) for ts, m in (l.split("\t") for l in CLKF.read_text().splitlines())]
    v = [m for ts, m in rows if m > 0 and any(a - 0.15 <= ts <= b + 0.15 for a, b in spans)]
    return (min(v), statistics.median(v), max(v)) if v else None


def conv(x):
    try:
        return int(x)
    except ValueError:
        return {"True": True, "False": False, "None": None}.get(x, x)


ARMS = []
for spec in A.arms.split(","):
    name, _, sets = spec.partition("=")
    ARMS.append((name, [(a, conv(b)) for a, b in (kv.split(":", 1) for kv in sets.split("+") if kv)]))
DEFAULTS = {a: getattr(TS, a) for _, sets in ARMS for a, _ in sets}   # a typo in ATTR raises here, before any device work
# a tuple-valued switch (_ABLATE, an instrument arm: wrong values on purpose) takes NAME or NAME/NAME
ARMS = [(n, [(a, tuple(str(b).split("/")) if isinstance(DEFAULTS[a], tuple) else b) for a, b in sets]) for n, sets in ARMS]
SIZES = [int(x) for x in A.sizes.split(",")]
if A.after_hang:   # one hung lever must not cost the other arms their read
    import re
    marks = [m for m in (re.match(r"# (?:warm|time) S=(\d+) arm=(\S+)", ln) for ln in open(A.after_hang)) if m]
    if marks:
        hung_s, hung = int(marks[-1].group(1)), marks[-1].group(2)
        hung_sets = {kv for n, sets in ARMS if n == hung for kv in sets}
        ARMS = [(n, sets) for n, sets in ARMS if not set(sets) >= hung_sets] if hung_sets else ARMS[:1]
        SIZES = SIZES[SIZES.index(hung_s):] if hung_s in SIZES else SIZES
        print(f"# after-hang: {hung} hung at S={hung_s}; arms {[n for n, _ in ARMS]} sizes {SIZES}", flush=True)


def arm_on(sets):
    for a, d in DEFAULTS.items():
        setattr(TS, a, d)
    for a, b in sets:
        setattr(TS, a, b)


H, D = A.heads, 32
put = lambda t: ttnn.from_torch(t, layout=ttnn.TILE_LAYOUT, device=dev, dtype=ttnn.bfloat16,  # noqa: E731
                                memory_config=ttnn.DRAM_MEMORY_CONFIG)
for S in SIZES:
    torch.manual_seed(S)
    qh, kh, vh = (torch.randn(S, H, S + 32, D).bfloat16() for _ in range(3))
    bh = (2.0 * torch.randn(1, H, S, S)).bfloat16()
    q, k, v, bias = put(qh), put(kh), put(vh), put(bh)
    scale = D ** -0.5
    rows = torch.linspace(0, S - 1, A.ref_rows).long()
    s64 = (qh[rows, :, :S].double() @ kh[rows, :, :S].double().transpose(-1, -2) + bh.double()) * scale
    ref = torch.softmax(s64, -1) @ vh[rows, :, :S].double()
    del s64

    def call():
        o = T._tri_att_sdpa_at(q, k, v, bias, scale, None, rows=S)
        assert o is not None, "tri-att SDPA declined the served shape"
        return o

    outs, reps, first = {}, {}, None
    for name, sets in ARMS:   # warm-up, numerics, reps
        arm_on(sets)
        print(f"# warm S={S} arm={name}", flush=True)
        if A.hang_s:
            faulthandler.dump_traceback_later(A.hang_s, exit=True)
        o = call()
        got = ttnn.to_torch(o)[:, :, :S].float()
        ttnn.deallocate(o)
        t = time.perf_counter()
        for _ in range(3):
            ttnn.deallocate(call())
        ttnn.synchronize_device(dev)
        reps[name] = max(3, int(A.target_s / ((time.perf_counter() - t) / 3)))
        if A.hang_s:
            faulthandler.cancel_dump_traceback_later()
        first = got if first is None else first
        d = (got.double() - first.double())
        outs[name] = dict(pick=T.SDPA_CHUNK_PICKS.get((S, S)), equal_vs_first=bool(torch.equal(got, first)),
                          rel_rms_vs_first=float(d.pow(2).mean().sqrt() / first.double().pow(2).mean().sqrt()),
                          max_abs_vs_first=float(d.abs().max()), finite=bool(torch.isfinite(got).all()),
                          rel_rms_vs_f64=float((got[rows].double() - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()))
        if got is not first:
            del got
    per = {name: [] for name, _ in ARMS}
    spans = {name: [] for name, _ in ARMS}
    for r in range(A.rounds):
        for name, sets in (ARMS if r % 2 == 0 else ARMS[::-1]):   # ABBA
            arm_on(sets)
            if A.hang_s:
                print(f"# time S={S} arm={name} r={r}", flush=True)
                faulthandler.dump_traceback_later(A.hang_s, exit=True)
            ttnn.deallocate(call())
            ttnn.synchronize_device(dev)
            t0, t = time.monotonic(), time.perf_counter()
            for _ in range(reps[name]):
                ttnn.deallocate(call())
            ttnn.synchronize_device(dev)
            if A.hang_s:
                faulthandler.cancel_dump_traceback_later()
            per[name].append((time.perf_counter() - t) / reps[name])
            spans[name].append((t0, time.monotonic()))
    base = statistics.median(per[ARMS[0][0]])
    for name, sets in ARMS:
        row = dict(S=S, H=H, arm=name, sets=sets, reps=reps[name], rounds=A.rounds,
                   ms=round(1e3 * statistics.median(per[name]), 4), ms_min=round(1e3 * min(per[name]), 4),
                   vs_first=round(statistics.median(per[name]) / base, 4), aiclk=aiclk(spans[name]),
                   loadavg=os.getloadavg()[0], **outs[name])
        s = json.dumps(row); LOG.write(s + "\n"); LOG.flush(); print(s, flush=True)
    arm_on([])
    for t_ in (q, k, v, bias):
        ttnn.deallocate(t_)
    del qh, kh, vh, bh, ref, first
_SAMPLER.terminate()
