# pair_transpose_add reader shuffle share (QR) arms vs QR 8 and
# vs pair_transpose + add_. Every arm must be torch.equal to both. Interleaved rounds, median of 7 calls a round,
# AICLK sampled during the calls. usage: tadd_ab.py OUT.jsonl S:C ...  (env: TT_VISIBLE_DEVICES, p300 mesh set)
import json, sys, time
from pathlib import Path
W = Path(__file__).resolve().parents[3]; sys.path[:0] = [str(W), str(W / "perf"), str(W / "perf/mol1_triattn")]
out, cells = Path(sys.argv[1]), [tuple(map(int, c.split(":"))) for c in sys.argv[2:]]
import torch, ttnn
import clocksample
import tt_bio.tenstorrent as T
from tt_bio import pair_transpose as PT, pair_transpose_add as PTA
dev = T.get_device()
ARMS = [8, 12, 16, 20]
put = lambda h: ttnn.from_torch(h, layout=ttnn.TILE_LAYOUT, device=dev, dtype=ttnn.bfloat16,
                                memory_config=ttnn.DRAM_MEMORY_CONFIG)


def arm(qr):
    PTA.QR = qr


for S, C in cells:
    torch.manual_seed(S + C)
    z_host = torch.randn(1, S, S, C).bfloat16()
    u_host = (torch.randn(S, S, C) * 0.05).bfloat16()
    ud = put(u_host)
    za = put(z_host)
    t = PT.pair_transpose(ud); ttnn.add_(za, ttnn.reshape(t, (1, S, S, C))); ttnn.deallocate(t)
    ref2 = ttnn.to_torch(za); ttnn.deallocate(za)
    rec = {"S": S, "C": C, "arms": {}}
    outs = {}
    for qr in ARMS:
        arm(qr)
        zb = put(z_host)
        try:
            PTA.transpose_add(ud, zb)
        except RuntimeError as exc:
            rec["arms"][f"q{qr}"] = {"err": str(exc)[:200]}
            ttnn.deallocate(zb)
            continue
        outs[qr] = ttnn.to_torch(zb); ttnn.deallocate(zb)
    base = outs[8]
    rec["today_eq_transpose_add_"] = bool(torch.equal(base, ref2))
    for k, v in outs.items():
        rec["arms"][f"q{k}"] = {"equal_today": bool(torch.equal(v, base)), "equal_ref2": bool(torch.equal(v, ref2)),
                                          "ndiff": int((v != base).sum()), "ms": [], "aiclk": []}
    zt = put(z_host)
    for rnd in range(3):
        order = list(outs) if rnd % 2 == 0 else list(outs)[::-1]
        for k in order:
            arm(k)
            PTA.transpose_add(ud, zt)
            ts = []
            with clocksample.during(period=0.25) as clk:
                for _ in range(7):
                    ttnn.synchronize_device(dev)
                    t0 = time.perf_counter()
                    PTA.transpose_add(ud, zt)
                    ttnn.synchronize_device(dev)
                    ts.append(time.perf_counter() - t0)
            a = rec["arms"][f"q{k}"]
            a["ms"].append(round(sorted(ts)[3] * 1e3, 3)); a["aiclk"].append(clk.summary())
    ttnn.deallocate(zt); ttnn.deallocate(ud)
    PTA._CACHE.clear()
    arm(None)
    P = S * S * C * 2
    for a in rec["arms"].values():
        if a.get("ms"):
            m = sorted(a["ms"])[1]; a["ms_med"] = m; a["GBps_3P"] = round(3 * P / m / 1e6, 1)
    print(json.dumps(rec), flush=True)
    with out.open("a") as f:
        f.write(json.dumps(rec) + "\n")
T.cleanup()
