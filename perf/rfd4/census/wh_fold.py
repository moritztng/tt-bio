"""Fold the Wormhole pool cells of the whole-design split into one JSON per size.

    python perf/rfd4/census/wh_fold.py <raw dir with hs<S>/, b<B>[l<W>]-<S>/> <out dir> [wh|bh] [host text]

Blackhole's stage_a.sh writes host_split-<S>/ and batch-<S>/: link them into a raw dir under the names above.

b1 comes from host_split.py (median of the warm designs), the batch cells from fair/run.py (median
of the warm batches). A cell with no warm line is recorded as such, never filled in.
"""
import json
import statistics as st
import sys
from pathlib import Path

raw, out = Path(sys.argv[1]), Path(sys.argv[2])
tag = sys.argv[3] if len(sys.argv) > 3 else "wh"
host = sys.argv[4] if len(sys.argv) > 4 else "172.16.102.108 (lent Galaxy chip, loaded host)"
B1 = ["wall_s", "design_s", "device_s", "prep_s", "glue_s", "glue_cond_s", "glue_heads_s", "glue_pair_s",
      "sampler_s", "decode_s", "write_s", "featurize_s", "host_s"]


def lines(p):
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def med(rows, k):
    return round(st.median(r[k] for r in rows), 3)


for size in sorted({int(d.name.rsplit('-', 1)[-1].lstrip('hs')) for d in raw.iterdir() if d.name[0] in 'hb'}):
    doc = {"arch": {"wh": "wormhole", "bh": "blackhole"}[tag], "host": host, "tree": "7b891f9817",
           "size": size, "recipe": "thinking_medium", "steps": 60}
    rows = lines(raw / f"hs{size}" / "split.jsonl")
    warm = [r for r in rows if r["kind"] == "warm"]
    if warm:
        b1 = {k: med(warm, k) for k in B1}
        b1["trunk_call_share"] = round(b1["device_s"] / b1["wall_s"], 4)
        b1["host_share"] = round(1 - b1["trunk_call_share"], 4)
        b1.update(n=len(warm), compile_wall_s=rows[0]["wall_s"], card=warm[0]["card"],
                  aiclk_mhz=sorted({r["aiclk_mhz"] for r in warm}),
                  aiclk_min_mhz=min(r["aiclk"]["0"]["min"] for r in warm),
                  load1=[r["load1"] for r in warm], nproc=warm[0]["nproc"])
        doc["b1"] = b1
    for cell in sorted(d.name for d in raw.glob(f"b*-{size}")):
        rows = lines(raw / cell / "runs.jsonl")
        if not rows:
            continue
        load = [r for r in rows if r.get("phase") == "load"]
        m = [r for r in rows if r.get("phase") == "measure"]
        c = {"load_s": load[0]["wall_s"] if load else None, "card": rows[0].get("card"),
             "compile_wall_s": [r["wall_s"] for r in rows if r.get("phase") == "compile"], "warm_batches": len(m)}
        if m:
            n = m[0]["designs"]
            c.update(batch=m[0]["batch"], lane_width=m[0]["lane_width"], width_achieved=m[0]["width_achieved"],
                     batch_wall_s=med(m, "wall_s"), s_per_design=round(med(m, "wall_s") / n, 3),
                     design_s=med(m, "design_s"), featurize_s=med(m, "featurize_s"), write_s=med(m, "write_s"),
                     trunk_passes_counted=sorted({r["trunk_passes_counted"] for r in m}),
                     trunk_blocks_counted=sorted({r["trunk_blocks_counted"] for r in m}),
                     aiclk_mhz=sorted({r["aiclk_mhz"] for r in m}), aiclk_min_mhz=min(r["aiclk_min_mhz"] for r in m),
                     host_load_per_core=med(m, "host_load_per_core_median"))
            if "b1" in doc:
                c["gain_vs_b1"] = round(doc["b1"]["wall_s"] / c["s_per_design"], 3)
        else:
            c["result"] = "no warm batch before the wall cap"
        doc[cell.rsplit("-", 1)[0]] = c
    (out / f"{tag}-split-{size}.json").write_text(json.dumps(doc, indent=1) + "\n")
    print(size, {k: (v.get("wall_s") or v.get("s_per_design") or v.get("result")) for k, v in doc.items() if k[0] == "b"})
