#!/usr/bin/env python3
"""Summarise census_main64.py JSON: stage split, top trunk ops, non-trunk ops, all-stage ops."""
import argparse
import json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("json")
    ap.add_argument("--top", type=int, default=30)
    a = ap.parse_args()
    d = json.load(open(a.json))
    B = d["B"]
    print(f"git={d['git']} chip={d['visible']} B={B} S={d['tokens']} atoms={d['atoms']} cold={d.get('cold_s')}s warm={d.get('warm_s')}s")
    if "plain" in d:
        p = d["plain"]
        print(f"plain: {p['s_per_fold']:.4f} s/fold walls={p['walls_s']} | {p['clock_line']} | load={p['loadavg']}")
    if "phases" in d:
        ph = d["phases"]
        st = {k.split(":")[-1]: v for k, v in ph["stages"].items()}
        wall = ph["wall_s"]
        g = lambda k: st.get(k, {}).get("s", 0.0)
        trunk, diff, conf = g("TrunkModule.forward"), g("AtomDiffusion.sample"), g("ConfidenceModule.forward")
        msa, pf = g("MSAModule.forward"), g("PairformerModule.forward")
        emb = g("InputEmbedder.forward") + g("DiffusionConditioning.forward") + g("DistogramModule.forward")
        host = wall - trunk - diff - conf - emb
        anchor = d["plain"]["s_per_fold"] if "plain" in d else wall / B
        scale = anchor * B / wall
        print(f"\nphases synced batch wall={wall:.3f}s ({wall/B:.3f} s/fold) | {ph.get('clock_line')} | scale x{scale:.4f}")
        for name, s in [
            ("trunk (4 passes)", trunk),
            ("  MSA module", msa),
            ("  Pairformer module", pf),
            ("diffusion (200 steps / B)", diff),
            ("confidence", conf),
            ("embed + cond + distogram", emb),
            ("  InputEmbedder", g("InputEmbedder.forward")),
            ("  DiffusionConditioning", g("DiffusionConditioning.forward")),
            ("  DistogramModule", g("DistogramModule.forward")),
            ("host gaps", host),
        ]:
            print(f"  {name:34s} {s/B:7.4f} s/fold ({100*s/wall:5.1f}%) -> {scale*s/B:7.4f} s/fold")
        print("\nsub-stages (synced):")
        for k in (
            "PairformerLayer.__call__",
            "MSALayer.__call__",
            "TriangleMultiplication.__call__",
            "TriangleAttention.__call__",
            "Transition.__call__",
            "AttentionPairBias.__call__",
            "PairWeightedAveraging.__call__",
            "OuterProductMean.__call__",
            "TrunkRecycle.__call__",
            "InputAtomEncoderDevice.__call__",
            "PairAssemblyDevice.__call__",
            "PairConditioningDevice.__call__",
            "ConfidenceHeadsDevice.__call__",
            "ConfidenceHeadsDevice.contact_from_z",
        ):
            if k in st:
                v = st[k]
                print(f"  {k:38s} {v['s']/B:7.4f} s/fold  n={v['n']//B:4d}/fold  cpu={v['cpu_s']/B:6.3f}")
    if "ops" in d:
        o = d["ops"]
        print(f"\nops: wall={o['wall_s']}s sum={o['total_s']}s floor={d.get('op_floor_ms')}ms | {o.get('clock_line')}")
        for s, v in sorted(o["by_stage"].items(), key=lambda kv: -kv[1]):
            print(f"  stage {s:32s} {v/B:7.4f} s/fold  calls/fold={o['calls_by_stage'][s]/B:7.0f}")
        trunk = [r for r in o["rows"] if r["stage"] == "TrunkModule.forward"]
        tt = sum(r["s"] for r in trunk)
        print(f"\nTOP {a.top} TRUNK OPS (synced sum {tt/B:.4f} s/fold):")
        for i, r in enumerate(trunk[:a.top], 1):
            print(f"  {i:2d}. {r['s']/B*1e3:7.1f} ms/fold ({100*r['s']/tt:4.1f}%)  n={r['n']//B:5d}  {1e3*r['s']/r['n']:6.3f} ms/call  {r['op']}")
        nontrunk = [r for r in o["rows"] if r["stage"] != "TrunkModule.forward"]
        nt = sum(r["s"] for r in nontrunk)
        print(f"\nTOP {a.top} NON-TRUNK OPS (synced sum {nt/B:.4f} s/fold):")
        for i, r in enumerate(nontrunk[:a.top], 1):
            st = r["stage"].replace(".forward", "").replace(".__call__", "")
            print(f"  {i:2d}. {r['s']/B*1e3:7.1f} ms/fold  n={r['n']//B:5d}  {1e3*r['s']/r['n']:6.3f} ms/call  [{st}] {r['op']}")
        print(f"\nTOP {a.top} ALL-STAGE OPS (non-traced):")
        tot = o["total_s"]
        for i, r in enumerate(o["rows"][:a.top], 1):
            st = r["stage"].replace(".forward", "").replace(".__call__", "")
            print(f"  {i:2d}. {r['s']/B*1e3:7.1f} ms/fold ({100*r['s']/tot:4.1f}%)  n={r['n']//B:5d}  {1e3*r['s']/r['n']:6.3f} ms/call  [{st}] {r['op']}")


if __name__ == "__main__":
    main()
