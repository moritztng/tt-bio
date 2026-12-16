#!/usr/bin/env python3
"""Summarise census_b8.py JSON: per-fold stage split, top trunk ops, ablation shares.

    python3 perf/bzg_census_b8/report.py out/b8_c0.json [--anchor 8.400]

--anchor scales the synced stage split to a measured serving wall per fold (the synced split overstates every
stage by its syncs, so shares are what it measures; the anchor turns shares into seconds).
"""
import argparse, json, re


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("json")
    ap.add_argument("--anchor", type=float, default=None)
    ap.add_argument("--top", type=int, default=10)
    a = ap.parse_args()
    d = json.load(open(a.json))
    B = d["B"]
    print(f"git {d['git']} B={B} tokens {d['tokens']} atoms {d['atoms']} cold {d.get('cold_s')} warm {d.get('warm_s')}")
    if "plain" in d:
        p = d["plain"]
        print(f"plain: {p['s_per_fold']} s/fold walls {p['walls_s']} | {p['clock_line']} | loadavg {p['loadavg']}")
    if "phases" in d:
        st = {k.split(":")[-1]: v for k, v in d["phases"]["stages"].items()}
        wall = d["phases"]["wall_s"]
        g = lambda k: st.get(k, {}).get("s", 0.0)
        trunk, diff, conf = g("TrunkModule.forward"), g("AtomDiffusion.sample"), g("ConfidenceModule.forward")
        msa, pf = g("MSAModule.forward"), g("PairformerModule.forward")
        emb = g("InputEmbedder.forward") + g("DiffusionConditioning.forward") + g("DistogramModule.forward")
        host = wall - trunk - diff - conf - emb
        scale = (a.anchor * B / wall) if a.anchor else 1.0
        print(f"phases synced batch wall {wall:.3f} s ({wall / B:.3f} s/fold); scale to anchor x{scale:.3f}")
        nrec = st.get("TrunkRecycle.__call__", {}).get("n", 0) or 4 * B
        rows = [("trunk (all passes)", trunk), ("  of which MSA module", msa), ("  of which pairformer", pf),
                ("  per recycle pass", trunk / (nrec / B) if nrec else 0), ("diffusion (one rollout for B)", diff),
                ("confidence", conf), ("embedder + diff cond + distogram", emb), ("host gaps (rest)", host)]
        for name, s in rows:
            print(f"  {name:36s} {s / B:7.3f} s/fold  {100 * s / wall:5.1f} %  -> {scale * s / B:6.3f} s/fold anchored")
        for k in ("TriangleMultiplication.__call__", "TriangleAttention.__call__", "Transition.__call__",
                  "AttentionPairBias.__call__", "PairformerLayer.__call__"):
            if k in st:
                print(f"  {k:36s} {st[k]['s'] / B:7.3f} s/fold n={st[k]['n'] // B}/fold cpu {st[k]['cpu_s'] / B:.3f}")
    if "ops" in d:
        o = d["ops"]
        print(f"ops: batch wall {o['wall_s']} s, summed synced op time {o['total_s']} s, floor {d.get('op_floor_ms')} ms/op,"
              f" wrapped {o['n_wrapped']}")
        for s, v in o["by_stage"].items():
            print(f"  stage {s:32s} {v / B:7.3f} s/fold  calls/fold {o['calls_by_stage'][s] / B:8.0f}")
        # merge call sites that differ only in line number? keep the site; group identical op text
        trunk = [r for r in o["rows"] if r["stage"] == "TrunkModule.forward"]
        tt = sum(r["s"] for r in trunk)
        print(f"  top {a.top} trunk ops (of {tt / B:.3f} s/fold synced):")
        for r in trunk[:a.top]:
            print(f"    {r['s'] / B * 1e3:8.1f} ms/fold {100 * r['s'] / tt:5.1f} %  {r['n'] // B:5d} calls/fold "
                  f"{1e3 * r['s'] / r['n']:7.3f} ms/call  {r['op']}")
    if "abl" in d:
        print(f"abl: {d['abl']['clock_line']} loadavg {d['abl']['loadavg']}")
        for k, c in d["abl"]["cells"].items():
            parts = " ".join(f"{t}={c[t].get('ms', c[t].get('error'))}" for t in ("real", "no_dram", "no_compute", "no_both",
                                                                                  "real_again") if t in c)
            print(f"  {k}: {parts} | dram share {c.get('dram_share')} compute share {c.get('compute_share')} floor {c.get('floor_share')}")


if __name__ == "__main__":
    main()
