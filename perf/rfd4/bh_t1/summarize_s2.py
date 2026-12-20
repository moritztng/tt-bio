"""Summarize rfn-bh-t1 qb2 s2 verification runs (grade128 legs, smokes, ABBA 256/128, optional ablations)."""
import json
import sys
from pathlib import Path


def read_warm(run_dir: Path):
    p = run_dir / "runs.jsonl"
    if not p.exists():
        return None
    for line in p.read_text().splitlines():
        j = json.loads(line)
        if j.get("kind") == "warm" and j.get("phase") == "measure":
            return j
    return None


def main():
    out = Path(sys.argv[1])
    report = {"shapes": {}, "grade128": {}, "digests_ok": True, "errors": []}

    # 352 normal vs --fast
    sn = read_warm(out / "smoke_352_normal")
    sf = read_warm(out / "smoke_352_fast")
    if sn and sf:
        match = sn["digest"] == sf["digest"] and sn["digest"] is not None
        report["smoke_352"] = {
            "normal_dps": sn["designs_per_s"], "normal_design_s": sn["design_s"], "normal_clk": sn.get("aiclk_mhz"),
            "fast_dps": sf["designs_per_s"], "fast_design_s": sf["design_s"], "fast_clk": sf.get("aiclk_mhz"),
            "normal_digest": sn["digest"], "fast_digest": sf["digest"], "match": match,
        }
        print(f"SMOKE 352: normal={sn['design_s']:.3f}s @{sn.get('aiclk_mhz')} fast={sf['design_s']:.3f}s @{sf.get('aiclk_mhz')} match={match}")
        if not match:
            report["digests_ok"] = False
            report["errors"].append("352 normal != fast digest")

    # 512 b16 l2 smoke
    s5 = read_warm(out / "smoke_512_b16l2")
    if s5:
        report["smoke_512_b16l2"] = {
            "dps": s5["designs_per_s"], "design_s": s5["design_s"], "wall_s": s5["wall_s"],
            "aiclk_mhz": s5.get("aiclk_mhz"), "aiclk_min_mhz": s5.get("aiclk_min_mhz"), "digest": s5.get("digest"),
        }
        print(f"SMOKE 512 b16 l2: dps={s5['designs_per_s']:.5f} design_s={s5['design_s']:.3f}s @{s5.get('aiclk_mhz')}/{s5.get('aiclk_min_mhz')}")

    # grade128 legs
    for seed in ("1000", "1010", "1100", "1110"):
        va = read_warm(out / "grade128" / f"a-{seed}")
        vb = read_warm(out / "grade128" / f"b-{seed}")
        if va or vb:
            rec = {}
            if va:
                rec["a"] = {"dps": va["designs_per_s"], "design_s": va["design_s"], "clk": va.get("aiclk_mhz"), "cmin": va.get("aiclk_min_mhz")}
            if vb:
                rec["b"] = {"dps": vb["designs_per_s"], "design_s": vb["design_s"], "clk": vb.get("aiclk_mhz"), "cmin": vb.get("aiclk_min_mhz")}
            report["grade128"][seed] = rec
            if va and vb:
                print(
                    f"GRADE128 s{seed}: a={va['designs_per_s']:.5f} (@{va.get('aiclk_mhz')}) "
                    f"b={vb['designs_per_s']:.5f} (@{vb.get('aiclk_mhz')}) "
                    f"des {va['design_s']:.3f}->{vb['design_s']:.3f} ({va['design_s']/vb['design_s']:.4f}x)"
                )

    # ABBA 256 and 128 (+ optional 256 ablations)
    for shape in ("256", "128"):
        a1 = read_warm(out / f"abba{shape}_a1")
        b1 = read_warm(out / f"abba{shape}_b1")
        b2 = read_warm(out / f"abba{shape}_b2")
        a2 = read_warm(out / f"abba{shape}_a2")
        srec = {"abba": {}}
        for k, v in [("a1", a1), ("b1", b1), ("b2", b2), ("a2", a2)]:
            if v:
                srec["abba"][k] = {
                    "dps": v["designs_per_s"], "design_s": v["design_s"], "wall_s": v["wall_s"],
                    "featurize_s": v.get("featurize_s"), "write_s": v.get("write_s"),
                    "aiclk_mhz": v.get("aiclk_mhz"), "aiclk_min_mhz": v.get("aiclk_min_mhz"),
                    "digest": v.get("digest"), "batch": v.get("batch"),
                }
        if a1 and a2 and a1["digest"] != a2["digest"]:
            report["digests_ok"] = False
            report["errors"].append(f"{shape} a1!=a2 digest mismatch")
        if b1 and b2 and b1["digest"] != b2["digest"]:
            report["digests_ok"] = False
            report["errors"].append(f"{shape} b1!=b2 digest mismatch")
        if a1 and a2 and b1 and b2:
            a_dps = 0.5 * (a1["designs_per_s"] + a2["designs_per_s"])
            b_dps = 0.5 * (b1["designs_per_s"] + b2["designs_per_s"])
            a_ds = 0.5 * (a1["design_s"] + a2["design_s"])
            b_ds = 0.5 * (b1["design_s"] + b2["design_s"])
            a_clk = 0.5 * (a1["aiclk_mhz"] + a2["aiclk_mhz"])
            b_clk = 0.5 * (b1["aiclk_mhz"] + b2["aiclk_mhz"])
            a_1350 = 0.5 * (a1["design_s"] * a1["aiclk_mhz"] + a2["design_s"] * a2["aiclk_mhz"]) / 1350.0
            b_1350 = 0.5 * (b1["design_s"] * b1["aiclk_mhz"] + b2["design_s"] * b2["aiclk_mhz"]) / 1350.0
            srec["abba_summary"] = {
                "a_dps": round(a_dps, 5), "b_dps": round(b_dps, 5), "dps_ratio": round(b_dps / a_dps, 5),
                "a_design_s": round(a_ds, 3), "b_design_s": round(b_ds, 3),
                "design_s_ratio": round(a_ds / b_ds, 5), "pct_design_s": round((a_ds / b_ds - 1.0) * 100.0, 3),
                "a_1350_s": round(a_1350, 3), "b_1350_s": round(b_1350, 3),
                "ratio_1350": round(a_1350 / b_1350, 5), "pct_1350": round((a_1350 / b_1350 - 1.0) * 100.0, 3),
                "a_clk_mean": round(a_clk, 1), "b_clk_mean": round(b_clk, 1),
            }
            print(
                f"ABBA {shape}: dps {a_dps:.5f}->{b_dps:.5f} ({b_dps / a_dps:.4f}x) "
                f"design_s {a_ds:.3f}->{b_ds:.3f} ({(a_ds / b_ds - 1) * 100:+.2f}%) "
                f"@1350 {a_1350:.3f}->{b_1350:.3f} ({(a_1350 / b_1350 - 1) * 100:+.2f}%) "
                f"clk A={a_clk:.0f} B={b_clk:.0f}"
            )
        ab = {}
        for arm in ("nx", "nxw"):
            v = read_warm(out / f"abl_{arm}_{shape}")
            if v:
                ab[arm] = {
                    "dps": v["designs_per_s"], "design_s": v["design_s"], "wall_s": v["wall_s"],
                    "aiclk_mhz": v.get("aiclk_mhz"), "aiclk_min_mhz": v.get("aiclk_min_mhz"),
                    "digest": v.get("digest"),
                    "design_s_1350": round(v["design_s"] * v["aiclk_mhz"] / 1350.0, 3),
                }
                print(
                    f"  abl {arm:4s} {shape}: design_s={v['design_s']:.3f}s @{v['aiclk_mhz']}MHz "
                    f"(@1350={v['design_s'] * v['aiclk_mhz'] / 1350.0:.3f}s) dig={v['digest'][:12]}"
                )
        if "nx" in ab and "nxw" in ab:
            same = ab["nx"]["digest"] == ab["nxw"]["digest"]
            srec["wpair_bit_exact"] = same
            if not same:
                report["digests_ok"] = False
                report["errors"].append(f"{shape} nxw!=nx digest mismatch")
            print(f"  DIGEST nxw==nx ({shape}): {same}")
        if "nxw" in ab and b1:
            same = ab["nxw"]["digest"] == b1["digest"]
            srec["gwrp4_bit_exact"] = same
            if not same:
                report["digests_ok"] = False
                report["errors"].append(f"{shape} nxwg(b1)!=nxw digest mismatch")
            print(f"  DIGEST nxwg==nxw ({shape}): {same}")
        srec["ablation"] = ab
        report["shapes"][shape] = srec

    (out / "summary_s2.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"SUMMARY_JSON: {out / 'summary_s2.json'} digests_ok={report['digests_ok']}")
    if not report["digests_ok"]:
        print("ERRORS:", report["errors"], file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
