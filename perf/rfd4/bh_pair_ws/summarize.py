"""Summarize rfn-bh-pair-ws qb2 verification runs (smokes, ABBA 512/256/128, optional grade128, G2 ratios)."""
import json
import sys
from pathlib import Path

B200_030 = {
    "128": {"dps": 8.18760, "label": "128 b128"},
    "256": {"dps": 2.12558, "label": "256 b32"},
    "512": {"dps": 0.51701, "label": "512 b4"},
}
G2_FACTOR = 14.054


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
    report = {
        "b200_030": B200_030,
        "g2_factor": G2_FACTOR,
        "shapes": {},
        "grade128": {},
        "digests_ok": True,
        "errors": [],
    }

    sn = read_warm(out / "smoke_352_normal")
    sf = read_warm(out / "smoke_352_fast")
    if sn and sf:
        match = sn["digest"] == sf["digest"] and sn["digest"] is not None
        report["smoke_352"] = {
            "normal_dps": sn["designs_per_s"], "normal_design_s": sn["design_s"],
            "normal_clk": sn.get("aiclk_mhz"), "normal_cmin": sn.get("aiclk_min_mhz"),
            "fast_dps": sf["designs_per_s"], "fast_design_s": sf["design_s"],
            "fast_clk": sf.get("aiclk_mhz"), "fast_cmin": sf.get("aiclk_min_mhz"),
            "normal_digest": sn["digest"], "fast_digest": sf["digest"], "match": match,
        }
        print(
            f"SMOKE 352: normal={sn['design_s']:.3f}s @{sn.get('aiclk_mhz')}/{sn.get('aiclk_min_mhz')} "
            f"fast={sf['design_s']:.3f}s @{sf.get('aiclk_mhz')}/{sf.get('aiclk_min_mhz')} "
            f"match={match} dig={sn['digest'][:12]}"
        )
        if not match:
            report["digests_ok"] = False
            report["errors"].append("352 normal != fast digest")

    s5 = read_warm(out / "smoke_512_b16l2")
    if s5:
        report["smoke_512_b16l2"] = {
            "dps": s5["designs_per_s"], "design_s": s5["design_s"], "wall_s": s5["wall_s"],
            "aiclk_mhz": s5.get("aiclk_mhz"), "aiclk_min_mhz": s5.get("aiclk_min_mhz"),
            "digest": s5.get("digest"),
        }
        print(
            f"SMOKE 512 b16 l2: dps={s5['designs_per_s']:.5f} design_s={s5['design_s']:.3f}s "
            f"@{s5.get('aiclk_mhz')}/{s5.get('aiclk_min_mhz')} dig={s5['digest'][:12]}"
        )

    for shape in ("512", "256", "128"):
        a1 = read_warm(out / f"abba{shape}_a1")
        b1 = read_warm(out / f"abba{shape}_b1")
        b2 = read_warm(out / f"abba{shape}_b2")
        a2 = read_warm(out / f"abba{shape}_a2")
        srec = {"abba": {}}
        for k, v in [("a1", a1), ("b1", b1), ("b2", b2), ("a2", a2)]:
            if v:
                ds_1350 = v["design_s"] * v["aiclk_mhz"] / 1350.0 if v.get("aiclk_mhz") else None
                srec["abba"][k] = {
                    "dps": v["designs_per_s"], "design_s": v["design_s"], "wall_s": v["wall_s"],
                    "featurize_s": v.get("featurize_s"), "write_s": v.get("write_s"),
                    "aiclk_mhz": v.get("aiclk_mhz"), "aiclk_min_mhz": v.get("aiclk_min_mhz"),
                    "design_s_1350": round(ds_1350, 3) if ds_1350 is not None else None,
                    "foreign_cores_median": v.get("foreign_cores_median"),
                    "digest": v.get("digest"), "batch": v.get("batch"),
                }
        if a1 and a2 and a1["digest"] != a2["digest"]:
            report["digests_ok"] = False
            report["errors"].append(f"{shape} a1!=a2 digest mismatch")
        if b1 and b2 and b1["digest"] != b2["digest"]:
            report["digests_ok"] = False
            report["errors"].append(f"{shape} b1!=b2 digest mismatch")
        if a1 and a2 and b1 and b2:
            batch = b1["batch"]
            b200_dps = B200_030[shape]["dps"]
            a_dps = 0.5 * (a1["designs_per_s"] + a2["designs_per_s"])
            b_dps = 0.5 * (b1["designs_per_s"] + b2["designs_per_s"])
            a_ds = 0.5 * (a1["design_s"] + a2["design_s"])
            b_ds = 0.5 * (b1["design_s"] + b2["design_s"])
            a_clk = 0.5 * (a1["aiclk_mhz"] + a2["aiclk_mhz"])
            b_clk = 0.5 * (b1["aiclk_mhz"] + b2["aiclk_mhz"])
            a_1350 = 0.5 * (a1["design_s"] * a1["aiclk_mhz"] + a2["design_s"] * a2["aiclk_mhz"]) / 1350.0
            b_1350 = 0.5 * (b1["design_s"] * b1["aiclk_mhz"] + b2["design_s"] * b2["aiclk_mhz"]) / 1350.0
            a_g2_raw = (a_dps * G2_FACTOR) / b200_dps
            b_g2_raw = (b_dps * G2_FACTOR) / b200_dps
            a_g2_1350 = ((batch / a_1350) * G2_FACTOR) / b200_dps
            b_g2_1350 = ((batch / b_1350) * G2_FACTOR) / b200_dps
            srec["abba_summary"] = {
                "a_dps": round(a_dps, 5), "b_dps": round(b_dps, 5), "dps_ratio": round(b_dps / a_dps, 5),
                "a_design_s": round(a_ds, 3), "b_design_s": round(b_ds, 3),
                "delta_design_s": round(b_ds - a_ds, 3),
                "design_s_ratio": round(a_ds / b_ds, 5), "pct_design_s": round((a_ds / b_ds - 1.0) * 100.0, 3),
                "a_1350_s": round(a_1350, 3), "b_1350_s": round(b_1350, 3),
                "ratio_1350": round(a_1350 / b_1350, 5), "pct_1350": round((a_1350 / b_1350 - 1.0) * 100.0, 3),
                "a_clk_mean": round(a_clk, 1), "b_clk_mean": round(b_clk, 1),
                "a_g2_raw": round(a_g2_raw, 4), "b_g2_raw": round(b_g2_raw, 4),
                "a_g2_1350_des": round(a_g2_1350, 4), "b_g2_1350_des": round(b_g2_1350, 4),
            }
            print(
                f"ABBA {shape}: dps {a_dps:.5f}->{b_dps:.5f} ({b_dps / a_dps:.4f}x) "
                f"des {a_ds:.3f}->{b_ds:.3f} ({(a_ds / b_ds - 1) * 100:+.2f}%) "
                f"@1350 {a_1350:.3f}->{b_1350:.3f} ({(a_1350 / b_1350 - 1) * 100:+.2f}%) "
                f"clk A={a_clk:.0f} B={b_clk:.0f} "
                f"G2_raw {a_g2_raw:.3f}->{b_g2_raw:.3f}x G2@1350 {a_g2_1350:.3f}->{b_g2_1350:.3f}x"
            )
        report["shapes"][shape] = srec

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
                    f"GRADE128 s{seed}: a={va['design_s']:.3f}s (@{va.get('aiclk_mhz')}) "
                    f"b={vb['design_s']:.3f}s (@{vb.get('aiclk_mhz')}) "
                    f"({va['design_s']/vb['design_s']:.4f}x)"
                )

    (out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"SUMMARY_JSON: {out / 'summary.json'} digests_ok={report['digests_ok']}")
    if not report["digests_ok"]:
        print("ERRORS:", report["errors"], file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
