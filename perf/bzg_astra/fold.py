"""Run the standard paired fold harness with per-fold triangle dispatch checks."""
import json
import os
import statistics
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[2]


def validate_pairs(folds, arm):
    """Reject the entire timing leg on a bad pair. Pair zero compiles the new arm."""
    tags = [f"warm{i}-{side}" for i in range(6)
            for side in (("off", "on") if i % 2 else ("on", "off"))]
    if [f["tag"] for f in folds] != tags:
        raise ValueError("expected six alternating pairs")
    rows = folds[2:]
    for row in rows:
        clk = row["aiclk"]
        if not (clk["n"] and 1300 <= (clk["min"] or 0) <= clk["max"] < 2000 and 0 <= float(row["loadavg"][0]) < 10):
            raise ValueError(f"void fold {row['tag']} at {clk} MHz, load {row['loadavg']}")
    sides = {side: [r for r in rows if r["tag"].endswith(side)] for side in ("on", "off")}
    for side, records in sides.items():
        if not records[0]["cif_sha256"] or any(r["cif_sha256"] != records[0]["cif_sha256"] for r in records):
            raise ValueError(f"missing or inconsistent structures on {side}")
    if arm != "fg" and not arm.startswith("fg_") and sides["off"][0]["cif_sha256"] != sides["on"][0]["cif_sha256"]:
        raise ValueError("placement changed the structure file")
    gains = [off["fold_s"] - on["fold_s"] for on, off in zip(sides["on"], sides["off"])]
    return dict(arm=arm, median_saved_s=round(statistics.median(gains), 3),
                saved_s=[round(g, 3) for g in gains], mhz_min=min(r["aiclk"]["min"] for r in rows),
                mhz_max=max(r["aiclk"]["max"] for r in rows), load_max=max(float(r["loadavg"][0]) for r in rows))


def main():
    chip = os.environ["TT_VISIBLE_DEVICES"]
    if chip not in {"0", "2", "3", "10", "12", "13", "14", "15"}:
        raise ValueError("one assigned chip required")
    sys.path[:0] = [str(ROOT), str(ROOT / "perf"), str(ROOT / "scripts/gpu_vs_tt")]
    from tt_bio.main import ensure_p300_mesh_descriptor
    ensure_p300_mesh_descriptor()
    import tt_baseline as baseline
    import clocksample
    from tt_bio import bmm_res as br, tenstorrent as engine, trimul_tail as tt
    import placement

    # Only for the cfcb speed fixture. Both trunk and confidence form the pair
    # mask as the outer product of binary token padding flags. Leave the normal
    # eligibility policy for all other owners and shapes alone.
    if len(sys.argv) < 3 or sys.argv[1] != "--arm" or sys.argv[2] not in placement.ARMS:
        raise ValueError("expected --arm followed by a placement")
    arm = sys.argv[2]
    sys.argv[1:3] = ["--ab-attr", f"placement:ARM={arm}/dram"]
    placement.ARM = "dram"
    if "--target" not in sys.argv or sys.argv[sys.argv.index("--target") + 1] != "cfcb":
        raise ValueError("binary mask assumption is specific to cfcb")
    if arm.startswith(("fg", "gm_")):
        tt.T1_FG_KEYS.add((4, 8, 4))
        original_input = tt.fused_in_ln

        def cfcb_input(x, *args, **kwargs):
            if (tt.T1_FG or tt.T1_GMASK) and tuple(x.shape) == (1, 512, 512, 128):
                kwargs["mask01"] = True
            return original_input(x, *args, **kwargs)

        tt.fused_in_ln = cfcb_input

    # No box-wide inventory or fallback scan. xmodel samples this chip during each prediction.
    baseline._card_info = lambda: {"visible_device": chip}
    clocksample._tt_smi_reading = lambda: []
    if not clocksample._sysfs_reading():
        raise RuntimeError("missing device telemetry")

    original = baseline.build_fold

    def build(*args, **kwargs):
        predict, meta, state = original(*args, **kwargs)

        def checked():
            arm_name = placement.ARM
            placement.select(engine, tt, arm_name)
            before = placement.counters(tt)
            bres0 = br.STATS[0]
            masks, gathered = tt.MASK_STATS[0], tt.T1_GMASK_STATS[0]
            result = predict()
            masked = tt.MASK_STATS[0] - masks
            moved = tt.T1_GMASK_STATS[0] - gathered
            bres = br.STATS[0] - bres0
            # The 32 MSA calls omit the mask. Only trunk and confidence can move it.
            expected = 528 if arm_name.startswith(("gm_", "fg")) else 0
            if (masked, moved) != (528, expected):
                raise RuntimeError(f"{arm_name} masked={masked} gathered={moved}, expected 528/{expected}")
            if arm_name in ("gm_bres_a+xy", "bres_a+xy", "bres_ta_a+xy", "default") and bres != 560:
                raise RuntimeError(f"{arm_name} bmm_res served={bres}, expected 560")
            counts = placement.verify_dispatch(tt, before, arm_name, 560)
            print(f"placement={arm_name} served={counts[:2]} fused={counts[2:4]} multicast={counts[4]} gathered={moved}/{masked} bres={bres}", flush=True)
            return result

        return checked, meta, state

    baseline.build_fold = build
    output = Path(sys.argv[sys.argv.index("--out") + 1])
    timing = sys.argv[sys.argv.index("--repeat") + 1] != "1"
    runpy.run_path(str(ROOT / "perf/of3_4xpd/xmodel_ab.py"), run_name="__main__")
    if timing:
        print(json.dumps(validate_pairs(json.loads(output.read_text())["folds"], arm)), flush=True)


if __name__ == "__main__":
    main()
