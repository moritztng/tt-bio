"""Run the standard paired fold harness with per-fold triangle dispatch checks."""
import os
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[2]


def main():
    chip = os.environ["TT_VISIBLE_DEVICES"]
    if chip not in {"12", "13", "14", "15"}:
        raise ValueError("one assigned chip required")
    sys.path[:0] = [str(ROOT), str(ROOT / "perf"), str(ROOT / "scripts/gpu_vs_tt")]
    from tt_bio.main import ensure_p300_mesh_descriptor
    ensure_p300_mesh_descriptor()
    import tt_baseline as baseline
    import clocksample
    from tt_bio import tenstorrent as engine, trimul_tail as tt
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
    if arm.startswith("fg"):
        tt.T1_FG_KEYS.add((4, 8, 4))
        eligible = tt.t1_fgate

        def cfcb_gate(key, mask, fg=False, mask01=False):
            binary = mask01 or (tt.T1_FG and key == (4, 8, 4))
            return eligible(key, mask, fg, binary)

        tt.t1_fgate = cfcb_gate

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
            a, b = tt.T1_STATS[0], tt.T2_STATS[0]
            gates, splits = tt.T1_FG_STATS
            result = predict()
            counts = tt.T1_STATS[0] - a, tt.T2_STATS[0] - b
            fused = tt.T1_FG_STATS[0] - gates, tt.T1_FG_STATS[1] - splits
            print(f"placement={arm_name} served={counts} fused={fused}", flush=True)
            expected = (560 if arm_name.startswith("fg") else 0, 560 if "split" in arm_name else 0)
            if counts != (560, 560) or fused != expected:
                raise RuntimeError("triangle fusion not served throughout the trunk")
            return result

        return checked, meta, state

    baseline.build_fold = build
    runpy.run_path(str(ROOT / "perf/of3_4xpd/xmodel_ab.py"), run_name="__main__")


if __name__ == "__main__":
    main()
