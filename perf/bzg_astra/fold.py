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
    from tt_bio import trimul_tail as tt

    # No box-wide inventory or fallback scan. xmodel samples this chip during each prediction.
    baseline._card_info = lambda: {"visible_device": chip}
    clocksample._tt_smi_reading = lambda: []
    if not clocksample._sysfs_reading():
        raise RuntimeError("missing device telemetry")

    original = baseline.build_fold

    def build(*args, **kwargs):
        predict, meta, state = original(*args, **kwargs)

        def checked():
            a, b = tt.T1_STATS[0], tt.T2_STATS[0]
            result = predict()
            counts = tt.T1_STATS[0] - a, tt.T2_STATS[0] - b
            print(f"placement={tt.T1_L1_OUTPUT or 'dram'} served={counts}", flush=True)
            if min(counts) < 560:
                raise RuntimeError("triangle fusion not served throughout the trunk")
            return result

        return checked, meta, state

    baseline.build_fold = build
    runpy.run_path(str(ROOT / "perf/of3_4xpd/xmodel_ab.py"), run_name="__main__")


if __name__ == "__main__":
    main()
