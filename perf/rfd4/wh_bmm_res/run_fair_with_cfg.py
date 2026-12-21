"""Run perf/rfd4/fair/run.py with an optional JSON override for bmm_res WH_DRAM_CFG[(4,256,352,352)].

Logs `BR_WH_COUNTS {...}` at exit so ABBA runs prove opt-in lever activation.
"""
import atexit
import json
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from tt_bio import bmm_res as BR  # noqa: E402


def main():
    args = sys.argv[1:]
    if "--cfg-json" in args:
        idx = args.index("--cfg-json")
        cfg_path = Path(args[idx + 1])
        del args[idx:idx + 2]
        data = json.loads(cfg_path.read_text())
        out_cfg = dict(data["tri_out"]["cfg"])
        in_cfg = dict(data["tri_in"]["cfg"])

        def _override(transpose_a: bool, transpose_b: bool) -> dict:
            return dict(in_cfg if (transpose_a and not transpose_b) else out_cfg)

        BR.WH_DRAM_CFG[(4, 256, 352, 352)] = _override
        print(f"Loaded WH_DRAM_CFG override from {cfg_path}: out={data['tri_out']['name']} in={data['tri_in']['name']}",
              flush=True)

    counts = {"total": 0, "bs_called": 0, "bs_served": 0, "ta_bs": 0, "tb_bs": 0}
    _orig_matmul = BR.matmul

    def _counted_matmul(*a, **k):
        counts["total"] += 1
        if k.get("b_split_cols") is not None:
            counts["bs_called"] += 1
            if k.get("transpose_a"):
                counts["ta_bs"] += 1
            if k.get("transpose_b"):
                counts["tb_bs"] += 1
        out = _orig_matmul(*a, **k)
        if k.get("b_split_cols") is not None and out is not None:
            counts["bs_served"] += 1
        return out

    BR.matmul = _counted_matmul

    def _report():
        print(f"BR_WH_COUNTS {json.dumps(counts, sort_keys=True)} STATS={BR.STATS}", flush=True)

    atexit.register(_report)
    run = Path(__file__).resolve().parents[1] / "fair" / "run.py"
    sys.argv = [str(run), *args]
    runpy.run_path(str(run), run_name="__main__")


if __name__ == "__main__":
    main()
