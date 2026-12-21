"""Run perf/rfd4/bh_promote/fair_fast.py with an optional JSON override for bmm_res BH_DRAM_CFG[(4,256,512,512)]."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))


def main():
    if "--cfg-json" in sys.argv:
        idx = sys.argv.index("--cfg-json")
        cfg_path = Path(sys.argv[idx + 1])
        del sys.argv[idx:idx + 2]
        data = json.loads(cfg_path.read_text())
        out_cfg = dict(data["tri_out"]["cfg"])
        in_cfg = dict(data["tri_in"]["cfg"])
        from tt_bio import bmm_res as BR

        def _override(transpose_a: bool, transpose_b: bool) -> dict:
            return dict(in_cfg if (transpose_a and not transpose_b) else out_cfg)

        BR.BH_DRAM_CFG[(4, 256, 512, 512)] = _override
        print(f"Loaded BH_DRAM_CFG override from {cfg_path}: out={data['tri_out']['name']} in={data['tri_in']['name']}",
              flush=True)
    from perf.rfd4.bh_promote import fair_fast
    fair_fast.main()


if __name__ == "__main__":
    main()
