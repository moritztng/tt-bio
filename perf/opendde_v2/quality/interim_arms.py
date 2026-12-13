"""Interim gpu/gpu_self arms: symlink each case whose every seed has 5 samples from the 5 vast shards."""
import json, sys
from pathlib import Path
src = Path.home() / "conf/opendde-v2/fairgpu-q"; dst = Path.home() / "conf/opendde-v2/quality/interim_arms"
spec = json.loads(Path(sys.argv[1]).read_text())
want = {"gpu": spec["seeds"], "gpu_self": spec["seeds_self_test"]}
for arm, seeds in want.items():
    (dst / arm).mkdir(parents=True, exist_ok=True)
    n = 0
    for shard in sorted(src.glob("kfg-quality-*/kfg/quality/arms/" + arm)):
        for case in shard.iterdir():
            ok = all(len(list((case / f"seed_{s}/predictions").glob("*_summary_confidence_sample_*.json"))) == 5 for s in seeds)
            link = dst / arm / case.name
            if ok and not link.exists():
                link.symlink_to(case)
            n += ok
    print(arm, "complete cases", n, "seeds", seeds)
