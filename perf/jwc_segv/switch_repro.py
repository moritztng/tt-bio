"""Model switches in one chip-worker process, as prod does them: reset() (closes the chip), then the chip worker's
own warm() (load + canary fold) for the next model. Args: warm records (state/agent/chips/<c>.warm.json)."""
import faulthandler
import sys
import time
from pathlib import Path

faulthandler.enable(all_threads=True)
sys.path.insert(1, "/home/ubuntu/japanfold/app")
from japanfold import chipworker as C  # noqa: E402
from tt_bio import worker as W  # noqa: E402

st = W._WorkerState("tenstorrent")
for i, rec in enumerate(sys.argv[1:]):
    if st.model is not None:
        st.reset()
    t = time.monotonic()
    out = C.warm(st, Path(rec), Path(f"/tmp/jwc-segv-switch-{i}"))
    faulthandler.enable(all_threads=True)
    print(f"{i} {rec.split('/')[-1]} {out} {time.monotonic() - t:.1f}s", flush=True)
st.reset()
print("OK", flush=True)
