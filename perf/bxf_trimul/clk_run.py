"""Run a perf script under an AICLK sampler: clk_run.py <script.py> [args...].

The script runs in this process (runpy), so the sampler covers its device work. The clock summary prints as one
JSON line tagged CLK after the script ends, so every micro-bench number in the log has a measured clock beside it.
"""
import json, runpy, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # perf/ (clocksample)
import clocksample

script = sys.argv[1]
sys.argv = sys.argv[1:]
sys.path.insert(0, str(Path(script).resolve().parent))
# The CLK line prints however the script ends: t2cm.py and friends end in sys.exit, which used to skip it, so every
# micro cell before 2026-12-18T14:4xZ is unclocked.
rc = 0
with clocksample.during(period=0.4) as clk:
    try:
        runpy.run_path(script, run_name="__main__")
    except SystemExit as e:
        rc = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
print("CLK " + json.dumps(clk.summary()), flush=True)
sys.exit(rc)
