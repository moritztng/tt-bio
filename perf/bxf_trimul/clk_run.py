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
with clocksample.during(period=0.4) as clk:
    try:
        runpy.run_path(script, run_name="__main__")
    finally:
        pass
print("CLK " + json.dumps(clk.summary() if hasattr(clk, "summary") else {}), flush=True)
