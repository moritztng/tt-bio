"""One telemetry line per `tt-smi -s` snapshot on stdin: UTC time, then chip:aiclk/power/board_power/temp per chip."""
import json
import sys
import time

chips = json.load(sys.stdin)["device_info"]
cols = []
for i, c in enumerate(chips):
    t = c["telemetry"]
    cols.append("%d:%s/%s/%s/%s" % (i, *(t[k].strip() for k in ("aiclk", "power", "board_power", "asic_temperature"))))
print(time.strftime("%H:%M:%S", time.gmtime()), *cols, sep="\t", flush=True)
