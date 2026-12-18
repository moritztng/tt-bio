import json
import re
import sys
from collections import defaultdict

for path in sys.argv[1:]:
    ok = 0
    bad = 0
    kinds = defaultdict(int)
    first = None
    for line in open(path, errors="replace"):
        line = line.strip()
        if not line.startswith('{"ev": "rep"'):
            continue
        try:
            d = json.loads(line)
        except Exception:
            continue
        if d.get("err"):
            bad += 1
            m = str(d["err"])
            key = "?"
            for pat in ("validate_circular_buffer_region", "Out of Memory", "DeviceInUseError",
                        "not enough space", "L1 buffer", "Statically allocated circular buffers"):
                if pat in m:
                    key = pat
                    break
            kinds[key] += 1
            if first is None:
                first = m
        else:
            ok += 1
    print("%-22s ok=%-4d err=%-4d %s" % (path.split("/")[-1], ok, bad, dict(kinds)))
    if first:
        lines = [l for l in first.replace("\\n", "\n").split("\n") if l.strip()]
        print("   first error, last 6 lines:")
        for l in lines[-6:]:
            print("     " + l.strip()[:200])
