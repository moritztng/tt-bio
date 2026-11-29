"""Per-ligand wall times from rank1.sdf mtimes, one batch dir. Card-free."""
import sys, json
from pathlib import Path
d = Path(sys.argv[1])
rows = sorted(((p.stat().st_mtime, p.parent.name) for p in d.glob("*/rank1.sdf")))
out = []
for i in range(1, len(rows)):
    out.append({"name": rows[i][1], "dt": round(rows[i][0] - rows[i-1][0], 2)})
print(json.dumps({"dir": str(d), "n": len(rows), "rows": out}))
