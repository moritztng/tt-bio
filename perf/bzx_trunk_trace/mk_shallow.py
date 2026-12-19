import sys
from pathlib import Path
src, dst, keep = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
recs, cur = [], None
for line in src.read_text().splitlines():
    if line.startswith(">"):
        cur = [line]; recs.append(cur)
    elif cur is not None:
        cur.append(line)
dst.write_text("\n".join("\n".join(r) for r in recs[:keep]) + "\n")
print(f"{len(recs)} -> {min(keep, len(recs))} records")
