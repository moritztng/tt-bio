"""Same-depth MSA with different content: upper-case (match) columns of the LAST record become 'A' over its first 80
match positions. Insertions (lower case) and gaps keep their places, so the alignment and every shape are unchanged."""
import sys
from pathlib import Path
src, dst = Path(sys.argv[1]), Path(sys.argv[2])
lines = src.read_text().splitlines()
last = max(i for i, l in enumerate(lines) if l.startswith(">"))
seq = list("".join(lines[last + 1:]))
n = 0
for i, ch in enumerate(seq):
    if ch.isupper() and ch != "A" and n < 80:
        seq[i] = "A"; n += 1
dst.write_text("\n".join(lines[:last + 1] + ["".join(seq)]) + "\n")
print(f"mutated {n} match columns of record {sum(l.startswith('>') for l in lines)}")
