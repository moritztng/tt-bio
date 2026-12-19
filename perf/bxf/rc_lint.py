#!/usr/bin/env python3
"""Flag shell lines whose `rc=$?` reads the wrong command.

bash expands a word left to right, so `echo "end rc=$? $(date)"` is correct: `$?` is
read before `date` runs. Two orderings silently report the WRONG status, and both have
produced rc=0 for a leg that crashed:

  A  `echo "$(date) end rc=$?"`   - the substitution runs first and overwrites `$?`.
  B  `stamp=$(date); rc=$?`       - `$?` is the assignments status, never the jobs.

Usage: rc_lint.py <path>...   (walks directories; *.sh and shell-looking files)
Exit 1 if anything is flagged.
"""
import re, sys, pathlib

SUB = re.compile(r"\$\(|`")
QQ = re.compile(r"\$\?")
ASSIGN_SUB = re.compile(r"^\s*(local\s+)?[A-Za-z_][A-Za-z0-9_]*=\$\(")


def check(path):
    try:
        lines = path.read_text(errors="replace").splitlines()
    except OSError:
        return []
    out, prev = [], ""
    for n, line in enumerate(lines, 1):
        code = line.split("#", 1)[0] if not line.lstrip().startswith("#") else ""
        m = QQ.search(code)
        if m:
            s = SUB.search(code)
            if s and s.start() < m.start():
                out.append((n, "A", line.strip()))
            elif ASSIGN_SUB.match(prev):
                out.append((n, "B", prev.strip() + "  ->  " + line.strip()))
        prev = code
    return out


def main(argv):
    roots = [pathlib.Path(a) for a in argv] or [pathlib.Path(".")]
    files = []
    for r in roots:
        if r.is_dir():
            files += [p for p in r.rglob("*") if p.is_file() and (p.suffix == ".sh" or (p.suffix == "" and p.open("rb").read(2) == b"#!"))]
        elif r.is_file():
            files.append(r)
    bad = 0
    for f in sorted(set(files)):
        for n, kind, text in check(f):
            bad += 1
            print(f"{f}:{n}: [{kind}] {text}")
    print(f"# {len(files)} files checked, {bad} flagged", file=sys.stderr)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
