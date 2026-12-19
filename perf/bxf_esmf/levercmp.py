"""Build ESMFold2's Blackhole mode strings from a tree's esmfold2_runtime.py source alone (ast, no import),
so two trees can be compared byte for byte without a device."""
import ast, subprocess, sys

NAMES = ("LEVERS_NORMAL", "LEVERS_FAST", "_BH_LM_KEEP", "_BH_EXTRA", "_BH_FAST_EXTRA",
         "_BH_NORMAL_EXTRA", "_LM_STOCK")

def consts(src):
    out = {}
    for node in ast.parse(src).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            n = node.targets[0].id
            if n in NAMES:
                try:
                    out[n] = ast.literal_eval(node.value)
                except ValueError:
                    pass
    return out

def bh(c, fast):
    s = c["LEVERS_FAST"] if fast else c["LEVERS_NORMAL"]
    s += c["_BH_LM_KEEP"] + c["_BH_EXTRA"]
    if fast:
        s += c.get("_BH_FAST_EXTRA", "")
    else:
        s += c.get("_BH_NORMAL_EXTRA", "")
    return s + c["_LM_STOCK"]

def tree(ref):
    if ref == "WORKTREE":
        return open("tt_bio/esmfold2_runtime.py").read()
    return subprocess.run(["git", "show", f"{ref}:tt_bio/esmfold2_runtime.py"],
                          capture_output=True, text=True, check=True).stdout

a, b = sys.argv[1], sys.argv[2]
ca, cb = consts(tree(a)), consts(tree(b))
for fast in (False, True):
    sa, sb = bh(ca, fast), bh(cb, fast)
    mode = "fast" if fast else "normal"
    print(f"--- BH {mode}: byte-identical={sa == sb}")
    if sa != sb:
        na, nb = set(sa.split("+")), set(sb.split("+"))
        print(f"    only in {a}: {sorted(na - nb)}")
        print(f"    only in {b}: {sorted(nb - na)}")
    print(f"    {a}: {sa}")
    if sa != sb:
        print(f"    {b}: {sb}")
