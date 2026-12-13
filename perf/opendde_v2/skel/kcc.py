"""Card-free compile and link of the kernels a bench builds, with the JIT's own command lines (qb2).

cap.py runs the bench on a mock Blackhole and logs every kernel descriptor (source, defines, compile-time args). This
script compiles and links each one per processor with command lines sampled from a real JIT build on the same box
(raw.txt, see sample.sh in qb2:~/conf/opendde-v2/wc-skel/cc). chlkc_descriptors.h is borrowed from a cached kernel, so CB
data formats are not this run's own: it checks syntax, types, -Werror and link size, not formats or behaviour.

    python cap.py CAP.jsonl bench.py args...      # mock device, no card, no lease
    python kcc.py CAP.jsonl OUTDIR [filter]       # one OK/FAIL line per kernel and processor
"""
import hashlib, json, os, re, subprocess, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = str(HERE / "xdg/tt_bio/metal_overlay/ce5160bcb02aac17")
FW = "/home/ttuser/conf/opendde-v2/wc-site1024/probe-c1/cache/ed2ccebad66a62ff/tt-metal-cache6362688452426290151"
DESC = FW + "/kernels/compute/10165706122419361906/chlkc_descriptors.h"
SROOT = "/home/ttuser/.cache/tt_bio/metal_overlay/37ce4ba77220b117"
raw = [l.split() for l in open(HERE / "raw.txt") if "riscv-tt-elf-g++ " in l]
def tmpl(proc, compile_):
    for t in raw:
        if ("-c" in t) != compile_: continue
        s = " ".join(t)
        if compile_ and f"/{proc}/" in s and "-DKERNEL_BUILD" in t: return t
        if not compile_ and f"kernel_{proc}.ld" in s: return t
    raise SystemExit(f"no sampled {proc} {'compile' if compile_ else 'link'} line")
PROCS = {"ComputeConfigDescriptor": ["trisc0", "trisc1", "trisc2"], "ReaderConfigDescriptor": ["ncrisc"],
         "WriterConfigDescriptor": ["brisc"]}
FID = {"LoFi": 0, "HiFi2": 2, "HiFi3": 3, "HiFi4": 4}
cap, out = sys.argv[1], Path(sys.argv[2]).resolve(); flt = sys.argv[3] if len(sys.argv) > 3 else ""
seen, bad = set(), 0
for line in open(cap):
    r = json.loads(line); key = json.dumps([r["src"], r["cta"], r["defines"]])
    if key in seen or flt not in key: continue
    seen.add(key)
    d = out / (Path(r["src"]).parent.name + "_" + Path(r["src"]).stem + "_" + hashlib.md5(key.encode()).hexdigest()[:8])
    d.mkdir(parents=True, exist_ok=True)
    defs = "".join(f"#define {k} {v}\n" for k, v in r["defines"])
    desc = open(DESC).read()
    if "math_fidelity" in r:
        desc = re.sub(r"static_cast<ckernel::MathFidelity>\(\d+\)", "static_cast<ckernel::MathFidelity>(%d)" % FID[r["math_fidelity"].split(".")[-1]], desc)
        desc = desc.replace("APPROX = true", "APPROX = " + r["math_approx_mode"].lower())
    (d / "chlkc_descriptors.h").write_text(desc)
    (d / "defines_generated.h").write_text(defs + "#define NOC_MODE 0\n")
    for nm in ("unpack", "math", "pack", "isolate_sfpu"):
        (d / f"chlkc_{nm}.cpp").write_text(f"#define TRISC_{nm.upper()}\n#include \"defines_generated.h\"\n#include \"{r["src"]}\"\n")
    (d / "kernel_includes.hpp").write_text(f"#include \"{r["src"]}\"\n")
    for proc in PROCS[r["cfg"]]:
        pd = d / proc; pd.mkdir(exist_ok=True)
        t = tmpl(proc, True); i = t.index("-c"); kb = t.index("-DKERNEL_BUILD")
        obj = str(pd / (t[i + 3].split("/")[-1].split(".")[0] + ".o"))
        cmd = [x.replace(SROOT, ROOT) for x in t[:i - 1]] + ["-I" + str(Path(r["src"]).parent), "-c", "-o", obj,
               t[i + 3].replace(SROOT, ROOT), "-MF", obj[:-2] + ".d"] + t[i + 6:kb + 1]
        if not proc.startswith("trisc"):   # reader = NCRISC on NoC 1, writer = BRISC on NoC 0
            cmd += [f"-D{k}={v}" for k, v in r["defines"]] + [f"-DNOC_INDEX={int(proc == 'ncrisc')}", "-DNOC_MODE=0"]
        cmd += ["-DKERNEL_COMPILE_TIME_ARGS=" + ",".join(map(str, r["cta"]))] if r["cta"] else []
        c = subprocess.run(cmd, cwd=pd, capture_output=True, text=True)
        (pd / "cc.log").write_text(" ".join(cmd) + "\n" + c.stderr)
        rc_l, size = None, ""
        if c.returncode == 0:
            t = tmpl(proc, False); elf = str(pd / f"{proc}.elf")
            lcmd = [x.replace(SROOT + "/jit/tt-metal-cache6362688452426290151", FW).replace(SROOT, ROOT) for x in t[:-3]] + [obj, "-o", elf]
            l = subprocess.run(lcmd, cwd=pd, capture_output=True, text=True); rc_l = l.returncode
            (pd / "ld.log").write_text(" ".join(lcmd) + "\n" + l.stderr)
            if rc_l == 0:
                size = subprocess.run(["/opt/tenstorrent/sfpi/compiler/bin/riscv-tt-elf-size", elf], capture_output=True, text=True).stdout.splitlines()[-1].split()[0]
        ok = c.returncode == 0 and rc_l == 0; bad += not ok
        print(("OK  " if ok else "FAIL"), d.name, proc, "defines", r["defines"], "cta", r["cta"], "text", size,
              "" if ok else "-> %s/%s.log" % (pd, "cc" if c.returncode else "ld"), flush=True)
sys.exit(1 if bad else 0)
