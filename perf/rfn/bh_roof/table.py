"""roof.py's cells.jsonl -> the roof per format and fidelity, the RFD4-shape tables and the 512 floor on each roof.

    python3 -I perf/rfn/bh_roof/table.py <cells.jsonl> <out dir> [--ceiling <dir holding ceiling.py>]

Writes square.json, contract.json, linear.json (every clean cell), roof.json (the roof dict in ceiling.py's shape and
the 512 G2 floor on each roof) and prints the markdown tables. A cell under 1200 MHz is dropped and counted.
"""
import importlib.util
import json
import sys
from collections import defaultdict
from pathlib import Path

FLOOR_MHZ = 1200
FIDS = ("HiFi4", "HiFi2", "LoFi")


def load(path):
    cells, artifacts, other = [], 0, defaultdict(int)
    for line in Path(path).read_text().splitlines():
        r = json.loads(line)
        if "ev" in r:
            continue
        if "ms" not in r:
            other["unfinished" if r.get("unfinished") else "refused"] += 1
            continue
        if r["aiclk_min"] is None or r["aiclk_min"] < FLOOR_MHZ:
            artifacts += 1
            continue
        cells.append(r)
    return cells, artifacts, dict(other)


def fmt(r):
    return f'{r["in0"]} x {r["in1"]} > {r["out"]}'


def table(cells, key, cols=FIDS, val="tflops"):
    """rows keyed by `key(r)`, one column per fidelity: best accumulate config's value and its error."""
    best = {}
    for r in cells:
        k = (key(r), r["fid"])
        if k not in best or r["tflops"] > best[k]["tflops"]:
            best[k] = r
    out = []
    for name in dict.fromkeys(k for k, _ in best):
        cellsr = [best.get((name, f)) for f in cols]
        out.append("| " + " | ".join([str(name)] + [
            "-" if c is None else f'{c[val]:.1f} ({c["acc"]}, {c.get("err", float("nan")):.4f})' for c in cellsr]) + " |")
    head = "| cell | " + " | ".join(f"{f} TFLOP/s (config, rel RMS err)" for f in cols) + " |"
    return "\n".join([head, "|" + "---|" * (len(cols) + 1)] + out)


def main():
    path, out = sys.argv[1], Path(sys.argv[2])
    cdir = Path(sys.argv[sys.argv.index("--ceiling") + 1]) if "--ceiling" in sys.argv else None
    out.mkdir(parents=True, exist_ok=True)
    cells, artifacts, other = load(path)
    by = defaultdict(list)
    for r in cells:
        by[r["section"]].append(r)
    clocks = [r["aiclk_min"] for r in cells]
    meta = dict(cells=len(cells), clock_artifacts_dropped=artifacts, **other,
                aiclk_min=min(clocks, default=None), aiclk_max=max((r["aiclk_max"] for r in cells), default=None),
                load_max=max((r["load"] for r in cells), default=None))
    for s in ("square", "contract", "linear"):
        (out / f"{s}.json").write_text(json.dumps(dict(meta=meta, cells=by[s]), indent=1))
    print("meta", json.dumps(meta))

    sq = by["square"]
    for N in sorted({r["N"] for r in sq}, reverse=True):
        print(f"\n### square {N}\n" + table([r for r in sq if r["N"] == N], fmt))
    for n in sorted({r["n"] for r in by["contract"]}, reverse=True):
        print(f"\n### contraction [256, {n}, {n}]\n" + table([r for r in by["contract"] if r["n"] == n], fmt))
    lin = [r for r in by["linear"] if r.get("path") in ("linear", "minimal_matmul")]
    for n in sorted({r["n"] for r in lin}, reverse=True):
        for site in dict.fromkeys(r["site"] for r in lin):
            sel = [r for r in lin if (r["n"], r["site"]) == (n, site)]
            if sel:
                print(f'\n### {site} {sel[0]["k"]} -> {sel[0]["m"]} at n = {n}\n'
                      + table(sel, lambda r: f'{r["path"]}: {fmt(r)}'))

    # The roof per format: the best clean square cell at any N and either accumulate config, bf16 out.
    def roof(in0, in1, fid, o="bf16"):
        c = [r for r in sq if (r["in0"], r["in1"], r["out"], r["fid"]) == (in0, in1, o, fid)]
        return max(c, key=lambda r: r["tflops"]) if c else None

    roofs = {}
    for name, (i0, i1, o) in {"bf16": ("bf16", "bf16", "bf16"), "bf16xbfp8": ("bf16", "bfp8", "bf16"),
                              "bfp8xbf16": ("bfp8", "bf16", "bf16"), "bfp8": ("bfp8", "bfp8", "bf16"),
                              "bfp8>bfp8": ("bfp8", "bfp8", "bfp8")}.items():
        for fid in FIDS:
            r = roof(i0, i1, fid, o)
            if r:
                roofs[f"{name}-{fid}"] = dict(tflops=round(r["tflops"], 2), N=r["N"], acc=r["acc"], err=r["err"],
                                              aiclk_min=r["aiclk_min"])
    res = dict(meta=meta, roofs=roofs)
    if cdir and roofs:
        spec = importlib.util.spec_from_file_location("ceiling", cdir / "ceiling.py")
        C = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(C)
        shipped = dict(C.ARCH["BH"]["math"])
        need = C.FACTOR / (3.0 * C.B200[512]["packed"])
        need_b4 = C.FACTOR / (3.0 * C.B200[512]["b4"])
        b = C.TT_TODAY[512][1]
        res["ceiling_shipped_math"] = shipped
        res["g2_512"] = {}
        for name, v in roofs.items():
            key = "bfp8z-probe"   # z is bfp8 on main whatever the roof (CEILING.md's shipped row), so the bytes stay halved
            C.ARCH["BH"]["math"][key] = v["tflops"] * 1e12
            f = C.floor(512, b, "BH", key)["floor_s"]
            res["g2_512"][name] = dict(roof_tflops=v["tflops"], floor_s=round(f, 3), realisation_needed_packed=round(f / need, 3),
                                       realisation_needed_b4=round(f / need_b4, 3), ratio_at_0_65=round(3.0 * need * 0.65 / f, 2))
        res["need_s"] = dict(packed=round(need, 3), b4=round(need_b4, 3))
        print("\n| roof | TFLOP/s | 512 floor s | realisation needed, packed NIM | published b4 | ratio at 0.65 |\n|---|---|---|---|---|---|")
        for name, g in res["g2_512"].items():
            print(f'| {name} | {g["roof_tflops"]} | {g["floor_s"]} | {g["realisation_needed_packed"]} | '
                  f'{g["realisation_needed_b4"]} | {g["ratio_at_0_65"]}x |')
    (out / "roof.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
