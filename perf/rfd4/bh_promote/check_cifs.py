"""Check CIF finiteness, basic CA geometry, and optional A-vs-B parity across RFD4 output dirs."""
import argparse
import json
import math
import statistics
from pathlib import Path


def parse_ca(cif_path: Path):
    coords = []
    chains = set()
    nonfinite = 0
    total_atoms = 0
    with cif_path.open() as fh:
        col_map = None
        in_loop = False
        cols = []
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            if line == "loop_":
                in_loop = True
                cols = []
                col_map = None
                continue
            if in_loop and line.startswith("_atom_site."):
                cols.append(line.split(".", 1)[1])
                continue
            if cols and not line.startswith("_") and not line.startswith("#"):
                if col_map is None:
                    col_map = {c: i for i, c in enumerate(cols)}
                    if "Cartn_x" not in col_map:
                        cols = []
                        col_map = None
                        in_loop = False
                        continue
                parts = line.split()
                if len(parts) < len(cols):
                    continue
                total_atoms += 1
                try:
                    x = float(parts[col_map["Cartn_x"]])
                    y = float(parts[col_map["Cartn_y"]])
                    z = float(parts[col_map["Cartn_z"]])
                except ValueError:
                    nonfinite += 1
                    continue
                if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
                    nonfinite += 1
                    continue
                ch_idx = col_map.get("auth_asym_id", col_map.get("label_asym_id"))
                if ch_idx is not None:
                    chains.add(parts[ch_idx])
                an_idx = col_map.get("label_atom_id", col_map.get("auth_atom_id"))
                if an_idx is not None and parts[an_idx].strip('"') == "CA":
                    ch = parts[ch_idx] if ch_idx is not None else "?"
                    coords.append((ch, x, y, z))
            elif line.startswith("#"):
                cols = []
                col_map = None
                in_loop = False
    return total_atoms, nonfinite, sorted(chains), coords


def rg(coords):
    if not coords:
        return None
    mx = sum(c[1] for c in coords) / len(coords)
    my = sum(c[2] for c in coords) / len(coords)
    mz = sum(c[3] for c in coords) / len(coords)
    return math.sqrt(sum((c[1] - mx) ** 2 + (c[2] - my) ** 2 + (c[3] - mz) ** 2 for c in coords) / len(coords))


def ca_bond_outliers(coords):
    bad = 0
    for a, b in zip(coords, coords[1:]):
        if a[0] != b[0]:
            continue
        d = math.sqrt((a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2 + (a[3] - b[3]) ** 2)
        if d < 3.0 or d > 4.6:
            bad += 1
    return bad


def summarize_dir(d: Path):
    cifs = sorted(p for p in d.rglob("*.cif") if "inputs" not in p.parts)
    total_nonfinite = 0
    total_outliers = 0
    empty = 0
    rgs = []
    for p in cifs:
        nat, nf, chains, ca = parse_ca(p)
        total_nonfinite += nf
        if nat == 0 or not chains or not ca:
            empty += 1
            continue
        total_outliers += ca_bond_outliers(ca)
        r = rg(ca)
        if r is not None:
            rgs.append(r)
    return {
        "dir": str(d),
        "n_cifs": len(cifs),
        "empty": empty,
        "nonfinite": total_nonfinite,
        "ca_bond_outliers": total_outliers,
        "rg_median": round(statistics.median(rgs), 4) if rgs else None,
        "rg_min": round(min(rgs), 4) if rgs else None,
        "rg_max": round(max(rgs), 4) if rgs else None,
        "ok": len(cifs) > 0 and empty == 0 and total_nonfinite == 0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", required=True)
    ap.add_argument("--pair-ref", help="Optional reference dir for Rg delta check against first --dirs entry")
    ap.add_argument("--out", help="Optional JSON output path")
    a = ap.parse_args()

    res = [summarize_dir(Path(x)) for x in a.dirs]
    report = {"checks": res, "all_ok": all(r["ok"] for r in res)}
    if a.pair_ref:
        ref = summarize_dir(Path(a.pair_ref))
        cand = res[0]
        report["pair_ref"] = ref
        if ref["rg_median"] is not None and cand["rg_median"] is not None:
            report["rg_delta_A"] = round(cand["rg_median"] - ref["rg_median"], 4)
        report["all_ok"] = report["all_ok"] and ref["ok"]
    text = json.dumps(report, indent=2)
    print(text)
    if a.out:
        Path(a.out).write_text(text + "\n")
    raise SystemExit(0 if report["all_ok"] else 1)


if __name__ == "__main__":
    main()
