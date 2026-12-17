"""Summarise one row-D2 traced A/B: per-pair deltas with the AICLK sampled during each fold, the CIF digests per
arm, and CA RMSD (whole, each half) of every on-fold against the off-fold of its pair.

    python perf/bzx_diffusion/ab_report.py perf/bzx_diffusion/out/<tag>/ab.json
"""
import json
import statistics
import subprocess
import sys
from pathlib import Path

p = Path(sys.argv[1])
d = json.loads(p.read_text())
ab = d["ab_lever_s"]
print(f"lever {ab.get('lever')}  median delta {ab['median_delta']} s  deltas {ab['delta']}  "
      f"identical_cifs {ab.get('identical_cifs')}")
folds = [f for f in d["folds"] if f["tag"].startswith("warm")]
for f in folds:
    c = f["aiclk"]
    print(f"  {f['tag']:10s} {f['fold_s']:.3f} s  AICLK med {c['median']} min {c['min']} max {c['max']}  "
          f"plddt {f['plddt']}  cif {sorted(f['cif_sha256'].values())[:1]}")
clk = [f["aiclk"]["median"] for f in folds if f["aiclk"]["median"]]
print(f"AICLK median range {min(clk)}-{max(clk)} MHz over {len(clk)} warm folds")
ca = Path(__file__).resolve().parents[1] / "b2_atomp" / "ca_rmsd.py"
for i in range(len(folds) // 2):
    on = next(f for f in folds if f["tag"] == f"warm{i}-on")
    off = next(f for f in folds if f["tag"] == f"warm{i}-off")
    cif = lambda f: next(iter(sorted(p.parent.glob(f"{f['tag']}_*.cif"))), None)  # noqa: E731
    a, b = cif(on), cif(off)
    if a and b:
        r = subprocess.run([sys.executable, str(ca), str(a), str(b)], capture_output=True, text=True).stdout.strip()
        print(f"  pair {i}: on vs off CA {r}")
print(f"pLDDT on {statistics.median(f['plddt'] for f in folds if f['tag'].endswith('-on')):.5f} "
      f"off {statistics.median(f['plddt'] for f in folds if f['tag'].endswith('-off')):.5f}")
