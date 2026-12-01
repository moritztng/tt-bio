"""OpenDDE v2 I/O parity: tt-bio's features for each upstream JSON job vs the drop's own (io_upstream_dump.py output).

Every upstream feature key is compared by shape, dtype and value; a key tt-bio does not build is reported as such.
ref_pos is a random-rotated conformer upstream, so it is compared through intra-residue distances only.

  python -I perf/opendde_v2/io_parity.py CASES.json GOLD_DIR [--table ccd_table.npz] [--json OUT]
"""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch  # noqa: E402

from tt_bio.opendde_v2.io import features_from_yaml  # noqa: E402
from tt_bio import protenix_json  # noqa: E402
from tt_bio.protenix_data import load_conformer_table  # noqa: E402


def _geometry(o, g, uid):
    """Largest change in any intra-residue atom-atom distance (upstream rotates each residue's conformer)."""
    worst = 0.0
    for u in uid.unique():
        m = uid == u
        worst = max(worst, float((torch.cdist(o[m].double(), o[m].double())
                                  - torch.cdist(g[m].double(), g[m].double())).abs().max()))
    return "exact" if worst < 1e-3 else f"geometry max {worst:.3g} A"


def compare(ours: dict, gold: dict) -> dict:
    rows = {}
    for k, g in sorted(gold.items()):
        o = ours.get(k)
        if o is None:
            rows[k] = "missing"
        elif tuple(o.shape) != tuple(g.shape):
            rows[k] = f"shape {tuple(o.shape)} != {tuple(g.shape)}"
        elif k == "ref_pos":
            rows[k] = _geometry(o, g, gold["ref_space_uid"])
        elif o.dtype != g.dtype:
            rows[k] = f"dtype {o.dtype} != {g.dtype}" + ("" if torch.equal(o.double(), g.double()) else " (values differ)")
        elif not torch.equal(o, g):
            d = (o.double() - g.double()).abs()
            rows[k] = f"values differ at {int((d > 0).sum())}/{d.numel()} (max {float(d.max()):.3g})"
        else:
            rows[k] = "exact"
    return rows


def main(cases, gold_dir, *rest):
    table = load_conformer_table(rest[rest.index("--table") + 1]) if "--table" in rest else None
    out = {}
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "cases.json"
        jobs = json.loads(Path(cases).read_text())
        for job in jobs:
            g = torch.load(Path(gold_dir) / f"{job['name']}.pt", weights_only=False)
            src.write_text(json.dumps([g["job"]]))
            staged = protenix_json.stage(src, Path(tmp) / job["name"])
            yaml_path = next(staged.glob("*.yaml"))
            ours = features_from_yaml(yaml_path, conformer_table=table,
                                      msa_dir=(Path(tmp) / "msa") if "--msa" in rest else None,
                                      use_rna_msa="--rna_msa" in rest,
                                      template_root=rest[rest.index("--templates") + 1] if "--templates" in rest else None)
            out[job["name"]] = compare(ours, g["feats"])
    bad = {j: {k: v for k, v in r.items() if v != "exact"} for j, r in out.items()}
    for j, r in bad.items():
        print(j, json.dumps(r, indent=1))
    if "--json" in rest:
        Path(rest[rest.index("--json") + 1]).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
