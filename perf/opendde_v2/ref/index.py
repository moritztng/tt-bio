"""Merge capture records into state/opendde-v2/goldens/INDEX.json (row opendde-v2-ref). CONFIDENTIAL."""

import json
from pathlib import Path

ROOT = Path.home() / "conf/opendde-v2/ref/goldens"
# End-to-end goldens from a rented NVIDIA card (capture.py --device cuda --out goldens-cuda). A separate tree, so
# run_all.sh, which skips a job whose e2e file exists, still runs the CPU job and its f64 module captures.
ROOTS = [ROOT, ROOT.with_name("goldens-cuda")]
OUT = ROOT / "INDEX.json"


def main() -> None:
    seen: dict[str, dict] = {}
    for root in ROOTS:
        recs = root / "records.jsonl"
        for line in recs.read_text().splitlines() if recs.exists() else []:
            if line.strip():
                rec = json.loads(line)
                seen[rec["path"]] = rec  # last write per file wins
    records = sorted((r for r in seen.values() if Path(r["path"]).exists()),
                     key=lambda r: (r["feature"], r["cls"], r["module"], r["call"], r["seed"]))
    shas = sorted({r["upstream_sha"] for r in records})
    assert len(shas) <= 1, f"captures from more than one upstream sha: {shas}"
    e2e, e2e_dev = {}, {}
    for r in records:
        if r["cls"] == "EndToEnd":
            if r["dtype"] == "float32":  # e2e_seeds = fp32 reference seeds; bf16 arms show in e2e_devices
                e2e.setdefault(r["feature"], set()).add(r["seed"])
            dev = r["device"] if r["dtype"] == "float32" else f'{r["device"]}-{r["dtype"]}'
            e2e_dev.setdefault(r["feature"], {}).setdefault(dev, []).append(r["seed"])
    index = {
        "_note": "Upstream OpenDDE v2 goldens (CONFIDENTIAL, never in a public repo). Tensors live at "
                 f"{ROOT} (cpu) and {ROOTS[1]} (cuda e2e); this index carries paths and hashes.",
        "upstream_sha": shas[0] if shas else None,
        "env": "cpu: qb2:~/conf/opendde-v2/ref/venv; cuda: rented box venv, freeze in goldens-cuda (see REF.md)",
        "count": len(records),
        "bytes": sum(r["bytes"] for r in records),
        "features": sorted({r["feature"] for r in records}),
        "e2e_seeds": {k: sorted(v) for k, v in sorted(e2e.items())},
        "e2e_devices": {k: {d: sorted(s) for d, s in sorted(v.items())} for k, v in sorted(e2e_dev.items())},
        "modules": sorted({r["cls"] for r in records if r["cls"] != "EndToEnd"}),
        "seeds": sorted({r["seed"] for r in records if r["seed"] is not None}),
        "records": records,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(index, indent=1))
    print(f"{len(records)} captures, {index['bytes'] / 1e6:.1f} MB, "
          f"{len(index['features'])} features -> {OUT}")


if __name__ == "__main__":
    main()
