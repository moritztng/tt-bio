"""Merge capture records into state/opendde-v2/goldens/INDEX.json (row opendde-v2-ref). CONFIDENTIAL."""

import json
from pathlib import Path

ROOT = Path.home() / "conf/opendde-v2/ref/goldens"
OUT = ROOT / "INDEX.json"


def main() -> None:
    seen: dict[str, dict] = {}
    for line in (ROOT / "records.jsonl").read_text().splitlines():
        if line.strip():
            rec = json.loads(line)
            seen[rec["path"]] = rec  # last write per file wins
    records = sorted((r for r in seen.values() if Path(r["path"]).exists()),
                     key=lambda r: (r["feature"], r["cls"], r["module"], r["call"], r["seed"]))
    shas = sorted({r["upstream_sha"] for r in records})
    assert len(shas) <= 1, f"captures from more than one upstream sha: {shas}"
    e2e = {}
    for r in records:
        if r["cls"] == "EndToEnd":
            e2e.setdefault(r["feature"], set()).add(r["seed"])
    index = {
        "_note": "Upstream OpenDDE-v2 goldens (CONFIDENTIAL, never in a public repo). Tensors live at "
                 f"{ROOT}; this index carries paths and hashes.",
        "upstream_sha": shas[0] if shas else None,
        "env": "qb2:~/conf/opendde-v2/ref/venv (see state/opendde-v2/REF.md)",
        "count": len(records),
        "bytes": sum(r["bytes"] for r in records),
        "features": sorted({r["feature"] for r in records}),
        "e2e_seeds": {k: sorted(v) for k, v in sorted(e2e.items())},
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
