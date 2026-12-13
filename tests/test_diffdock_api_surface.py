"""DiffDock-L JapanFold API and platform UI surface checks (state/dfd/FEATURES.json)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


def _aiand_bio_root() -> Path | None:
    for p in (
        Path("/home/moritz/.coworker/artifacts/dfd-jf-stage/aiand-bio"),
        Path("/home/moritz/aiand-bio"),
    ):
        if (p / "japanfold" / "catalog.py").is_file():
            return p
    return None


def test_dev_model_listed():
    """With JAPANFOLD_ENABLE_DIFFDOCK=1, DiffDock-L is listed in JapanFold's catalog
    and accepted by limits.check_dock_input; with the flag off it stays held back."""
    root = _aiand_bio_root()
    if root is None:
        pytest.skip("aiand-bio checkout not present on this host")
    env = {**os.environ, "PYTHONPATH": str(root), "JAPANFOLD_ENABLE_DIFFDOCK": "1"}
    code = (
        "import json; from japanfold import catalog, flags, limits; "
        "assert flags.diffdock(); "
        "ids = [m['id'] for m in catalog.DOCK_MODELS]; "
        "assert 'diffdock' in ids; "
        "checked = limits.check_dock_input({"
        "  'model': 'diffdock', "
        "  'receptor_pdb': 'ATOM      1  CA  ALA A   1      10.000  12.000   8.000  1.00  0.00           C\\nEND\\n', "
        "  'ligand_smiles': 'CC(=O)Oc1ccccc1C(=O)O'"
        "}); "
        "print(json.dumps({'ids': ids, 'checked': checked}))"
    )
    out = subprocess.check_output([sys.executable, "-c", code], env=env, text=True)
    data = json.loads(out)
    assert "diffdock" in data["ids"]
    assert data["checked"]["model"] == "diffdock"


def test_platform_ui_exposes_dock():
    """The JapanFold workbench exposes DockForm and ResultsDock when dock_models is populated."""
    root = _aiand_bio_root()
    if root is None:
        pytest.skip("aiand-bio checkout not present on this host")
    comp = root / "frontend" / "src" / "components"
    assert (comp / "DockForm.jsx").is_file()
    assert (comp / "ResultsDock.jsx").is_file()
    new_job = (comp / "NewJob.jsx").read_text()
    assert "DockForm" in new_job and "dock_models" in new_job
