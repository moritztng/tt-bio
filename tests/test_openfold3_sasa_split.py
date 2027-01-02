"""The split SASA gives the disorder score of the in-process one, bit for bit. No device."""
import numpy as np
import pytest
import torch

pytest.importorskip("ttnn")
struc = pytest.importorskip("biotite.structure")
from tt_bio import openfold3_fold as F  # noqa: E402
from tt_bio._vendor.openfold3.core.data.resources.residues import MoleculeType  # noqa: E402

ATOMS = {"ALA": ["N", "CA", "C", "O", "CB"], "GLY": ["N", "CA", "C", "O"],
         "LEU": ["N", "CA", "C", "O", "CB", "CG", "CD1", "CD2"]}


def _complex(chains, seed, spread, ligand=True):
    """Chains as a 3.8 A random walk scaled by ``spread``, then one ligand atom."""
    rng = np.random.default_rng(seed)
    rows = []
    for c, n in enumerate(chains):
        ca = np.cumsum(rng.normal(size=(n, 3)) * spread, 0) + 40 * c
        for r in range(n):
            name = list(ATOMS)[rng.integers(3)]
            rows += [(chr(65 + c), r + 1, name, a, MoleculeType.PROTEIN, ca[r] + rng.normal(size=3))
                     for a in ATOMS[name]]
    if ligand:
        rows.append(("Z", 1, "LIG", "C1", MoleculeType.LIGAND, np.zeros(3)))
    a = struc.AtomArray(len(rows))
    a.chain_id, a.res_id, a.res_name, a.atom_name = (np.array([r[i] for r in rows]) for i in range(4))
    a.element = np.array([r[3][0] for r in rows])
    a.set_annotation("molecule_type_id", np.array([int(r[4]) for r in rows]))
    return a, torch.tensor(np.array([r[5] for r in rows]), dtype=torch.float32)


@pytest.fixture(scope="module")
def pool():
    p = F._SasaWorkerPool(4)
    yield p
    p.close()


@pytest.mark.parametrize("chains,seed,spread", [((60,), 0, 1.0), ((40, 33), 1, 2.2), ((30, 30, 31), 2, 1.5), ((90,), 3, 3.0)])
def test_split_matches_in_process(pool, chains, seed, spread):
    a, x = _complex(chains, seed, spread)
    meta = F._sasa_chains_meta(a)
    areas = pool.atom_areas(meta, x.numpy(), 1000)
    b = a.copy()
    b.coord = x.numpy()
    b = b[b.molecule_type_id == MoleculeType.PROTEIN]
    ref = [struc.sasa(c, vdw_radii="ProtOr") for c in struc.chain_iter(b)]
    assert len(ref) == len(areas)
    for r, g in zip(ref, areas):
        assert np.array_equal(r, g, equal_nan=True)
    assert F._disorder_score_split(pool, a, x) == F._disorder_score(a, x)


def test_no_protein_scores_zero(pool):
    a, x = _complex((), 0, 1.0)
    assert F._disorder_score_split(pool, a, x) == F._disorder_score(a, x) == 0.0


def test_dead_worker_falls_back(monkeypatch):
    a, x = _complex((50,), 4, 1.5)
    p = F._SasaWorkerPool(2)
    p._procs[1].kill()
    p._procs[1].wait()
    try:
        for _ in range(2):      # the second call must not read the first one's stale replies
            assert F._disorder_score_split(p, a, x) == F._disorder_score(a, x)
        assert not p._procs
    finally:
        p.close()
