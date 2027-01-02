# Copyright 2026 AlQuraishi Laboratory
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Contains code related to parsing Query objects into AtomArrays and processed reference
molecules.
"""

import contextlib
import dataclasses
import logging
import os
import pickle
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from collections.abc import Iterable
from functools import lru_cache
from typing import NamedTuple

import biotite.structure as struc
import numpy as np
from biotite.interface.rdkit import from_mol, to_mol
from biotite.structure import AtomArray
from biotite.structure.bonds import _connect_inter_residue
from rdkit import Chem

from tt_bio._vendor.openfold3.core.data.pipelines.sample_processing.conformer import (
    ProcessedReferenceMolecule,
)
from tt_bio._vendor.openfold3.core.data.primitives.structure.cleanup import remove_hydrogens
from tt_bio._vendor.openfold3.core.data.primitives.structure.component import set_atomwise_annotation
from tt_bio._vendor.openfold3.core.data.primitives.structure import conformer as conformer_mod
from tt_bio._vendor.openfold3.core.data.primitives.structure.conformer import (
    multistrategy_compute_conformer,
)
from tt_bio._vendor.openfold3.core.data.resources.residues import (
    DNA_RESTYPE_1TO3,
    MOLECULE_TYPE_TO_LEAVING_ATOMS,
    MOLECULE_TYPE_TO_UKNOWN_RESIDUES_3,
    PROTEIN_RESTYPE_1TO3,
    RNA_RESTYPE_1TO3,
    MoleculeType,
)
from tt_bio._vendor.openfold3.projects.of3_all_atom.config.inference_query_format import Query

logger = logging.getLogger(__name__)


class StructureWithReferenceMolecules(NamedTuple):
    """Central object required for structure feature-creation in inference.

    Attributes:
        atom_array (struc.AtomArray):
            AtomArray parsed from the input Query for which coordinates will be
            predicted.
        processed_reference_mols (list[ProcessedReferenceMolecule]):
            List of processed reference molecules (RDKit mol objects with atom names and
            computed conformers) that are required for feature construction.
    """

    atom_array: struc.AtomArray
    processed_reference_mols: list[ProcessedReferenceMolecule]


get_residue_cached = lru_cache(maxsize=500)(struc.info.residue)
"""Cached residue information retrieval from Biotite to speed up preprocessing."""


def get_leaving_atoms(ccd_code: str) -> np.ndarray:
    """Returns the leaving atoms for a given CCD code.

    Args:
        ccd_code (str):
            The CCD code of the residue to get the leaving atoms for.

    Returns:
        np.ndarray:
            An array of leaving atom names for the given CCD code.
    """
    leaving_atom_flag = struc.info.get_from_ccd(
        category_name="chem_comp_atom",
        comp_id=ccd_code,
        column_name="pdbx_leaving_atom_flag",
    ).as_array()
    atom_names = struc.info.get_from_ccd(
        category_name="chem_comp_atom",
        comp_id=ccd_code,
        column_name="atom_id",
    ).as_array()

    leaving_atoms = atom_names[leaving_atom_flag == "Y"]

    return leaving_atoms


def atom_array_from_ccd_code(
    ccd_code: str,
    chain_id: str,
    res_id: int = 1,
    molecule_type: MoleculeType | None = None,
) -> AtomArray:
    """Creates an AtomArray from a CCD code.

    Fetches the residue information from Biotite and constructs an AtomArray with the
    specified chain ID, residue ID, and molecule type.

    Args:
        ccd_code (str):
            The CCD code of the residue to create the AtomArray from.
        chain_id (str):
            The chain ID to assign to the created AtomArray.
        res_id (int):
            The residue ID to assign to the created AtomArray. Defaults to 1.
        molecule_type (MoleculeType | None):
            The MoleculeType of the molecule. If None, no molecule type annotation will
            be set. Defaults to None.
    """
    res_array = get_residue_cached(ccd_code)
    res_array = remove_hydrogens(res_array)

    res_array.res_id[:] = res_id
    res_array.chain_id[:] = chain_id

    if molecule_type is not None:
        res_array.set_annotation(
            "molecule_type_id", np.repeat(molecule_type, len(res_array))
        )

    return res_array


class _ResidueType(NamedTuple):
    """What every polymer residue of one CCD type shares (see ``_residue_type``)."""

    heavy: AtomArray      # hydrogen-free, leaving atoms included: the reference conformer's atoms
    kept: AtomArray       # without the leaving atoms and without bonds: the structure's atoms
    bonds: np.ndarray     # [n_bond, 3] intra-residue bonds of ``kept``
    has_leaving: bool
    blob: bytes           # ``heavy`` pickled: what a job ships to a worker process


@lru_cache(maxsize=500)
def _residue_type(
    ccd_code: str, leaving_atoms: tuple[str, ...], molecule_type: MoleculeType
) -> _ResidueType:
    """A polymer residue type's atoms and bonds, built once per process.

    They depend on the CCD entry alone: only ``res_id`` and ``chain_id`` differ between two
    residues of a type. Read only; ``_residue_array`` hands out a residue's own copy.
    """
    heavy = atom_array_from_ccd_code(ccd_code, chain_id="", molecule_type=molecule_type)
    leaving = np.isin(heavy.atom_name, leaving_atoms)
    kept = heavy[~leaving]
    bonds = struc.connect_via_residue_names(kept, inter_residue=False).as_array()
    kept.bonds = None
    return _ResidueType(heavy, kept, bonds, bool(leaving.any()), pickle.dumps(heavy))


# A worker process reads a type's atoms from the job, never from the CCD: loading that takes each
# worker over a second and its own copy of the dictionary.
_unpickled_residue = lru_cache(maxsize=500)(pickle.loads)


def _residue_array(heavy: AtomArray, chain_id: str, res_id: int) -> AtomArray:
    """``atom_array_from_ccd_code`` of a polymer residue, from its type's ``heavy``."""
    arr = heavy.copy()
    arr.res_id[:] = res_id
    arr.chain_id[:] = chain_id
    return arr


def _tile(sizes: np.ndarray, which: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rows of a concatenated per-type table that spell out residues of types ``which``.

    ``sizes`` is each type's row count. Returns (row index, row count per residue).
    """
    n = sizes[which]
    starts = (np.cumsum(sizes) - sizes)[which]
    return np.arange(n.sum()) + np.repeat(starts - (np.cumsum(n) - n), n), n


def _polymer_atom_array(types: list[_ResidueType], which: np.ndarray, chain_id: str) -> AtomArray:
    """The polymer whose residue i (numbered from 1) is of type ``types[which[i]]``.

    Equal to concatenating the residues' arrays and calling
    ``connect_via_residue_names`` on the result, without a per-residue array or bond loop.
    """
    rows, n_atoms = _tile(np.array([len(t.kept) for t in types]), which)
    atom_array = struc.concatenate([t.kept for t in types])[rows]
    atom_array.res_id[:] = np.repeat(np.arange(1, len(which) + 1), n_atoms)
    atom_array.chain_id[:] = chain_id

    first_atom = np.cumsum(n_atoms) - n_atoms
    rows, n_bonds = _tile(np.array([len(t.bonds) for t in types]), which)
    bonds = np.concatenate([t.bonds for t in types])[rows]
    bonds[:, :2] += np.repeat(first_atom, n_bonds)[:, None].astype(bonds.dtype)
    atom_array.bonds = struc.BondList(len(atom_array), bonds).merge(
        _connect_inter_residue(atom_array, struc.get_residue_starts(atom_array, add_exclusive_stop=True)))
    return atom_array


def atom_array_from_mol(
    mol: Chem.Mol,
    atom_names: Iterable[str],
    chain_id: str,
    molecule_type: MoleculeType = MoleculeType.LIGAND,
    res_id: int = 1,
    res_name: str = "LIG",
) -> AtomArray:
    """Creates an AtomArray from an RDKit mol object.

    Args:
        mol (Chem.Mol):
            The RDKit molecule to create the AtomArray from.
        atom_names (Iterable[str]):
            Iterable of atom names to set in the AtomArray.
        chain_id (str):
            The chain ID to assign to the created AtomArray.
        molecule_type (MoleculeType):
            The MoleculeType of the molecule. Defaults to MoleculeType.LIGAND.
        res_id (int):
            The residue ID to assign to the created AtomArray. Defaults to 1.
        res_name (str):
            The residue name to assign to the created AtomArray. Defaults to "LIG".

    Returns:
        AtomArray:
            An AtomArray containing the atoms from the RDKit mol with the specified atom
            names, chain ID, residue ID, and residue name, and molecule type. The order
            of atoms in the AtomArray will match the order of atom names provided.
    """
    atom_array = from_mol(mol, conformer_id=0, add_hydrogen=False)

    # Set global annotations
    atom_array.chain_id[:] = chain_id
    atom_array.hetero[:] = True
    atom_array.res_id[:] = res_id
    atom_array.set_annotation(
        "molecule_type_id", np.repeat(molecule_type, len(atom_array))
    )

    # Set specific annotations
    atom_array.set_annotation("res_name", np.repeat(res_name, len(atom_array)))
    atom_array.set_annotation("atom_name", atom_names)

    return atom_array


# Residues whose reference conformer is computed concurrently. Every conformer is still
# computed -- this changes WHERE the work runs, not what it produces, so it is bit-exact
# whenever no residue redraws its seed (0 of 512 on the page fixture, and on any
# all-canonical protein). 0 keeps the sequential path. 24 is where the scaling stops on a
# 32-core host; a smaller box gets its own core count.
CONFORMER_THREADS = min(24, os.cpu_count() or 1)
# Template jobs (every canonical residue) go to worker PROCESSES. A thread pool is held to
# the GIL: each residue carries 0.6-0.9 ms of python (mol copy, residue info, AddHs, the
# timed embed hand-off, the annotations) around a 2-3 ms ETKDG embed, so 512 residues
# never got under ~0.4 s on a 32-core p150a host however many threads ran. Workers fork
# from a forkserver that preloaded this module, so each one costs its unshared pages only.
# Starting them takes ~1 s, so the first build of a process runs on threads and starts the
# workers in the background; later builds use them. They pay only on a wide host: on qb1
# (EPYC 8124P, 32 threads) the 512-residue build went 0.51 -> 0.28 s, on pc (12 threads) it
# broke even and on qb2 (Ryzen 9700X, 16 threads) the paired fold A/B read ~0.1 s slower. So
# they start only when this process's share of the host (OMP_NUM_THREADS, which tt-bio sets
# per worker: runtime.host_thread_cap) is 24 threads or more; 32 serving workers on a
# 64-thread Galaxy host get 2 each and stay on threads. 0 keeps everything on threads; so
# does any failure to start or run the pool.
def _host_share() -> int:
    first = os.environ.get("OMP_NUM_THREADS", "").split(",")[0].strip()  # may be a nested list
    return int(first) if first.isdigit() and int(first) > 0 else (os.cpu_count() or 1)


CONFORMER_PROCS = min(16, _host_share() // 2) if _host_share() >= 24 else 0
# One pool for the process: starting 24 threads per fold cost 0.2 s on a loaded 32-core host.
_CONFORMER_POOL = None
_CONFORMER_PROCS_POOL = None   # set once every worker process runs
_PROCS_STARTER = None          # the thread that starts them, once per process

# A build running BESIDE another job's fold (the serving path's one-slot prefetch) has that whole
# fold to finish in, so it must not take cores from the thread dispatching the fold. 24 conformer
# threads beside a fold cost that fold 0.7-1.6 s on a 64-thread Galaxy host, which is more than
# featurizing ahead saves. Thread-local, so only the prefetching thread is capped and a foreground
# build is untouched. Every conformer is still computed from its own seed in residue order: this
# changes WHERE the work runs, not what it produces.
_BACKGROUND = threading.local()


def building_in_background() -> bool:
    return getattr(_BACKGROUND, "on", False)


@contextlib.contextmanager
def background_build():
    """Build this thread's reference conformers on one core, for work hidden behind a fold."""
    _BACKGROUND.on = True
    try:
        yield
    finally:
        _BACKGROUND.on = False


def _drop_conformer_pool():
    # A forked child inherits the pools' objects but none of their threads or processes.
    global _CONFORMER_POOL, _CONFORMER_PROCS_POOL, _PROCS_STARTER
    _CONFORMER_POOL = _CONFORMER_PROCS_POOL = _PROCS_STARTER = None


os.register_at_fork(after_in_child=_drop_conformer_pool)


def _template_job(chunk):
    """Reference molecules of a chunk of residues, in a worker process, from type templates."""
    out = []
    for seed, blob, chain_id, res_id, leaving, key in chunk:
        conformer_mod.pool_seed(seed)
        arr = _residue_array(_unpickled_residue(blob), chain_id, res_id)
        out.append(_processed_reference_molecule_from_template(
            _reference_mol_template(arr, key), arr, leaving, key))
    return out


def _procs_init(owner=None):
    # A pickled Mol carries atom properties only when asked to (the annot_* properties are
    # features: atom names, used-atom mask), and its coordinates as float32 unless asked
    # for doubles.
    Chem.SetDefaultPickleProperties(Chem.PropertyPickleOptions.AllProps
                                    | Chem.PropertyPickleOptions.CoordsAsDouble)
    if owner:
        # These workers are children of the forkserver, not of the process that uses them, so
        # nothing tells them when it dies. They used to outlive it: every `tt-bio predict --model
        # openfold3` on a host where a worker gets >= 24 threads (one or two cards of a 64-thread
        # box) left a forkserver, 16 of these and a resource tracker behind, holding each other's
        # pipes open forever (and the caller's stdout, so `predict ... | tee log` never returned).
        def _watch():
            while True:
                time.sleep(2.0)
                try:
                    os.kill(owner, 0)
                except ProcessLookupError:
                    os._exit(0)
                except PermissionError:
                    pass
        threading.Thread(target=_watch, daemon=True, name="of3-conformer-owner").start()


def _stop_procs(pool):
    """At the owner's exit: stop the pool's processes and the forkserver that made them."""
    procs = list((getattr(pool, "_processes", None) or {}).values())
    try:
        pool.shutdown(wait=False, cancel_futures=True)
    except Exception:
        pass
    for p in procs:
        try:
            p.terminate()
        except Exception:
            pass
    try:
        from multiprocessing import forkserver
        forkserver._forkserver._stop()
    except Exception:
        pass


def _start_procs():
    global _CONFORMER_PROCS_POOL
    import multiprocessing as mp
    import sys, time, types
    from concurrent.futures import ProcessPoolExecutor
    ctx = mp.get_context("forkserver")
    ctx.set_forkserver_preload([__name__])
    pool = ProcessPoolExecutor(CONFORMER_PROCS, mp_context=ctx, initializer=_procs_init,
                               initargs=(os.getpid(),))
    import atexit
    atexit.register(_stop_procs, pool)
    # submit() starts a worker whenever none is idle, so tasks that outlast the submits start
    # all of them now and none later. A started worker re-imports the caller's __main__
    # unless there is none to import, and an unguarded script (a perf harness) would run
    # again in every worker, device open and all. The workers need only this module.
    main = sys.modules["__main__"]
    sys.modules["__main__"] = types.ModuleType("__main__")
    try:
        for _ in range(4):
            busy = [pool.submit(time.sleep, 0.5) for _ in range(CONFORMER_PROCS)]
            if len(pool._processes) >= CONFORMER_PROCS:
                break
    finally:
        sys.modules["__main__"] = main
    for f in busy:
        f.result()
    _CONFORMER_PROCS_POOL = pool


def _starting_procs():
    try:
        _start_procs()
    except Exception as e:  # no children allowed here, ...
        logger.warning(f"conformer worker processes unavailable, using threads: {e!r}")


def start_conformer_processes(wait: bool = False) -> bool:
    """Start the conformer worker processes in the background, once per process.

    Returns whether they run; ``wait`` blocks until the start has finished.
    """
    global _PROCS_STARTER
    if CONFORMER_PROCS > 1 and _PROCS_STARTER is None:
        _PROCS_STARTER = threading.Thread(target=_starting_procs, daemon=True,
                                          name="of3-conformer-procs")
        _PROCS_STARTER.start()
    if wait and _PROCS_STARTER is not None:
        _PROCS_STARTER.join()
    return _CONFORMER_PROCS_POOL is not None


class _PooledReferenceMolecules:
    """The residues' reference molecules, computed concurrently as the residue loop adds them.

    Seeds are drawn in residue order as residues are added, so residue i embeds with exactly
    the seed the sequential loop would have drawn for it, and a retry inside residue i draws
    from that seed's own stream. No residue can reach another's seed, so the pooled result
    is the sequential result. Template jobs go to the worker processes, once they run, in
    chunks while the loop is still building the next residues; otherwise every job goes to
    the thread pool at the end.
    """

    CHUNK = 8

    def __init__(self, threads_only: bool = False):
        self.jobs, self.seeds, self.futures, self.pending = [], [], [], []
        self.procs = (not threads_only and not building_in_background()
                      and CONFORMER_PROCS > 1 and start_conformer_processes())

    def add(self, residue_type, chain_id, res_id, leaving, key):
        seed = random.randint(0, 10**9)
        self.jobs.append((residue_type.heavy, chain_id, res_id, leaving, key))
        self.seeds.append(seed)
        if key is None:
            self.procs = False
        if self.procs:
            self.pending.append((seed, residue_type.blob, chain_id, res_id, leaving, key))
            if len(self.pending) == self.CHUNK:
                self._flush()

    def running(self) -> bool:
        """Submit what is left; whether every job is with the worker processes, off this GIL."""
        if self.procs and self.pending:
            self._flush()
        return self.procs

    def _flush(self):
        global _CONFORMER_PROCS_POOL
        try:
            self.futures.append(_CONFORMER_PROCS_POOL.submit(_template_job, self.pending))
        except Exception as e:  # a worker died, ...
            logger.warning(f"conformer worker processes failed, using threads: {e!r}")
            _CONFORMER_PROCS_POOL = None
            self.procs = False
        self.pending = []

    def results(self) -> list:
        global _CONFORMER_POOL, _CONFORMER_PROCS_POOL
        if self.procs:
            if self.pending:
                self._flush()
            try:
                return [m for f in self.futures for m in f.result()]
            except Exception as e:  # a worker died, ...
                logger.warning(f"conformer worker processes failed, using threads: {e!r}")
                _CONFORMER_PROCS_POOL = None
        for f in self.futures:
            f.cancel()

        def one(i):
            conformer_mod.pool_seed(self.seeds[i])
            heavy, chain_id, res_id, leaving, key = self.jobs[i]
            arr = _residue_array(heavy, chain_id, res_id)
            if key is not None:
                return _processed_reference_molecule_from_template(
                    _reference_mol_template(arr, key), arr, leaving, key)
            return processed_reference_molecule_from_atom_array(arr, atoms_to_mask=leaving)

        if building_in_background():
            return [one(i) for i in range(len(self.jobs))]
        if _CONFORMER_POOL is None:
            _CONFORMER_POOL = ThreadPoolExecutor(max_workers=CONFORMER_THREADS,
                                                 thread_name_prefix="of3-conformer")
        return list(_CONFORMER_POOL.map(one, range(len(self.jobs))))


def resolve_reference_mols(mols: list) -> list[ProcessedReferenceMolecule]:
    """Wait for the reference molecules a ``defer=True`` build left with the workers."""
    return [m for part in mols
            for m in (part.results() if isinstance(part, _PooledReferenceMolecules) else [part])]


# One reference conformer per residue TYPE instead of one per residue. A 512-residue
# protein draws on about 20 types, and each conformer costs an RDKit ETKDG embedding
# (3.2 ms) plus a biotite -> rdkit conversion and a sanitize.
#
# NOT bit-exact, and it cannot be: `_compute_conformer` draws
# `strategy.randomSeed = random.randint(0, 10**9)` per call, so today every one of the
# 512 residues gets its own randomly seeded conformer and two ALA residues in the same
# chain do not carry the same reference geometry. Serving them from one cached embedding
# changes ref_pos, which is a model input. Off by default; the caller turns it on (the
# OpenFold3 `ref_memo` lever). The cache lives for one structure_with_ref_mols_from_query
# call, so a fold's conformers depend on its own input and seed, never on what the
# process folded before.
REF_MOL_MEMO = False
_REF_MOL_CACHE: dict = {}


def _memo_processed_reference_molecule(res_array, leaving_atoms, key):
    """``processed_reference_molecule_from_atom_array`` memoised on the residue type."""
    hit = _REF_MOL_CACHE.get(key)
    if hit is None:
        hit = processed_reference_molecule_from_atom_array(
            res_array, atoms_to_mask=leaving_atoms)
        _REF_MOL_CACHE[key] = hit
    return _memo_copy(hit)


def _memo_copy(hit):
    """A copy of a memoised molecule for one residue: the caller owns the molecule and the
    pipeline sets atom-wise annotations on it downstream."""
    import copy as _copy
    return dataclasses.replace(
        hit, mol=Chem.Mol(hit.mol),
        in_crop_mask=np.array(hit.in_crop_mask, copy=True),
        permutations=None if hit.permutations is None
        else [np.array(p, copy=True) for p in hit.permutations],
        component_id=_copy.copy(hit.component_id))


# The sanitized, conformer-less RDKit mol of a polymer residue TYPE. Building it (biotite
# to_mol + sanitize, 0.35 ms of GIL-held python) depends only on the CCD entry, never on
# the seed, so it is done once per type and every residue embeds a copy with its own seed.
# Unlike REF_MOL_MEMO this is bit-exact: each residue still gets its own embedding. The
# copy carries the template's residue number and chain in its PDB residue info, so those
# are rewritten per residue to keep the mol identical to a freshly converted one.
REF_MOL_TEMPLATES = True
_REF_MOL_TEMPLATES: dict = {}


def _reference_mol_template(atom_array: struc.AtomArray, key) -> Chem.Mol:
    template = _REF_MOL_TEMPLATES.get(key)
    if template is None:
        template = to_mol(atom_array, kekulize=True)
        Chem.SanitizeMol(template)
        # Ligands take AssignStereochemistryFrom3D, which reads the residue's own coords.
        assert not np.all(atom_array.molecule_type_id == MoleculeType.LIGAND)
        template.RemoveConformer(0)
        _REF_MOL_TEMPLATES[key] = template
    return template


def _processed_reference_molecule_from_template(
    template: Chem.Mol, atom_array: struc.AtomArray, atoms_to_mask: Iterable[str], key
) -> ProcessedReferenceMolecule:
    """``processed_reference_molecule_from_atom_array`` on a copy of the type template.

    The result names its type (``type_key``), so the featurizer reads the columns that
    every residue of the type shares once."""
    atom_mask = ~np.isin(atom_array.atom_name, atoms_to_mask)
    mol = Chem.Mol(template)
    res_id = atom_array.res_id[0].item()
    chain_id = atom_array.chain_id[0].item()
    for atom in mol.GetAtoms():
        info = atom.GetPDBResidueInfo()
        info.SetResidueNumber(res_id)
        info.SetChainId(chain_id)
        atom.SetMonomerInfo(info)
    ref = processed_reference_molecule_from_mol(
        mol=mol,
        atom_names=atom_array.atom_name,
        atom_mask=atom_mask,
    )
    ref.type_key = key
    return ref


def processed_reference_molecule_from_atom_array(
    atom_array: struc.AtomArray,
    atoms_to_mask: Iterable[str] = None,
) -> ProcessedReferenceMolecule:
    """Creates a processed reference molecule from an AtomArray.

    Args:
        atom_array (struc.AtomArray):
            The AtomArray to create the processed reference molecule from. Atom names of
            the processed reference molecule will be set to the atom names of the
            AtomArray.
        atoms_to_mask (Iterable[str] | None):
            Optional iterable of atom names to mask in the processed reference molecule.
            If provided, these atoms will not be included in the final structure, but
            will still be part of the RDKit mol object to retain chemical validity and
            generate the correct conformer. If None, which is the default, no atoms will
            be masked.

    Returns:
        ProcessedReferenceMolecule:
            A processed reference molecule containing the RDKit mol with a computed
            conformer and the atom mask.
    """
    # Mask certain atoms that should not be present in the final structure
    if atoms_to_mask is not None:
        atom_mask = ~np.isin(atom_array.atom_name, atoms_to_mask)
    else:
        atom_mask = np.ones(len(atom_array), dtype=bool)

    # Convert to RDKit mol
    mol = to_mol(atom_array, kekulize=True)
    Chem.SanitizeMol(mol)
    # A ligand's stereo lives ONLY in the 3D coordinates here, and RemoveConformer below
    # throws them away, so without this the mol handed to the conformer generator has no
    # chiral tags at all and ETKDG picks a handedness per centre at random. Measured on
    # the CCD ligands tt-bio ships: SB3, SAH and ATP came out with every centre
    # unassigned and several inverted against upstream. Polymer residues never take this
    # branch (their molecule_type_id is not LIGAND), so preview2 is unaffected.
    if np.all(atom_array.molecule_type_id == MoleculeType.LIGAND):
        Chem.AssignStereochemistryFrom3D(mol)
    mol.RemoveConformer(0)

    return processed_reference_molecule_from_mol(
        mol=mol,
        atom_names=atom_array.atom_name,
        atom_mask=atom_mask,
    )


def processed_reference_molecule_from_mol(
    mol: Chem.Mol,
    atom_names: Iterable[str] | None = None,
    atom_mask: np.ndarray | None = None,
) -> ProcessedReferenceMolecule:
    """Creates a processed reference molecule from an RDKit mol object.

    Args:
        mol (Chem.Mol):
            The RDKit molecule to create the processed reference molecule from.
        atom_names (Iterable[str] | None):
            Optional atom names to set for the atoms in the RDKit mol. If None, the atom
            names will be set to a simple pattern like C1, C2, N1, N2, etc.
        atom_mask (np.ndarray | None):
            Optional mask for atoms in the processed reference molecule that should not
            be included in the feature creation, e.g. leaving atoms. Those atoms will
            still be part of the rdkit.Mol object to retain chemical validity of the
            molecule and generate the correct conformer. If None, which is the default,
            no atoms will be masked.

    Returns:
        ProcessedReferenceMolecule:
            A processed reference molecule containing the RDKit mol with a computed
            conformer and the atom mask.
    """
    # Compute conformer (note that we call this before creating the annotations, as this
    # function will remove all hydrogens in the input mol and can therefore change the
    # mask length)
    result = multistrategy_compute_conformer(
        mol, remove_hs=True, timeouts={"default": 120, "random_init": 120}
    )
    mol, conf_id = result.mol, result.conf_id
    assert conf_id == 0

    # Assume all atoms are in the structure if no special mask is given
    if atom_mask is None:
        atom_mask = np.ones(mol.GetNumAtoms(), dtype=bool)

    # Set atom names if provided, otherwise renumber to C1, C2, N1, N2, etc.
    if atom_names is not None:
        mol = set_atomwise_annotation(mol, "atom_name", atom_names)
    else:
        # `create_atom_names` currently requires an AtomArray, so make one first
        # See https://github.com/biotite-dev/biotite/issues/915 for more context
        temp_struc = from_mol(mol, conformer_id=0, add_hydrogen=False)
        atom_names = struc.create_atom_names(temp_struc)
        mol = set_atomwise_annotation(mol, "atom_name", atom_names)
        del temp_struc

    # This is a different mask only required for fallback conformers in the training
    # script where some coordinates are not defined
    mol = set_atomwise_annotation(mol, "used_atom_mask", [True] * mol.GetNumAtoms())

    return ProcessedReferenceMolecule(
        mol=mol,
        in_crop_mask=atom_mask,
        permutations=None,
    )


def structure_with_ref_mols_from_sequence(
    sequence: str,
    poly_type: MoleculeType,
    chain_id: str,
    non_canonical_residues: dict[int, str] | None = None,
    defer: bool = False,
) -> StructureWithReferenceMolecules:
    """Builds an AtomArray and processed reference molecules from a sequence.

    Will read the entire sequence into an AtomArray and create reference molecule
    objects with separate conformers for each residue. Currently only supports standard
    residues, any non-canonical residue will be treated as an unknown residue.

    Args:
        sequence (str):
            The sequence of the polymeric molecule as a string of 1-letter residue
            codes.
        poly_type (MoleculeType):
            The MoleculeType of the polymeric molecule. Should be one of
            MoleculeType.PROTEIN, MoleculeType.DNA, or MoleculeType.RNA.
        chain_id (str):
            The chain ID to assign to the created AtomArray.
        non_canonical_residues (dict[int, str] | None):
            A dictionary mapping residue IDs to non-canonical residue names. Defaults to
            None.
        defer (bool):
            Do not wait for conformers the worker processes are computing; the caller
            passes the returned molecules through ``resolve_reference_mols``.

    Returns:
        StructureWithReferenceMolecules:
            A named tuple containing the AtomArray and a list of processed reference
            molecules, each corresponding to a residue in the sequence.
    """
    if non_canonical_residues is None:
        non_canonical_residues = {}

    # Figure out 3-letter code mapping
    match poly_type:
        case MoleculeType.PROTEIN:
            resname_1_to_3 = PROTEIN_RESTYPE_1TO3
        case MoleculeType.DNA:
            resname_1_to_3 = DNA_RESTYPE_1TO3
        case MoleculeType.RNA:
            resname_1_to_3 = RNA_RESTYPE_1TO3
        case _:
            raise ValueError(f"Unsupported molecule type: {poly_type}")

    # Figure out the unknown residue 3-letter identifier and leaving atom names
    unk_res = MOLECULE_TYPE_TO_UKNOWN_RESIDUES_3[poly_type]
    base_leaving_atoms = MOLECULE_TYPE_TO_LEAVING_ATOMS[poly_type]

    types: dict[tuple, int] = {}   # (CCD code, leaving atoms) -> index of the residue type
    which = []                     # each residue's type
    processed_reference_mols = []
    # Memoised, only the first residue of each type is a job. About 20 embeds are not worth a
    # trip to the worker processes, so they stay on threads. Seeds are drawn in the order the
    # sequential memo draws them, so the conformers are the same.
    pool_jobs = (_PooledReferenceMolecules(threads_only=REF_MOL_MEMO)
                 if CONFORMER_THREADS > 0 else None)
    memo_keys = []                 # each residue's _REF_MOL_CACHE key (pooled memo only)
    memo_new: dict[tuple, None] = {}   # the keys this chain adds, in job order

    for res_id, resname_1 in enumerate(sequence, start=1):
        # Swap to non-standard residue if necessary
        if res_id in non_canonical_residues:
            resname_3 = non_canonical_residues[res_id]
            leaving_atoms = get_leaving_atoms(resname_3)

            if len(leaving_atoms) == 0:
                logger.warning(
                    f"Non-canonical residue {resname_3} at position {res_id} has no "
                    "leaving atoms defined. Using default leaving atoms."
                )
                leaving_atoms = base_leaving_atoms

        else:
            leaving_atoms = base_leaving_atoms

            # Get 3-letter code of standard residue
            if resname_1 in resname_1_to_3:
                resname_3 = resname_1_to_3[resname_1]

            # Set unknown placeholder residue
            else:
                logger.warning(
                    f"Unknown residue {resname_1} at position {res_id} in sequence. "
                    f"Using placeholder residue {unk_res}."
                )
                resname_3 = unk_res

        # The residue's type carries its atoms and bonds; the array is assembled below
        leaving_atoms = tuple(leaving_atoms)
        type_id = (resname_3, leaving_atoms)
        which.append(types.setdefault(type_id, len(types)))
        residue_type = _residue_type(resname_3, leaving_atoms, poly_type)

        # Parse into RDKit mol and compute conformer
        fresh = pool_jobs is not None
        if fresh and REF_MOL_MEMO:
            key = (resname_3, leaving_atoms, poly_type)
            memo_keys.append(key)
            fresh = key not in _REF_MOL_CACHE and key not in memo_new
            if fresh:
                memo_new[key] = None
        if fresh:
            # The type's template is built where the job runs (and cached there), so a
            # process job ships its key, not a Mol.
            pool_jobs.add(residue_type, chain_id, res_id, leaving_atoms,
                          (resname_3, poly_type) if REF_MOL_TEMPLATES else None)
        elif pool_jobs is None:
            res_array = _residue_array(residue_type.heavy, chain_id, res_id)
            if REF_MOL_MEMO:
                processed_ref_mol = _memo_processed_reference_molecule(
                    res_array, leaving_atoms, (resname_3, leaving_atoms, poly_type))
            else:
                processed_ref_mol = processed_reference_molecule_from_atom_array(
                    res_array, atoms_to_mask=leaving_atoms
                )
            processed_reference_mols.append(processed_ref_mol)

        if not residue_type.has_leaving:
            logger.warning(
                f"Residue {resname_3} at position {res_id} has no leaving atoms to "
                "remove. This could cause issues with incorrect polymer linkage."
            )

    atom_array = _polymer_atom_array(
        [_residue_type(*t, poly_type) for t in types], np.array(which), chain_id)

    # Force coordinates to 0 for consistency
    atom_array.coord[:] = 0.0

    # Process jobs already run beside the loop; thread jobs start only now, because threads
    # overlapping the loop fought it for the GIL and made the build 0.1 s slower on pc.
    if pool_jobs is not None and REF_MOL_MEMO:
        _REF_MOL_CACHE.update(zip(memo_new, pool_jobs.results(), strict=True))
        processed_reference_mols = [_memo_copy(_REF_MOL_CACHE[k]) for k in memo_keys]
    elif pool_jobs is not None:
        processed_reference_mols = (
            [pool_jobs] if defer and pool_jobs.running() else pool_jobs.results())
    return StructureWithReferenceMolecules(
        atom_array=atom_array,
        processed_reference_mols=processed_reference_mols,
    )


def structure_with_ref_mol_from_mol(
    mol: Chem.Mol,
    chain_id: str,
    atom_mask: np.ndarray | None = None,
    res_name: str = "LIG",
) -> StructureWithReferenceMolecules:
    """Creates a single AtomArray and processed reference molecule from an RDKit mol.

    Args:
        mol (Chem.Mol):
            The RDKit molecule to create the AtomArray and processed reference molecule
            from.
        chain_id (str):
            The chain ID to assign to the created AtomArray.
        atom_mask (np.ndarray | None):
            Optional mask for atoms to include in the processed reference molecule. If
            None, all atoms will be included.
        res_name (str):
            The residue name to assign to the created AtomArray. Defaults to "LIG".
    Returns:
        StructureWithReferenceMolecules:
            A named tuple containing the AtomArray and a list with a single processed
            reference molecule. The residue ID will be set to 1.
    """

    # Build the ligand molecule
    proc_ref_mol = processed_reference_molecule_from_mol(mol, atom_mask=atom_mask)

    # Get the processed mol that now will have a computed conformer
    mol = proc_ref_mol.mol

    # Retrieve atom names from special annotation in the reference mol
    atom_names = [atom.GetProp("annot_atom_name") for atom in mol.GetAtoms()]

    # Convert to AtomArray
    atom_array = atom_array_from_mol(
        mol, atom_names=atom_names, chain_id=chain_id, res_name=res_name
    )

    # Force coordinates to 0 for consistency
    atom_array.coord[:] = 0.0

    return StructureWithReferenceMolecules(
        atom_array=atom_array, processed_reference_mols=[proc_ref_mol]
    )


def structure_with_ref_mol_from_ccd_code(
    ccd_code: str,
    chain_id: str,
) -> StructureWithReferenceMolecules:
    """Creates a single AtomArray and processed reference molecule from a CCD code.

    Args:
        ccd_code (str):
            The CCD code of the molecule to create.
        chain_id (str):
            The chain ID to assign to the created AtomArray.

    Returns:
        StructureWithReferenceMolecules:
            A named tuple containing the AtomArray and a list with a single processed
            reference molecule. The residue ID will be set to 1.
    """

    # Build ligand AtomArray
    atom_array = atom_array_from_ccd_code(
        ccd_code,
        chain_id=chain_id,
        res_id=1,
        molecule_type=MoleculeType.LIGAND,
    )

    # Get processed reference molecule
    proc_ref_mol = processed_reference_molecule_from_atom_array(atom_array)

    # Force coordinates to 0 for consistency
    atom_array.coord[:] = 0.0

    return StructureWithReferenceMolecules(
        atom_array=atom_array, processed_reference_mols=[proc_ref_mol]
    )


def structure_with_ref_mol_from_smiles(
    smiles: str,
    chain_id: str,
    res_name: str = "LIG",
) -> StructureWithReferenceMolecules:
    """Creates a single AtomArray and processed ref molecule from a SMILES string.

    Args:
        smiles (str):
            The SMILES string of the molecule to create.
        chain_id (str):
            The chain ID to assign to the created AtomArray.
        res_name (str):
            The residue name to assign to the created AtomArray. Defaults to "LIG".

    Returns:
        StructureWithReferenceMolecules:
            A named tuple containing the AtomArray and a list with a single processed
            reference molecule. The residue ID will be set to 1. Atom names of the
            molecule will be set to follow the pattern C1, C2, N1, N2, etc.
    """
    mol = Chem.MolFromSmiles(smiles)

    return structure_with_ref_mol_from_mol(
        mol,
        chain_id=chain_id,
        res_name=res_name,
    )


def structure_with_ref_mols_from_query(
    query: Query, defer: bool = False
) -> StructureWithReferenceMolecules:
    """Builds an AtomArray and processed reference molecules from a Query object.

    Parses the Query object into a full AtomArray and processed reference molecules
    (RDKit mol objects with atom names and computed conformers).

    The returned AtomArray follows the chain IDs given in the Query object. If a chain
    specifies multiple chain IDs, repeated identical chains with those IDs will be
    constructed and given the same entity ID.

    Residue names will be inferred from the sequence or CCD codes. If a ligand is
    specified through a SMILES string, it will be named as "LIG".

    Args:
        query (Query):
            The Query object containing the chains to construct the structure from.
        defer (bool):
            As in ``structure_with_ref_mols_from_sequence``. Every chain's conformers then
            compute at once, beside whatever the caller does next.

    Returns:
        StructureWithReferenceMolecules:
            A named tuple containing the AtomArray and a list of processed reference
            molecules.
    """
    # Initialize eventually returned objects
    atom_array = None
    processed_reference_mols: list[ProcessedReferenceMolecule] = []
    _REF_MOL_CACHE.clear()

    # Create entity mapping
    all_entities = set()
    for chain in query.chains:
        if chain.sequence is not None:
            all_entities.add(chain.sequence)
        elif chain.ccd_codes is not None:
            for ccd in chain.ccd_codes:
                all_entities.add(ccd)
        elif chain.smiles is not None:
            all_entities.add(chain.smiles)
    all_entities = sorted(all_entities)
    entity_to_id = {e: i + 1 for i, e in enumerate(all_entities)}

    # Create smiles->comp ID mapping to allow for distinguishing different ligands
    # specified by smiles
    all_smiles = set()
    for chain in query.chains:
        if chain.smiles is not None:
            all_smiles.add(chain.smiles)
    if len(all_smiles) > 0:
        all_smiles = sorted(all_smiles)
        smiles_to_comp_id = {s: f"LIG{i}" for i, s in enumerate(all_smiles)}
    else:
        smiles_to_comp_id = {}

    # Build the structure segment-wise from all chains in the query.
    for chain in query.chains:
        for chain_id in chain.chain_ids:
            match chain.molecule_type:
                # Build polymeric segment
                case MoleculeType.PROTEIN | MoleculeType.DNA | MoleculeType.RNA:
                    segment_atom_array, segment_ref_mols = (
                        structure_with_ref_mols_from_sequence(
                            sequence=chain.sequence,
                            poly_type=chain.molecule_type,
                            chain_id=chain_id,
                            non_canonical_residues=chain.non_canonical_residues,
                            defer=defer,
                        )
                    )
                    representation = chain.sequence

                # Build ligand molecule
                case MoleculeType.LIGAND:
                    # Build ligand from SMILES
                    if chain.smiles is not None:
                        segment_atom_array, segment_ref_mols = (
                            structure_with_ref_mol_from_smiles(
                                smiles=chain.smiles,
                                chain_id=chain_id,
                                res_name=smiles_to_comp_id[chain.smiles],
                            )
                        )
                        representation = chain.smiles

                    # Build ligand from CCD code
                    elif chain.ccd_codes is not None:
                        # TODO: add multi-residue ligand support
                        if len(chain.ccd_codes) > 1:
                            raise NotImplementedError(
                                "Multiple CCD codes for a single chain are not yet "
                                "supported."
                            )

                        segment_atom_array, segment_ref_mols = (
                            structure_with_ref_mol_from_ccd_code(
                                ccd_code=chain.ccd_codes[0],
                                chain_id=chain_id,
                            )
                        )
                        representation = chain.ccd_codes[0]

                    # Build ligand from SDF file
                    elif chain.sdf_file_path is not None:
                        # TODO: add SDF support
                        raise NotImplementedError(
                            "SDF format for ligands is not yet supported."
                        )

                    else:
                        raise ValueError("No valid molecule specification found.")

            # Add processed reference molecules
            processed_reference_mols.extend(segment_ref_mols)

            # tt-bio: the segment builders assign chain_id into biotite's default <U4, which
            # truncates a longer id, and the MSA token mapper then matches no atom. Set it
            # at full width; an id of 4 or fewer keeps <U4 and the identical array.
            segment_atom_array.set_annotation(
                "chain_id",
                np.full(len(segment_atom_array), chain_id, f"<U{max(4, len(chain_id))}"),
            )

            segment_atom_array.set_annotation(
                "entity_id",
                np.repeat(entity_to_id[representation], len(segment_atom_array)),
            )

            # Append atom array to end
            if atom_array is None:
                atom_array = segment_atom_array
            else:
                atom_array += segment_atom_array

    # Force coordinates to 0 for consistency
    atom_array.coord[:] = 0.0

    return StructureWithReferenceMolecules(
        atom_array=atom_array, processed_reference_mols=processed_reference_mols
    )
