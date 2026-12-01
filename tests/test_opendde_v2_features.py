"""Per-feature proof for OpenDDE v2 (tt-bio predict --model opendde-v2), one test id per FEATURES.json feature.

Card-free part: a small YAML that uses the feature, featurized the way the worker builds it, and the feature's own
signal asserted in the model inputs. Exactness against the drop's featurizer is perf/opendde_v2/io_parity.py
(tests/test_opendde_v2_io.py covers the selectors and the unknown-residue rule).

Fold part: grades one arm's folds of the opendde-v2-ref feature jobs (perf/opendde_v2/quality/tt_arm.sh A, one batched
run per arch, upstream defaults: 10 cycles, 200 steps, 5 samples, seeds 0 and 1) against upstream's own folds of
the same jobs (opendde-v2-ref's CPU goldens). Per job: every seed folded, upstream's file layout, every confidence the
golden reports present, finite and in range, and the folds distributed like upstream's (see SPREAD_SLACK). Set
OPENDDE_V2_FEATURE_RUNS=<arm dir> and OPENDDE_V2_FEATURE_REF=<goldens dir>; without them the fold part skips.
"""
import itertools
import json
import math
import os
import sys
from pathlib import Path

import pytest
import torch

_REPO = Path(__file__).resolve().parents[1]
_MOL_DIR = os.path.expanduser("~/.boltz/mols")
_needs_mols = pytest.mark.skipif(not os.path.exists(_MOL_DIR), reason="needs the CCD mol library (~/.boltz/mols)")


def _feats(tmp_path, body):
    """features of a YAML body (after `version: 1`), or of an existing YAML file named by a Path"""
    from tt_bio.opendde_v2.io import features_from_yaml
    p = body
    if not isinstance(body, Path):
        p = tmp_path / "in.yaml"
        p.write_text("version: 1\n" + body)
    return features_from_yaml(p, mol_dir=_MOL_DIR)


def _ligand_atoms(f):
    return int(f["is_ligand"].sum())          # is_<type> flags are per atom


def _chain(f, asym, flag):
    """tokens of chain ``asym`` when every atom of it carries ``flag``, else 0."""
    atoms = f["asym_id"][f["atom_to_token_idx"]] == asym
    return int((f["asym_id"] == asym).sum()) if bool(f[flag][atoms].bool().all()) else 0


_PROT = "sequences:\n  - protein: {id: A, sequence: MKTAYIAKQR}\n"

#: feature -> (YAML after `version: 1` or a YAML path, check(features)). Each check is the feature's own signal in the inputs.
CARD_FREE = {
    "protein": (_PROT, lambda f: _chain(f, 0, "is_protein") == 10 and int(f["asym_id"].max()) == 0),
    "dna": (_PROT + "  - dna: {id: D, sequence: GATC}\n", lambda f: _chain(f, 1, "is_dna") == 4),
    "rna": (_PROT + "  - rna: {id: R, sequence: GGAUC}\n", lambda f: _chain(f, 1, "is_rna") == 5),
    "ligand_ccd": (_PROT + "  - ligand: {id: L, ccd: ATP}\n", lambda f: _ligand_atoms(f) == 31),
    "ligand_smiles": (_PROT + "  - ligand: {id: L, smiles: CC(=O)Oc1ccccc1C(=O)O}\n", lambda f: _ligand_atoms(f) == 13),
    "ligand_file": (_PROT + f"  - ligand: {{id: L, file: {_REPO}/tests/data/mol1_io/inputs/caffeine.sdf}}\n",
                    lambda f: _ligand_atoms(f) == 14),
    "ion": (_PROT + "  - ligand: {id: M, ccd: MG}\n", lambda f: _ligand_atoms(f) == 1 and _chain(f, 1, "is_ligand") == 1),
    # PTR is tokenized per atom (16 heavy atoms) in place of one residue token
    "modified_residue": ("sequences:\n  - protein:\n      id: A\n      sequence: MKTAYIAKQR\n"
                         "      modifications:\n        - {position: 5, ccd: PTR}\n",
                         lambda f: f["restype"].shape[0] == 9 + 16),
    "covalent_bond": ("sequences:\n  - protein: {id: A, sequence: MKNAY}\n  - ligand: {id: G, ccd: NAG}\n"
                      "constraints:\n  - bond: {atom1: [A, 3, ND2], atom2: [G, 1, C1]}\n",
                      lambda f: bool(f["token_bonds"][2, 5:].any()) and bool(f["token_bonds"][5:, 2].any())),
    "distance_constraint": (_PROT + "  - ligand: {id: L, ccd: ATP}\ndistance_constraint:\n  site:\n"
                            "    - source: [{entity: 2}]\n      site: [{entity: 1, copy: 1, positions: [3, 4]}]\n"
                            "      max_distance: 8.0\n",
                            lambda f: bool(f["constraint_feature.distance"][10:, 2:4, 3].eq(1).all())),
    "msa_free": (_PROT, lambda f: f["msa"].shape[0] == 1),
    "cli_yaml": (_REPO / "examples" / "opendde_v2_all_features.yaml",
                 lambda f: f["constraint_feature.distance"][..., 0].sum() == 2 and f["token_bonds"].sum() > 0),
}


@_needs_mols
@pytest.mark.parametrize("feature", sorted(CARD_FREE))
def test_feature_reaches_the_model_inputs(tmp_path, feature):
    body, check = CARD_FREE[feature]
    assert check(_feats(tmp_path, body)), feature


def test_opendde_v2_honours_every_opendde_v2_input():
    """The CLI's capability gate lets every OpenDDE v2 input through to the featurizer (tier A's ligand_file job
    exited 1 on the refusal before the table row honoured it)."""
    from tt_bio.capabilities import CAPABILITY, HONOURED
    row = CAPABILITY["opendde-v2"]
    for f in ("ligand", "ligand_file", "rna", "dna", "modifications", "templates", "constraint", "polymer_bond"):
        assert row.get(f, HONOURED) == HONOURED, f


def test_sampler_defaults_are_upstreams():
    """--seed / --diffusion_samples / --sampling_steps / --recycling_steps resolve to upstream's N_sample 5,
    N_step 200, N_cycle 10 when unset, and an explicit value is kept."""
    from tt_bio.main import _resolve_recycling_steps, _resolve_sampling_steps
    assert _resolve_recycling_steps(None, "opendde-v2") == 10 and _resolve_recycling_steps(3, "opendde-v2") == 3
    assert _resolve_sampling_steps(None, "opendde-v2") == 200 and _resolve_sampling_steps(50, "opendde-v2") == 50
    from tt_bio.main import DIFFUSION_SAMPLES, DIFFUSION_SAMPLES_DEFAULT
    assert DIFFUSION_SAMPLES.get("opendde-v2", DIFFUSION_SAMPLES_DEFAULT) == 5   # batch_inference.py pred -e


def test_msa_env_default_is_upstreams(tmp_path):
    """opendde-v2's unpaired search adds the ColabFold environmental DB as upstream's does
    (msa_service_client.py:381); other models do not; an explicit flag wins either way; a local DB
    without the env DB searches without it rather than failing."""
    from tt_bio.main import _resolve_use_envdb
    assert _resolve_use_envdb("opendde-v2", None, None, use_msa_server=True) is True
    assert _resolve_use_envdb("protenix-v2", None, None, use_msa_server=True) is False
    assert _resolve_use_envdb("opendde-v2", False, None, use_msa_server=True) is False
    assert _resolve_use_envdb("protenix-v2", True, None) is True
    assert _resolve_use_envdb("opendde-v2", None, str(tmp_path)) is False
    (tmp_path / "COLABDB_READY").touch()
    assert _resolve_use_envdb("opendde-v2", None, str(tmp_path)) is True
    # No search this run (--msa_cache_only, --msa_endpoint): the default must not move the lookup to env/.
    assert _resolve_use_envdb("opendde-v2", None, None) is False


def test_template_seqres_default_is_upstreams(tmp_path, monkeypatch):
    """opendde-v2's --use_template searches upstream's pdb_seqres_2022_09_28.fasta snapshot
    (runner/template_search.py:110), not Mol-1's 20261001 one; an explicit path wins; other models
    keep the vendored default (None reaches Mol-1's own resolution)."""
    from tt_bio.main import _default_seqres
    monkeypatch.setenv("MOL_ROOT_DIR", str(tmp_path))
    got = _default_seqres("opendde-v2", {"seqres_database_path": None, "hmmsearch_binary_path": None})
    assert got["seqres_database_path"] == str(tmp_path / "search_database" / "pdb_seqres_2022_09_28.fasta")
    assert _default_seqres("opendde-v2", {"seqres_database_path": "/x.fa"})["seqres_database_path"] == "/x.fa"
    assert _default_seqres("mol1", {"seqres_database_path": None})["seqres_database_path"] is None


def test_msa_env_search_has_its_own_cache_file(tmp_path, monkeypatch):
    """An env and a plain search of one sequence land in two files, and the plain one keeps the
    top-level {hash}.a3m, so an opendde-v2 run sharing --msa_dir never hands another model env-depth
    rows and no existing cache moves. Goes through the worker's dir resolution and search stage."""
    import tt_bio.main as M
    from tt_bio import worker
    from tt_bio.cache import msa_cache_dir, seq_hash
    seq = "MKTAYIAKQRQISFVKSHFSRQ"
    calls = []

    def fake_mmseqs2(seqs, prefix, use_env=False, **kw):
        calls.append(use_env)
        return [f">101\n{s}\n>hit_{'env' if use_env else 'plain'}\n{s}\n" for s in seqs]

    monkeypatch.setattr(M, "run_mmseqs2", fake_mmseqs2)
    base, h = tmp_path / "msa", seq_hash(seq)
    for env in (False, True):
        d = msa_cache_dir(base, env)
        d.mkdir(parents=True)                       # predict creates it in the parent
        cfg = {"msa_dir": str(d), "use_envdb": env, "use_msa_server": True}
        cfg["msa_dir"] = worker._resolve_msa_dir(cfg, tmp_path / "cache")
        worker.search_msas(tmp_path / "job.yaml", [("A", seq, None, "protein", None)], cfg)
    assert calls == [False, True]
    assert set(base.rglob(f"{h}.a3m")) == {base / f"{h}.a3m", base / "env" / f"{h}.a3m"}
    assert "hit_plain" in (base / f"{h}.a3m").read_text() and "hit_env" in (base / "env" / f"{h}.a3m").read_text()
    # A worker that cannot write the controller's dir falls back to its own cache, still keyed.
    gone = {"msa_dir": str(tmp_path / "elsewhere"), "use_envdb": True}
    assert Path(worker._resolve_msa_dir(gone, tmp_path / "cache")) == tmp_path / "cache" / "msa" / "env"


def test_tfg_guidance_help_names_opendde_v2():
    """FLAG_READERS lets opendde-v2 read --use_tfg_guidance, so its help must say so."""
    from tt_bio.main import predict
    opt = next(o for o in predict.params if o.name == "use_tfg_guidance")
    assert "opendde-v2" in opt.help


@_needs_mols
def test_distance_constraint_pair_form(tmp_path):
    """The `pair` form (left/right selectors, min and max) lands symmetric on channels 0-2 and nowhere else."""
    f = _feats(tmp_path, "sequences:\n  - protein: {id: [A, B], sequence: MKTAYIAKQR}\n"
                         "distance_constraint:\n  pair:\n    - left: [{entity: 1, copy: 1, positions: [3]}]\n"
                         "      right: [{entity: 1, copy: 2, positions: [3, 4]}]\n"
                         "      min_distance: 4.0\n      max_distance: 12.0\n")
    d = f["constraint_feature.distance"]
    on = {(2, 12), (12, 2), (2, 13), (13, 2)}
    assert {tuple(x) for x in d[..., 0].nonzero().tolist()} == on
    for i, j in on:
        assert d[i, j, 1].item() == 4.0 / 32 and d[i, j, 2].item() == 12.0 / 32
    assert not d[..., 3:].any()


def _mol2(mol, path):
    """RDKit reads .mol2 but cannot write it: a Tripos file with explicit H and Kekule bonds."""
    from rdkit import Chem
    m = Chem.AddHs(mol, addCoords=True)
    Chem.Kekulize(m, clearAromaticFlags=True)
    c = m.GetConformer()

    def sybyl(a):
        s = a.GetSymbol()
        if s == "C":
            return "C.3" if a.GetHybridization() == Chem.HybridizationType.SP3 else "C.2"
        if s == "N":
            return "N.2" if any(b.GetBondTypeAsDouble() == 2 for b in a.GetBonds()) else "N.pl3"
        return {"O": "O.2"}.get(s, s)
    lines = ["@<TRIPOS>MOLECULE", "lig", f"{m.GetNumAtoms()} {m.GetNumBonds()} 0 0 0", "SMALL", "NO_CHARGES", "",
             "@<TRIPOS>ATOM"]
    for a in m.GetAtoms():
        p = c.GetAtomPosition(a.GetIdx())
        lines.append(f"{a.GetIdx() + 1} {a.GetSymbol()}{a.GetIdx() + 1} {p.x:.4f} {p.y:.4f} {p.z:.4f} {sybyl(a)} 1 LIG 0.0")
    lines.append("@<TRIPOS>BOND")
    lines += [f"{i + 1} {b.GetBeginAtomIdx() + 1} {b.GetEndAtomIdx() + 1} {int(b.GetBondTypeAsDouble())}"
              for i, b in enumerate(m.GetBonds())]
    path.write_text("\n".join(lines) + "\n")


@_needs_mols
@pytest.mark.parametrize("ext", [".mol", ".pdb", ".mol2"])
def test_ligand_file_formats(tmp_path, ext):
    """Upstream reads a ligand file as .sdf, .mol, .pdb or .mol2 (json_parser.lig_file_to_atom_info). The same
    caffeine in each format featurizes to the .sdf's atoms, elements and reference conformer."""
    from rdkit import Chem
    sdf = _REPO / "tests/data/mol1_io/inputs/caffeine.sdf"
    mol = next(iter(Chem.SDMolSupplier(str(sdf))))
    out = tmp_path / f"caffeine{ext}"
    {".mol": lambda: Chem.MolToMolFile(mol, str(out)), ".pdb": lambda: Chem.MolToPDBFile(mol, str(out)),
     ".mol2": lambda: _mol2(mol, out)}[ext]()
    ref, got = (_feats(tmp_path, _PROT + f"  - ligand: {{id: L, file: {p}}}\n") for p in (sdf, out))
    lig = ref["is_ligand"].bool()
    assert _ligand_atoms(got) == _ligand_atoms(ref) == 14
    assert (got["ref_element"][lig] == ref["ref_element"][lig]).all()
    assert torch.allclose(got["ref_pos"][lig], ref["ref_pos"][lig], atol=1e-3)


# ---------------------------------------------------------------------------------------------- fold part
_RUNS, _REF = os.environ.get("OPENDDE_V2_FEATURE_RUNS"), os.environ.get("OPENDDE_V2_FEATURE_REF")
_needs_runs = pytest.mark.skipif(not (_RUNS and _REF), reason="set OPENDDE_V2_FEATURE_RUNS and OPENDDE_V2_FEATURE_REF")

#: feature -> the opendde-v2-ref job whose folds prove it (perf/opendde_v2/ref/mkinputs.py). The output-level features
#: (sampler_options, confidence_heads, output_format, cli_yaml) are proved on every job.
JOB = {"protein": "msa_free", "msa": "msa", "msa_free": "msa_free", "rna_msa": "rna_msa", "template": "template",
       "dna": "dna", "rna": "rna", "ion": "ion", "ligand_ccd": "ligand_ccd", "ligand_smiles": "ligand_smiles",
       "ligand_file": "ligand_file", "modified_residue": "modified_residue", "covalent_bond": "covalent_bond",
       "distance_constraint": "distance_constraint", "constraints": "constraints", "checkpoints": "msa@co"}
#: TT and upstream draw different noise from the same seed, so the test is distributional: TT's folds must look
#: like more draws of upstream's. Pooled over every sample of every seed (2 x 5 = 45 upstream pairs), the median
#: upstream-vs-TT RMSD and the median TT-vs-TT RMSD must each sit within SPREAD_SLACK of upstream's own
#: median spread. A single matched seed pair is too noisy for a floor on a multimodal job (dna: 4.38 A for one
#: pair against an 8.71 A pooled spread), and TT-vs-TT catches a port that is more diffuse than upstream even when
#: its folds overlap upstream's.
#: The bar needs at least 4 seeds a side: upstream graded against itself on disjoint seed subsets of its 8
#: distance_constraint seeds fails 1.25x in 52 of 420 pairs at 2 seeds (worst 1.46x) and 1 of 70 at 4 (worst 1.32x).
SPREAD_SLACK = 1.25
#: jobs graded against one of upstream's own precision modes instead of its fp32 default (D-ko-69): TT folds
#: distance_constraint like upstream's shipped `--dtype bf16`, and upstream bf16 misses its own fp32 bar the same way
#: (cross 7.81 A against a 6.91 A bar at 8 seeds a side), so the job is a bf16-class job, not a port defect.
REF_DTYPE = {"distance_constraint": "bf16"}
#: seeds every opendde-v2-ref golden must carry before it is graded (see SPREAD_SLACK); fewer is still being captured
GOLDEN_SEEDS = {0, 1, 2, 3}
#: the confidences every summary carries and their ranges (pLDDT 0..100 in upstream's summary)
RANGE = {"plddt": (0, 100), "ptm": (0, 1), "iptm": (0, 1), "ranking_score": (-1, 2), "gpde": (0, 32),
         "has_clash": (0, 1), "disorder": (0, 1)}


def _folds(root: Path, job: str, dtype: str | None = None):
    """{seed: {rank: (cif, summary)}} for one job: opendde-v2-ref's <job>/e2e_seed<S>[_<dtype>]/ tree or tt-bio's
    opendde_v2_results_<job>/ tree; both hold upstream's kref_<job>/seed_<s>/predictions/."""
    base = job.split("@")[0]
    sub = root / f"opendde_v2_results_{job}"
    sub = sub if sub.is_dir() else root / job
    out = {}
    for d in sorted(sub.rglob(f"kref_{base}/seed_*/predictions")):
        tag = next((p[8:] for p in d.relative_to(sub).parts if p.startswith("e2e_seed")), None)
        if tag is not None and tag.partition("_")[2] != (dtype or ""):
            continue  # e2e_seed<N> is upstream's fp32 default, e2e_seed<N>_<dtype> one of its precision modes
        s = int(d.parent.name.split("_", 1)[1])
        out[s] = {int(c.stem.rsplit("_", 1)[1]): (c, json.loads(c.with_name(
            f"kref_{base}_summary_confidence_sample_{c.stem.rsplit('_', 1)[1]}.json").read_text()))
            for c in d.glob(f"kref_{base}_sample_*.cif")}
    return out


def _grade(ref, test):
    """pooled median RMSDs (upstream-upstream, TT-TT, upstream-TT) over every sample of every seed, in A"""
    sys.path.insert(0, str(_REPO / "perf" / "mol1_quality"))
    from grade import atoms, rmsd
    g = [atoms(c) for s in sorted(ref) for _k, (c, _j) in sorted(ref[s].items())]
    t = [atoms(c) for s in sorted(test) for _k, (c, _j) in sorted(test[s].items())]
    med = lambda v: None if None in v else sorted(v)[len(v) // 2]
    return (med([rmsd(a, b) for a, b in itertools.combinations(g, 2)]),
            med([rmsd(a, b) for a, b in itertools.combinations(t, 2)]),
            med([rmsd(a, b) for a in g for b in t]))


def _shape(v):
    return [_shape(x) for x in v] if isinstance(v, list) and v and isinstance(v[0], list) else (
        len(v) if isinstance(v, list) else type(v).__name__)


def _check_outputs(job, ref, test):
    """upstream's output contract on every seed both sides folded: same files, same summary keys and shapes,
    confidences finite and in range, samples ranked by ranking_score, full_data shaped like upstream's when written"""
    seeds = sorted(ref.keys() & test.keys())
    assert seeds, f"{job}: no seed folded on both sides (golden {sorted(ref)}, TT {sorted(test)})"
    for s in seeds:
        assert test[s].keys() == ref[s].keys(), f"{job} seed {s}: samples {sorted(test[s])} != {sorted(ref[s])}"
        for k, (cif, summ) in test[s].items():
            gcif, gold = ref[s][k]
            assert cif.name == gcif.name and cif.parent.relative_to(cif.parents[3]) == \
                gcif.parent.relative_to(gcif.parents[3]), f"{job} s{s} k{k}: {cif} not at upstream's {gcif}"
            assert {k2: _shape(v) for k2, v in summ.items()} == {k2: _shape(v) for k2, v in gold.items()}, \
                f"{job} s{s} k{k}: summary keys/shapes differ from upstream's"
            for key, (lo, hi) in RANGE.items():
                v = float(summ[key])
                assert math.isfinite(v) and lo <= v <= hi, f"{job} s{s} k{k}: {key} {v} outside [{lo}, {hi}]"
            for key in ("chain_plddt", "chain_ptm", "chain_iptm", "chain_pair_iptm", "chain_pair_plddt"):
                flat = list(itertools.chain.from_iterable(x if isinstance(x, list) else [x] for x in summ[key]))
                assert all(math.isfinite(x) and 0 <= x <= 1 for x in flat), f"{job} s{s} k{k}: {key} {flat}"
            assert summ["num_recycles"] == gold["num_recycles"], f"{job} s{s}: {summ['num_recycles']} recycles"
            full = cif.with_name(cif.name.replace("_sample_", "_full_data_sample_").replace(".cif", ".json"))
            gfull = gcif.with_name(full.name)
            if full.exists() and gfull.exists():
                a, b = json.loads(full.read_text()), json.loads(gfull.read_text())
                assert {k2: _shape(v) for k2, v in a.items()} == {k2: _shape(v) for k2, v in b.items()}, \
                    f"{job} s{s} k{k}: full_data keys/shapes differ from upstream's"
                assert all(0 <= x <= 100 for x in a["atom_plddt"]), f"{job} s{s} k{k}: atom_plddt out of range"
        rs = [summ["ranking_score"] for _k, (_c, summ) in sorted(test[s].items())]
        assert rs == sorted(rs, reverse=True), f"{job} s{s}: samples not ranked by ranking_score {rs}"


def _check_job(job):
    ref, test = _folds(Path(_REF), job, REF_DTYPE.get(job)), _folds(Path(_RUNS), job)
    if ref.keys() < GOLDEN_SEEDS:  # opendde-v2-ref captures goldens seed by seed; an incomplete one is not graded yet
        pytest.skip(f"golden for {job} under {_REF} has seeds {sorted(ref)} of {sorted(GOLDEN_SEEDS)}")
    assert test, f"no fold of {job} under {_RUNS}"
    # graded on the seeds both sides folded: a golden extended to 8 seeds still grades a 4-seed arm
    seeds = ref.keys() & test.keys()
    assert seeds >= GOLDEN_SEEDS, f"{job}: TT seeds {sorted(test)} miss golden seeds {sorted(GOLDEN_SEEDS - seeds)}"
    ref, test = {s: ref[s] for s in seeds}, {s: test[s] for s in seeds}
    _check_outputs(job, ref, test)
    gg, tt, gt = _grade(ref, test)
    assert None not in (gg, tt, gt), f"{job}: folds do not share 90 % of their atoms"
    bar = SPREAD_SLACK * gg
    assert gt <= bar, f"{job}: upstream vs TT {gt:.2f} A over {SPREAD_SLACK} x upstream's spread {gg:.2f} A"
    assert tt <= bar, f"{job}: TT spread {tt:.2f} A over {SPREAD_SLACK} x upstream's spread {gg:.2f} A"
    return gg, tt, gt


@_needs_runs
@pytest.mark.parametrize("feature", sorted(JOB))
def test_feature_folds_like_upstream(feature):
    _check_job(JOB[feature])


@_needs_runs
@pytest.mark.parametrize("job", sorted(set(JOB.values())))
def test_outputs_follow_upstreams_contract(job):
    """output_format, confidence_heads, sampler_options (5 samples, 10 recycles) and cli_yaml (every job is a YAML
    through tt-bio predict) on whatever seeds this arm folded, independent of the spread bar"""
    ref, test = _folds(Path(_REF), job), _folds(Path(_RUNS), job)
    if not test:
        pytest.skip(f"{job} not folded under {_RUNS}")
    _check_outputs(job, ref, test)



@_needs_mols
def test_upstream_json_jobs_match_yaml(tmp_path):
    """An upstream JSON job list (two jobs in one file, `count`, `modelSeeds`) stages one input per job and seed,
    and each featurizes to the same model inputs as the equivalent YAML. Every tier-A fold on both arches read its
    job this way (perf/opendde_v2/quality/tierA/*.json)."""
    from tt_bio import protenix_json
    jobs = [{"name": "homo", "modelSeeds": [3, 7],
             "sequences": [{"proteinChain": {"sequence": "MKTAYIAKQR", "count": 2}},
                           {"ligand": {"ligand": "CCD_ATP", "count": 1}}]},
            {"name": "na", "sequences": [{"proteinChain": {"sequence": "MKTAYIAKQR", "count": 1}},
                                         {"dnaSequence": {"sequence": "GATC", "count": 1}},
                                         {"ion": {"ion": "MG", "count": 1}}]}]
    src = tmp_path / "jobs.json"
    src.write_text(json.dumps(jobs))
    staged = protenix_json.stage(src, tmp_path / "staged", use_seeds_in_json=False, seeds=[0])
    assert sorted(p.name for p in staged.glob("*.yaml")) == ["homo__seed_0.yaml", "na__seed_0.yaml"]
    assert [j.seeds for j in protenix_json.read_jobs(src)] == [[3, 7], None]
    assert protenix_json.job_seeds(protenix_json.read_jobs(src)[0], use_seeds_in_json=True) == [3, 7]
    yamls = {"homo": "sequences:\n  - protein: {id: [A, B], sequence: MKTAYIAKQR}\n  - ligand: {id: C, ccd: ATP}\n",
             "na": _PROT + "  - dna: {id: B, sequence: GATC}\n  - ligand: {id: C, ccd: MG}\n"}
    for name, body in yamls.items():
        got, want = _feats(tmp_path, staged / f"{name}__seed_0.yaml"), _feats(tmp_path, body)
        assert got.keys() == want.keys(), name
        for k in want:
            assert torch.equal(torch.as_tensor(got[k]), torch.as_tensor(want[k])), (name, k)


# ------------------------------------------------------------------------------------------- structure_to_json
_S2J = os.environ.get("OPENDDE_V2_S2J")


@pytest.mark.skipif(not _S2J, reason="set OPENDDE_V2_S2J to a perf/opendde_v2/features_s2j.sh output dir")
def test_structure_to_json_matches_upstream():
    """`tt-bio json` writes the JSON upstream's `opendde json` writes, for every input and option set, with
    upstream's CCD and with tt-bio's shipped one."""
    root = Path(_S2J)
    ups = sorted(root.glob("up/*/*.json"))
    assert len(ups) >= 15 and {p.parent.name for p in ups} >= {"x", "xassembly_id1", "xinclude_discont_poly_poly_bonds"}
    for u in ups:
        golden = json.loads(u.read_text())
        assert golden and golden[0]["sequences"], u
        for side in ("ttccd", "tt"):
            assert json.loads((root / side / u.parent.name / u.name).read_text()) == golden, (side, u)


_MT = os.environ.get("OPENDDE_V2_MT")


@pytest.mark.skipif(not _MT, reason="set OPENDDE_V2_MT to a dir holding perf/opendde_v2/features_mt.py runs up/ and tt/")
def test_template_and_rna_msa_search_match_upstream():
    """`tt-bio prep --use_template --use_rna_msa` (protenix_json.search) writes the template hits and RNA MSA that
    upstream's mt/prep steps write from the same MSAs: byte-identical files, and the hashed name for non-standard
    MSA names follows upstream's formula."""
    import hashlib

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "perf" / "opendde-v2"))
    from features_mt import CASES, RNA

    root = Path(_MT)
    up, tt = (json.loads((root / s / "paths.json").read_text()) for s in ("up", "tt"))
    assert set(up) == set(tt) == set(CASES) | set(RNA)
    for case in up:
        a, b = (root / "up" / up[case]).read_bytes(), (root / "tt" / tt[case]).read_bytes()
        assert a == b and a.count(b">") > 50, case
    d = (root / "tt" / "9fm7_named").resolve()
    want = hashlib.blake2b(f"{d}/a.a3m\0{d}/b.a3m".encode(), digest_size=8).hexdigest()
    assert tt["9fm7_named"] == f"9fm7_named/hmmsearch-{want}.a3m"


_MD = os.environ.get("OPENDDE_V2_MD")


@pytest.mark.skipif(not _MD, reason="set OPENDDE_V2_MD to perf/opendde_v2/features_multidev.sh output dirs (os.pathsep-separated)")
def test_multi_device_fan_equals_solo():
    """`--devices A,B` hands whole jobs to one worker per chip and changes no byte: every CIF and confidence JSON of
    the fanned run equals the one-chip run at the same host threads per worker, for all four tier-A jobs."""
    for run in map(Path, _MD.split(os.pathsep)):
        files = sorted(p.relative_to(run / "fan") for p in (run / "fan").rglob("*")
                       if p.suffix == ".cif" or (p.suffix == ".json" and "confidence" in p.name))
        assert {f.name.split("__")[0] for f in files} >= {"kref_msa_free", "kref_dna", "kref_ion", "kref_ligand_ccd"}, run
        for f in files:
            assert (run / "fan" / f).read_bytes() == (run / "solo" / f).read_bytes(), (run, f)
