"""Upstream Protenix / Mol-1 JSON -> tt-bio bio-input document (tt_bio.protenix_json). CPU only."""
import json
from pathlib import Path

import pytest

from tt_bio.protenix_json import int_to_letters, is_job_list, job_to_doc, read_jobs

CASES = Path(__file__).parent / "data" / "mol1_io" / "synthetic.json"


def _jobs():
    return {j.name: j for j in read_jobs(CASES)}


def test_int_to_letters_matches_upstream():
    assert [int_to_letters(n) for n in (1, 26, 27, 28, 52, 53)] == ["A", "Z", "AA", "AB", "AZ", "BA"]


def test_is_job_list(tmp_path):
    assert is_job_list(CASES)
    p = tmp_path / "x.json"
    p.write_text(json.dumps({"sequences": []}))
    assert not is_job_list(p)


def test_chain_ids_skip_explicit_ids_and_cover_ions():
    j = _jobs()["ions_ids"]
    ids = [next(iter(e.values()))["id"] for e in j.doc["sequences"]]
    # explicit H/L/Z are claimed first, so the auto ids for the two MG ions start at A
    assert ids == [["H", "L"], ["A", "B"], ["Z"]]
    assert j.doc["sequences"][1] == {"ligand": {"id": ["A", "B"], "ccd": ["MG"]}}


def test_modifications_and_kinds():
    seqs = _jobs()["doc_ptm_dna_rna"].doc["sequences"]
    assert seqs[0]["protein"]["modifications"] == [{"position": 1, "ccd": "HY3"}, {"position": 5, "ccd": "P1L"}]
    assert seqs[1]["dna"]["modifications"] == [{"position": 1, "ccd": "6OG"}, {"position": 2, "ccd": "6MA"}]
    assert [list(s)[0] for s in seqs] == ["protein", "dna", "dna", "rna"]
    assert [s[list(s)[0]]["id"] for s in seqs] == [["A"], ["B"], ["C"], ["D"]]


def test_multi_ccd_ligand_and_bonds():
    j = _jobs()["glycan_bonds"]
    assert j.doc["sequences"][1] == {"ligand": {"id": ["B"], "ccd": ["NAG", "NAG"]}}
    assert j.doc["constraints"] == [{"bond": {"atom1": ["A", 5, "ND2"], "atom2": ["B", 1, "C1"]}},
                                    {"bond": {"atom1": ["B", 1, "O4"], "atom2": ["B", 2, "C1"]}}]


def test_bond_between_corresponding_copies():
    job = {"name": "x", "sequences": [{"proteinChain": {"sequence": "MKC", "count": 2}},
                                      {"ligand": {"ligand": "CCD_ATP", "count": 2}}],
           "covalent_bonds": [{"left_entity": 1, "left_position": 3, "left_atom": "SG",
                               "right_entity": 2, "right_position": 1, "right_atom": "PG"}]}
    assert [c["bond"] for c in job_to_doc(job).doc["constraints"]] == [
        {"atom1": ["A", 3, "SG"], "atom2": ["C", 1, "PG"]}, {"atom1": ["B", 3, "SG"], "atom2": ["D", 1, "PG"]}]


def test_smiles_and_seeds():
    j = job_to_doc({"name": "s", "modelSeeds": [7, 8], "sequences": [{"ligand": {"ligand": "CCO", "count": 1}}]})
    assert j.doc["sequences"] == [{"ligand": {"id": ["A"], "smiles": "CCO"}}] and j.seeds == [7, 8]


def test_msa_paths_read_per_copy(tmp_path):
    (tmp_path / "p.a3m").write_text(">q\nMKC\n")
    (tmp_path / "u.a3m").write_text(">q\nMKC\n>h\nMKA\n")
    j = job_to_doc({"name": "m", "sequences": [{"proteinChain": {
        "sequence": "MKC", "count": 2, "pairedMsaPath": str(tmp_path / "p.a3m"),
        "unpairedMsaPath": str(tmp_path / "u.a3m"), "templatesPath": "/x/hits.hhr"}}]})
    assert set(j.paired_msa) == set(j.unpaired_msa) == {"A", "B"}
    assert j.unpaired_msa["B"].count(">") == 2 and j.templates == {"A": "/x/hits.hhr", "B": "/x/hits.hhr"}


@pytest.mark.parametrize("bad", [
    {"name": "x", "sequences": [{"proteinChain": {"sequence": "MK", "count": 2, "id": ["A"]}}]},
    {"name": "x", "sequences": [{"proteinChain": {"sequence": "MK", "count": 1, "id": ["A"]}},
                                {"ligand": {"ligand": "CCO", "count": 1, "id": ["A"]}}]},
    {"name": "x", "sequences": [{"glycan": {"sequence": "x"}}]},
])
def test_upstream_validation_errors(bad):
    with pytest.raises(ValueError):
        job_to_doc(bad)


def test_stage_writes_yaml_the_bio_reader_accepts(tmp_path):
    from tt_bio.main import _read_bio_bonds, _read_bio_chains
    from tt_bio.protenix_json import sidecar, stage

    out = stage(CASES, tmp_path / "staged")
    ymls = sorted(out.glob("*.yaml"))
    assert [p.stem for p in ymls] == sorted(f"{j.name}__seed_101" for j in read_jobs(CASES))
    g = out / "glycan_bonds__seed_101.yaml"
    chains = _read_bio_chains(g)
    assert [(c, mt) for c, _s, _m, mt, _mods in chains] == [("A", "protein"), ("B", "ligand")]
    assert chains[1][1] == "CCD_NAG,NAG"
    assert _read_bio_bonds(g, chains) == [(("A", 5, "ND2"), ("B", 1, "C1")), (("B", 1, "O4"), ("B", 2, "C1"))]
    mods = _read_bio_chains(out / "doc_ptm_dna_rna__seed_101.yaml")[0][4]
    assert mods == [{"position": 1, "ccd": "HY3"}, {"position": 5, "ccd": "P1L"}]
    assert sidecar(g) == {"seeds": None, "paired_msa": {}, "unpaired_msa": {}, "templates": {}, "ions": [],
                          "job": "glycan_bonds", "seed": 101}
    assert sidecar(tmp_path / "plain.yaml") is None


def test_stage_one_input_per_seed(tmp_path):
    from tt_bio.protenix_json import sidecar, split_stem, stage

    src = tmp_path / "j.json"
    src.write_text(json.dumps([{"name": "a", "modelSeeds": [7, 8],
                                "sequences": [{"proteinChain": {"sequence": "MK", "count": 1}}]},
                               {"name": "b", "sequences": [{"proteinChain": {"sequence": "GG", "count": 1}}]}]))
    out = stage(src, tmp_path / "s1", seeds=[1, 2])
    assert sorted(p.stem for p in out.glob("*.yaml")) == ["a__seed_1", "a__seed_2", "b__seed_1", "b__seed_2"]
    with pytest.raises(ValueError, match="modelSeeds"):
        stage(src, tmp_path / "s2", use_seeds_in_json=True)
    src.write_text(json.dumps(json.loads(src.read_text())[:1]))
    out = stage(src, tmp_path / "s3", seeds=[1], use_seeds_in_json=True)
    assert sorted(p.stem for p in out.glob("*.yaml")) == ["a__seed_7", "a__seed_8"]
    assert sidecar(out / "a__seed_8.yaml")["seed"] == 8
    assert split_stem("x__seed_12") == ("x", 12) and split_stem("x") == ("x", None)


def test_predict_stages_upstream_json(tmp_path, monkeypatch):
    """`tt-bio predict jobs.json` hands the per-job YAML directory to everything after the size guard."""
    from click.testing import CliRunner

    from tt_bio import main as m

    seen = {}

    def stop(data, model, **_kw):
        seen["data"] = data
        raise SystemExit(0)

    monkeypatch.setattr(m.size_limits, "check_input", stop)
    CliRunner().invoke(m.predict, [str(CASES), "--model", "protenix-v2", "--out_dir", str(tmp_path)])
    staged = Path(seen["data"])
    assert staged == tmp_path / ".upstream_inputs" / "synthetic"
    assert (staged / "glycan_bonds__seed_101.yaml").exists() and (staged / "glycan_bonds.upstream.json").exists()
    seen.clear()
    CliRunner().invoke(m.predict, [str(CASES), "--model", "protenix-v2", "--out_dir", str(tmp_path / "o2"),
                                   "--seed", "5"])
    assert (Path(seen["data"]) / "glycan_bonds__seed_5.yaml").exists()


def test_predict_stages_a_directory_of_upstream_json(tmp_path, monkeypatch):
    """Like upstream's -i, `tt-bio predict DIR` stages every job-list JSON in DIR; a YAML beside them still folds."""
    from click.testing import CliRunner

    from tt_bio import main as m

    seen = {}

    def stop(data, model, **_kw):
        seen["data"] = data
        raise SystemExit(0)

    monkeypatch.setattr(m.size_limits, "check_input", stop)
    jobs = json.loads(CASES.read_text())
    d = tmp_path / "in"
    d.mkdir()
    (d / "one.json").write_text(json.dumps(jobs[:1]))
    (d / "two.json").write_text(json.dumps(jobs[1:2]))
    (d / "extra.yaml").write_text("sequences: []\n")
    CliRunner().invoke(m.predict, [str(d), "--model", "protenix-v2", "--out_dir", str(tmp_path / "o")])
    staged = Path(seen["data"])
    assert sorted(p.name for p in staged.glob("*.yaml")) == sorted(
        [f"{jobs[0]['name']}__seed_101.yaml", f"{jobs[1]['name']}__seed_101.yaml", "extra.yaml"])
    (d / "dup.json").write_text(json.dumps(jobs[:1]))
    r = CliRunner().invoke(m.predict, [str(d), "--model", "protenix-v2", "--out_dir", str(tmp_path / "o2")])
    assert r.exit_code != 0 and "repeat across" in r.output


def test_file_ligand_and_integer_bond_atoms(tmp_path):
    pytest.importorskip("rdkit")
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from tt_bio import protenix_data as pdata
    m = Chem.AddHs(Chem.MolFromSmiles("CCO"))
    AllChem.EmbedMolecule(m, randomSeed=1)
    sdf = tmp_path / "eth.sdf"
    w = Chem.SDWriter(str(sdf)); w.write(m); w.close()
    job = {"name": "f", "sequences": [{"proteinChain": {"sequence": "MCKL", "count": 1}},
                                      {"ligand": {"ligand": f"FILE_{sdf}", "count": 1}},
                                      {"ligand": {"ligand": "[CH3:7]C(=O)O", "count": 1}}],
           "covalent_bonds": [{"entity1": 1, "position1": 2, "atom1": "SG",
                               "entity2": 2, "position2": 1, "atom2": 2},
                              {"entity1": 1, "position1": 3, "atom1": "NZ",
                               "entity2": 3, "position2": 1, "atom2": "7"}]}
    import torch
    j = job_to_doc(job)
    assert j.doc["sequences"][1]["ligand"]["file"] == str(sdf.resolve())
    (b1,), (b2,) = [c["bond"]["atom2"] for c in j.doc["constraints"][:1]], \
        [c["bond"]["atom2"] for c in j.doc["constraints"][1:]]
    assert b1 == ["B", 1, "O1"] and b2 == ["C", 1, "C1"]
    f = pdata.build_complex_features([("MCKL", None, "protein"), (f"FILE_{sdf}", None, "ligand")],
                                     chain_ids=["A", "B"], bonds=[(("A", 2, "SG"), ("B", 1, "O1"))])
    lig = f["asym_id"] == 1
    assert int(lig.sum()) == 3
    pos = f["ref_pos"][lig[f["atom_to_token_idx"]]]
    ref = torch.tensor([list(m.GetConformer().GetAtomPosition(i)) for i in range(3)], dtype=torch.float32)
    assert torch.allclose(pos - pos.mean(0), ref - ref.mean(0), atol=1e-4)


def test_dispatched_job_keeps_its_msas(tmp_path, monkeypatch):
    """A staged JSON input's MSAs live in its sidecar; through the controller to a worker's own directory they must
    arrive with the YAML, or the worker searches for the chain the user gave an alignment for."""
    from types import SimpleNamespace

    from tt_bio import host_controller as H
    from tt_bio import worker as W
    from tt_bio.main import _read_bio_chains
    from tt_bio.protenix_json import sidecar, stage

    (tmp_path / "u.a3m").write_text(">q\nMKCG\n>h\nMKAG\n")
    src = tmp_path / "j.json"
    src.write_text(json.dumps([{"name": "c", "sequences": [
        {"proteinChain": {"sequence": "MKCG", "count": 1, "unpairedMsaPath": str(tmp_path / "u.a3m")}},
        {"proteinChain": {"sequence": "GGHW", "count": 1}}]}]))
    yml = next(stage(src, tmp_path / "staged").glob("*.yaml"))
    store = H.ControllerStore(tmp_path / "c.sqlite3")
    store.create_run({"data": "d", "out_dir": "o", "result_dir": "r", "config": {"model": "mol1"},
                      "jobs": H.job_payloads([SimpleNamespace(id=yml.stem, path=yml)])})
    (job,) = store.lease({"worker": {"worker_id": "w", "host": "h", "accelerator": "tenstorrent",
                                     "device_id": "0", "label": "w"}})["jobs"]
    (tmp_path / "worker").mkdir()
    got = W.stage_input(job, tmp_path / "worker" / job["name"])
    assert sidecar(got)["unpaired_msa"]["A"].count(">") == 2
    chains = _read_bio_chains(got)
    assert [c[0] for c in W._left_to_search(got, chains)] == ["B"]

    searched = []
    monkeypatch.setattr(W, "search_msas", lambda _p, run, _cfg, *_a: searched.extend(c[0] for c in run))
    monkeypatch.setattr(W, "_paired_msa", lambda *a: searched.append("paired"))
    W.prefetch_msas("mol1", [got], {"msa_dir": str(tmp_path / "msa"), "use_msa_server": True})
    assert sorted(searched) == ["B", "paired"]


def test_predict_use_template_needs_kalign_before_any_fold(tmp_path, monkeypatch):
    """.a3m/.hhr template hits under --use_template refuse up front when kalign is missing; .json hits need none."""
    from click.testing import CliRunner

    from tt_bio import main as m

    monkeypatch.setattr(m.size_limits, "check_input", lambda *a, **k: (_ for _ in ()).throw(SystemExit(0)))
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    for f in ("hits.hhr", "hits.json"):  # a templatesPath that exists is used, not searched
        (tmp_path / f).write_text("")
    job = {"name": "t", "sequences": [{"proteinChain": {"sequence": "MKV", "count": 1,
                                                        "templatesPath": str(tmp_path / "hits.hhr")}}]}
    (tmp_path / "j.json").write_text(json.dumps([job]))
    args = [str(tmp_path / "j.json"), "--model", "mol1", "--out_dir", str(tmp_path / "o")]
    r = CliRunner().invoke(m.predict, args + ["--use_template"])
    assert r.exit_code != 0 and "kalign" in r.output
    assert CliRunner().invoke(m.predict, args).exit_code == 0
    job["sequences"][0]["proteinChain"]["templatesPath"] = str(tmp_path / "hits.json")
    (tmp_path / "j.json").write_text(json.dumps([job]))
    assert CliRunner().invoke(m.predict, args + ["--use_template"]).exit_code == 0
