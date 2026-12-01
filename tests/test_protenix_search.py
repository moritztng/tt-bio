"""Upstream template and RNA MSA searches on a JSON input (tt_bio.protenix_json.search, Mol-1's own
template_search / rna_msa_search vendored). CPU only: the hmmer binaries are stubbed."""
import json
from pathlib import Path

import pytest

from tt_bio import protenix_json as pj
from tt_bio._vendor.mol1 import template_search


def _job(tmp_path, msa=True):
    d = tmp_path / "msa" / "A"
    d.mkdir(parents=True)
    (d / "non_pairing.a3m").write_text(">query\nMKV\n")
    prot = {"sequence": "MKV", "count": 1}
    if msa:
        prot["unpairedMsaPath"] = str(d / "non_pairing.a3m")
    src = tmp_path / "jobs-update-msa.json"
    src.write_text(json.dumps([{"name": "j", "sequences": [{"proteinChain": prot},
                                                           {"rnaSequence": {"sequence": "GGAU", "count": 1}}]}]))
    return src, d


def test_nothing_asked_is_the_input(tmp_path):
    src, _ = _job(tmp_path)
    assert pj.search(src, tmp_path / "s") == src


def test_template_search_fills_templates_path(tmp_path, monkeypatch):
    src, d = _job(tmp_path)
    calls = []

    def fake(msa_for_template_search_dir, msa_for_template_search_paths, output_path, **tools):
        calls.append((msa_for_template_search_dir, msa_for_template_search_paths, output_path, tools))
        Path(output_path).write_text(">hit\nMKV\n")

    monkeypatch.setattr(template_search, "run_template_search", fake)
    out = pj.search(src, tmp_path / "s", use_template=True, seqres_database_path="/db.fasta")
    assert out == tmp_path / "s" / "jobs-final-updated.json"          # upstream's name for the prepared JSON
    assert calls == [(str(d), [str(d / "non_pairing.a3m")], str(d / "hmmsearch.a3m"),
                      {"hmmsearch_binary_path": None, "hmmbuild_binary_path": None,
                       "seqres_database_path": "/db.fasta"})]
    assert pj.read_jobs(out)[0].templates == {"A": str(d / "hmmsearch.a3m")}
    calls.clear()
    pj.search(src, tmp_path / "s", use_template=True)                  # an existing hmmsearch.a3m is reused
    assert calls == []


def test_template_search_needs_a_chain_msa(tmp_path, monkeypatch):
    """As OpenDDE-v2 upstream (runner/template_search.py update_template_info): a chain with no MSA on disk is an
    error, not a silently template-free fold."""
    src, _ = _job(tmp_path, msa=False)
    monkeypatch.setattr(template_search, "run_template_search", lambda **_k: pytest.fail("searched"))
    with pytest.raises(FileNotFoundError, match="tt-bio prep --use_template"):
        pj.search(src, tmp_path / "s", use_template=True)


def test_template_search_reads_the_named_msa_files(tmp_path, monkeypatch):
    """A user MSA under any name is searched, into its own hmmsearch-<hash>.a3m (OpenDDE-v2 upstream); only the
    named files are read, not whatever else sits in the directory."""
    d = tmp_path / "mine"
    d.mkdir()
    (d / "my_chain.a3m").write_text(">query\nMKV\n")
    (d / "non_pairing.a3m").write_text(">query\nMKV\n>other\nMKI\n")
    src = tmp_path / "jobs.json"
    src.write_text(json.dumps([{"name": "j", "sequences": [
        {"proteinChain": {"sequence": "MKV", "count": 1, "unpairedMsaPath": str(d / "my_chain.a3m")}}]}]))
    seen = []

    def fake(msa_for_template_search_paths, output_path, **_k):
        seen.append(msa_for_template_search_paths)
        Path(output_path).write_text(">hit\nMKV\n")

    monkeypatch.setattr(template_search, "run_template_search", fake)
    out = pj.search(src, tmp_path / "s", use_template=True)
    assert seen == [[str(d / "my_chain.a3m")]]
    tpl = pj.read_jobs(out)[0].templates["A"]
    assert Path(tpl).parent == d and Path(tpl).name.startswith("hmmsearch-") and Path(tpl).exists()


def test_run_template_search_reads_exact_paths(tmp_path, monkeypatch):
    """run_template_search concatenates exactly the given files and writes output_path."""
    a, b = tmp_path / "a.a3m", tmp_path / "b.a3m"
    a.write_text(">q\nMKV")
    b.write_text(">r\nMKI\n")
    got = {}

    def fake_hmm(database_path, hmmsearch_config, max_a3m_query_sequences, a3m):
        got["a3m"] = a3m
        return ">hit\nMKV\n"

    monkeypatch.setattr(template_search, "run_hmmsearch_with_a3m", fake_hmm)
    db = tmp_path / "db.fasta"
    db.write_text(">x\nM\n")
    out = tmp_path / "o" / "hits.a3m"
    out.parent.mkdir()
    template_search.run_template_search(str(tmp_path), msa_for_template_search_paths=[str(a), str(b), str(a)],
                                        output_path=str(out), hmmsearch_binary_path="/bin/true",
                                        hmmbuild_binary_path="/bin/true", seqres_database_path=str(db))
    assert got["a3m"] == ">q\nMKV\n>r\nMKI\n" and out.read_text() == ">hit\nMKV\n"
    with pytest.raises(FileNotFoundError, match="do not exist"):
        template_search.run_template_search(str(tmp_path), msa_for_template_search_paths=[str(tmp_path / "no.a3m")])


def test_missing_hmmsearch_is_upstreams_error(tmp_path, monkeypatch):
    src, _ = _job(tmp_path)
    monkeypatch.setattr(template_search.shutil, "which", lambda _n: None)
    with pytest.raises(AssertionError, match="apt install hmmer"):
        pj.search(src, tmp_path / "s", use_template=True)


def test_missing_rna_databases_are_named(tmp_path, monkeypatch):
    src, _ = _job(tmp_path)
    monkeypatch.setenv("MOL_ROOT_DIR", str(tmp_path / "root"))
    with pytest.raises(FileNotFoundError, match="RNA MSA search needs databases"):
        pj.search(src, tmp_path / "s", use_rna_msa=True, nhmmer_binary_path="/bin/true",
                  hmmalign_binary_path="/bin/true", hmmbuild_binary_path="/bin/true")


def test_rna_msa_path_is_absolute(tmp_path, monkeypatch):
    """A relative --out_dir must not leave a cwd-relative unpairedMsaPath: read from anywhere else it counts as
    missing and the fold silently drops the RNA MSA."""
    from tt_bio._vendor.mol1 import rna_msa_search

    def fake(rna_result_path, rna_seq_id, **_k):
        Path(rna_result_path, rna_seq_id).mkdir(parents=True)
        Path(rna_result_path, rna_seq_id, "rna_msa.a3m").write_text(">query\nGGAU\n")

    src, _ = _job(tmp_path)
    monkeypatch.setattr(rna_msa_search, "run_rna_msa_search", fake)
    monkeypatch.chdir(tmp_path)
    out = pj.search(src, Path("s"), use_rna_msa=True)
    path = json.loads(out.read_text())[0]["sequences"][1]["rnaSequence"]["unpairedMsaPath"]
    assert path == str(tmp_path / "s" / "j" / "rna_msa" / "1" / "rna_msa.a3m")


def test_unknown_option_refused(tmp_path):
    src, _ = _job(tmp_path)
    with pytest.raises(TypeError):
        pj.search(src, tmp_path / "s", use_template=True, hmmsearch="x")


def test_predict_takes_upstreams_search_options():
    from tt_bio import main as m
    names = {o for p in m.predict.params for o in p.opts}
    assert {f"--{k}" for k in pj.SEARCH_TOOLS} <= names
