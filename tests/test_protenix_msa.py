"""tt_bio.protenix_msa: upstream's MSA assembly on tt-bio chains. CPU only. Exactness vs upstream's own featurizer
is pinned by tests/test_mol1_features.py once the feature goldens exist; this pins the adapter's shape rules."""
import torch

from tt_bio.protenix_msa import ChainMSA, upstream_msa_features

A = "MKTAYIAKQR"
B = "GSHMLLE"


def test_heterodimer_pairs_and_ligand_gets_query_row():
    pa = f">101\n{A}\n>UniRef100_X_9606/\n{A[:-1]}W\n"
    pb = f">101\n{B}\n>UniRef100_Y_9606/\n{B[:-1]}K\n"
    chains = [ChainMSA("A", 0, "protein", A, paired=pa, unpaired=f">q\n{A}\n>u\nMKTAYIAKQa-\n"),
              ChainMSA("B", 1, "protein", B, paired=pb),
              ChainMSA("C", 2, "ligand", "", n_atoms=3)]
    asym = torch.tensor([0] * len(A) + [1] * len(B) + [2] * 3)
    res = torch.cat([torch.arange(1, len(A) + 1), torch.arange(1, len(B) + 1), torch.ones(3, dtype=torch.long)])
    f = upstream_msa_features(chains, asym, res)
    n_tok = len(A) + len(B) + 3
    assert f["msa"].shape[1] == n_tok and f["profile"].shape == (n_tok, 32) and f["deletion_mean"].shape == (n_tok,)
    # row 0 is the query everywhere; the paired homolog row carries both chains' hits
    assert f["msa"][0, len(A) - 1] == 1 and f["msa"][1, len(A) - 1] == 17           # R query, W hit (AF order)
    assert f["msa"][1, len(A) + len(B) - 1] == 11                                  # K hit on chain B, same row
    lig = f["msa"][:, len(A) + len(B):]
    assert (lig == 20).all()          # ligand tokens: UNK query broadcast into otherwise all-gap rows


def test_monomer_without_alignment_is_query_rows():
    # upstream keeps the (query-only) paired block ahead of the unpaired one even without pairing: 2 query rows
    f = upstream_msa_features([ChainMSA("A", 0, "protein", A)], torch.zeros(len(A), dtype=torch.long),
                              torch.arange(1, len(A) + 1))
    assert f["msa"].shape == (2, len(A)) and (f["msa"][0] == f["msa"][1]).all()
    assert float(f["has_deletion"].sum()) == 0


def test_sidecar_features_on_built_complex():
    import os

    import pytest

    from tt_bio.protenix_data import build_complex_features
    from tt_bio.protenix_msa import features_from_sidecar

    mols = os.path.expanduser("~/.boltz/mols")
    if not os.path.isdir(mols):
        pytest.skip("CCD mols dir missing")
    chains = [("A", A, None, "protein", None), ("B", A, None, "protein", None), ("C", "CCD_NAG", None, "ligand", None)]
    feats = build_complex_features([(s, None, mt) for _c, s, _p, mt, _m in chains], mol_dir=mols)
    u = f">q\n{A}\n>h1\nMKTAYIAKQW\n"
    side = {"paired_msa": {}, "unpaired_msa": {"A": u, "B": u}, "templates": {}, "seeds": None}
    f = features_from_sidecar(feats, chains, side)
    n_tok = feats["restype"].shape[0]
    assert f["msa"].shape[1] == n_tok and f["profile"].shape == (n_tok, 32)
    assert (f["msa"][:, 2 * len(A):] == 20).all()          # 14 NAG atom tokens: UNK query row broadcast


def test_searched_msas_fill_only_the_chains_the_json_left_out():
    from tt_bio.worker import _with_searched
    side = {"seeds": None, "paired_msa": {"A": ">q\nMK\n"}, "unpaired_msa": {"A": ">q\nMK\n"}, "templates": {}}
    chains = [("A", "MK", None, "protein", None), ("B", "GG", None, "protein", None),
              ("L", "CCD_ATP", None, "ligand", None)]
    specs = [("MK", ">s\nMK\n", "protein"), ("GG", ">s\nGG\n", "protein"), ("CCD_ATP", None, "ligand")]
    out = _with_searched(side, chains, specs, [">p\nMK\n", ">p\nGG\n", None])
    assert out["unpaired_msa"] == {"A": ">q\nMK\n", "B": ">s\nGG\n"}
    assert out["paired_msa"] == {"A": ">q\nMK\n", "B": ">p\nGG\n"}
    assert side["unpaired_msa"] == {"A": ">q\nMK\n"}          # the sidecar itself is untouched


def test_rna_msa_is_read_only_under_use_rna_msa():
    r = "GGAUCC"
    chains = [ChainMSA("R", 0, "rna", r, unpaired=f">q\n{r}\n>h1\nGGAUCA\n>h2\nGCAUCC\n")]
    asym, res = torch.zeros(len(r), dtype=torch.long), torch.arange(1, len(r) + 1)
    off = upstream_msa_features(chains, asym, res)
    on = upstream_msa_features(chains, asym, res, use_rna_msa=True)
    assert on["msa"].shape[0] == off["msa"].shape[0] + 2
    assert (on["msa"][0] == off["msa"][0]).all()


def test_opendde_json_input_folds_its_own_msa_and_searches_nothing(tmp_path, monkeypatch):
    """OpenDDE once ignored a JSON input's alignments: every chain was searched online, and --msa_cache_only refused."""
    import json

    from tt_bio import protenix_json, worker as W

    (tmp_path / "msa").mkdir()
    u = f">q\n{A}\n>h1\nMKTAYIAKQW\n"
    (tmp_path / "msa" / "non_pairing.a3m").write_text(u)
    (tmp_path / "msa" / "pairing.a3m").write_text(f">q\n{A}\n")
    job = [{"name": "dimer", "sequences": [{"proteinChain": {"sequence": A, "count": 2,
                                                             "msa": {"precomputed_msa_dir": str(tmp_path / "msa")}}}]}]
    (tmp_path / "in.json").write_text(json.dumps(job))
    staged = next(protenix_json.stage(tmp_path / "in.json", tmp_path / "jobs").glob("*.yaml"))

    searched, got = [], {}
    monkeypatch.setattr(W, "search_msas", lambda path, chains, *a, **k: searched.extend(chains))
    monkeypatch.setattr(W, "_paired_a3ms", lambda *a, **k: searched.append("paired"))
    monkeypatch.setattr(W, "_sidecar_msa_features", lambda side, feats, *a, **k: got.update(side=side) or {})

    class Stop(Exception):
        pass

    class Fake:
        _prefetch = None
        _prefetch_dirs: dict = {}
        lease_ahead = None
        _opendde_inputs = W._WorkerState._opendde_inputs
        _host_inputs = W._WorkerState._host_inputs
        _prefetch_next = W._WorkerState._prefetch_next

        def _maybe_ref_bf16(self):
            raise Stop

    cfg = {"model": "opendde", "msa_dir": str(tmp_path / "cache"), "msa_cache_only": True,
           "template_structures": str(tmp_path / "tmpl"), "diffusion_samples": 1, "output_format": "cif"}
    try:
        W._WorkerState._fold_opendde(Fake(), staged, cfg)
    except Stop:
        pass
    assert searched == []                                  # nothing searched, no paired search, no cache-only refusal
    assert got["side"]["unpaired_msa"] == {"A": u, "B": u}  # the JSON's own alignments reach the features
