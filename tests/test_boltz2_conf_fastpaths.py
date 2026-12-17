"""Card-free unit tests for Boltz-2 non-trunk/non-diffusion fast paths and per-fold caches."""
from __future__ import annotations

import torch

from tt_bio import boltz2 as B


def _make_rel_pos_feats(n: int = 40):
    asym = torch.cat([torch.zeros(n // 2, dtype=torch.long), torch.ones(n - n // 2, dtype=torch.long)])
    entity = torch.cat([torch.zeros(n // 2, dtype=torch.long), torch.ones(n - n // 2, dtype=torch.long)])
    res = torch.cat([torch.arange(n // 2), torch.arange(n - n // 2)])
    tok = torch.arange(n)
    sym = asym.clone()
    return {
        "asym_id": asym.unsqueeze(0),
        "residue_index": res.unsqueeze(0),
        "entity_id": entity.unsqueeze(0),
        "token_index": tok.unsqueeze(0),
        "sym_id": sym.unsqueeze(0),
        "cyclic_period": torch.zeros(1, n, dtype=torch.long),
    }


def test_rel_pos_joint_index_lut_matches_unique_and_forward():
    torch.manual_seed(0)
    enc = B.RelativePositionEncoder(token_z=16, r_max=32, s_max=2, fix_sym_check=True, cyclic_pos_enc=False)
    feats = _make_rel_pos_feats(48)

    d_res, d_tok, d_ch, same_ent = enc.index_features(feats)
    n_pos, n_chain = 2 * enc.r_max + 2, 2 * enc.s_max + 2
    ids = ((d_res * n_pos + d_tok) * 2 + same_ent.long()) * n_chain + d_ch
    ref_uniq, ref_inv = torch.unique(ids, return_inverse=True)
    ref_idx = (ref_inv + 1).to(torch.int32)

    idx, uniq = enc.joint_index(feats)
    assert torch.equal(idx, ref_idx)
    assert torch.equal(uniq, ref_uniq)

    cache = {}
    idx_c, tab_c = enc.joint_table(feats, cache=cache)
    assert torch.equal(idx_c, ref_idx)
    assert len(cache) == 1

    # Second encoder with identical geometry reuses the cached (index, uniq) with its own weights.
    enc2 = B.RelativePositionEncoder(token_z=16, r_max=32, s_max=2, fix_sym_check=True, cyclic_pos_enc=False)
    idx_c2, tab_c2 = enc2.joint_table(feats, cache=cache)
    assert idx_c2 is idx_c
    assert torch.allclose(tab_c[idx_c], enc(feats), atol=1e-6, rtol=0)
    assert torch.allclose(tab_c2[idx_c2], enc2(feats), atol=1e-6, rtol=0)


def test_rel_pos_joint_index_large_keyspace_fallback():
    torch.manual_seed(1)
    # max_id = 302 * 302 * 2 * 6 > 200_000 forces the torch.unique fallback branch.
    enc = B.RelativePositionEncoder(token_z=8, r_max=150, s_max=2, fix_sym_check=True, cyclic_pos_enc=False)
    feats = _make_rel_pos_feats(16)
    idx, tab = enc.joint_table(feats)
    assert torch.allclose(tab[idx], enc(feats), atol=1e-6, rtol=0)


def test_one_hot_gather_matches_bmm_including_padding_and_multiplicity():
    torch.manual_seed(2)
    Bsz, M, N, D = 1, 64, 17, 13
    one_hot = torch.zeros(Bsz, M, N)
    # Leave last 5 rows all-zero (padding atoms)
    chosen = torch.randint(0, N, (Bsz, M - 5))
    one_hot[:, :M - 5, :].scatter_(2, chosen.unsqueeze(-1), 1.0)

    vals = torch.randn(Bsz, N, D)
    cache = {}
    ref = torch.bmm(one_hot.float(), vals)
    got = B._one_hot_gather(one_hot, vals, cache=cache, cache_key="map")
    assert torch.equal(got, ref)
    assert "map" in cache

    # Multiplicity > 1 (e.g. 5 diffusion samples sharing one atom->token map)
    vals_m = torch.randn(5 * Bsz, N, D)
    ref_m = torch.bmm(one_hot.float().repeat_interleave(5, 0), vals_m)
    got_m = B._one_hot_gather(one_hot, vals_m, cache=cache, cache_key="map")
    assert torch.equal(got_m, ref_m)


def test_atom_window_tokens_cached_matches_uncached():
    torch.manual_seed(3)
    Bsz, K, W, H, N = 1, 4, 32, 128, 20
    M = K * W
    one_hot = torch.zeros(Bsz, M, N)
    chosen = torch.randint(0, N, (Bsz, M - 7))
    one_hot[:, :M - 7, :].scatter_(2, chosen.unsqueeze(-1), 1.0)
    idx_mat = B.get_indexing_matrix(K, W, H, one_hot.device)
    to_keys = lambda x: B.single_to_keys(x, idx_mat, W, H)

    q0, k0, keep0 = B.atom_window_tokens(one_hot, to_keys, K, W, H)
    cache = {}
    q1, k1, keep1 = B.atom_window_tokens(one_hot, to_keys, K, W, H, cache=cache)
    q2, k2, keep2 = B.atom_window_tokens(one_hot, to_keys, K, W, H, cache=cache)
    assert torch.equal(q0, q1) and torch.equal(k0, k1) and torch.equal(keep0, keep1)
    assert torch.equal(q0, q2) and torch.equal(k0, k2) and torch.equal(keep0, keep2)
    assert "atom_to_token_idx" in cache


def test_confidence_heads_device_keeps_logits_and_probs_in_dram():
    import ast
    from pathlib import Path

    src_path = Path(B.__file__).with_name("tenstorrent.py")
    src_text = src_path.read_text()
    tree = ast.parse(src_text)
    cls = next(
        n for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name == "ConfidenceHeadsDevice"
    )
    methods = {n.name: ast.get_source_segment(src_text, n) for n in cls.body if isinstance(n, ast.FunctionDef)}
    for name in ("_reduce", "contact_from_z"):
        assert name in methods, f"ConfidenceHeadsDevice.{name} missing"
        assert "L1_MEMORY_CONFIG" not in methods[name], (
            f"ConfidenceHeadsDevice.{name} must keep [1,P,P,64] logits/probs in DRAM: stock ttnn.linear "
            "allocates ~1.44 MB/core of static CBs at P=544..704 and clashes with L1 buffers"
        )
