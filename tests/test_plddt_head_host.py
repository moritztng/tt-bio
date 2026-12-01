"""The host pLDDT head (`ConfidenceHead._plddt_logits`) against an f64 per-atom gather reference. CPU only."""
import torch
import torch.nn.functional as F


def test_plddt_logits_match_f64_gather():
    from tt_bio.protenix import ConfidenceHead
    g = torch.Generator().manual_seed(0)
    N, C, S, B, NA = 96, 64, 24, 50, 700
    w = {"plddt_weight": (torch.randn(S, C, B, generator=g) * 0.05).bfloat16(),
         "plddt_ln.weight": (1 + 0.1 * torch.randn(C, generator=g)).bfloat16(),
         "plddt_ln.bias": (0.1 * torch.randn(C, generator=g)).bfloat16()}
    head = object.__new__(ConfidenceHead)
    head._w, head._gf, head._c_s = w, {}, C
    s = torch.randn(N, C, generator=g)
    feats = {"atom_to_token_idx": torch.sort(torch.randint(0, N, (NA,), generator=g)).values,
             "atom_to_tokatom_idx": torch.randint(0, S, (NA,), generator=g)}
    out = head._plddt_logits(s, feats)
    assert torch.equal(head._plddt_logits(s, feats), out)          # the cached weight layout is reused as is
    a2t, a2ta = feats["atom_to_token_idx"], feats["atom_to_tokatom_idx"]
    aln = F.layer_norm(s.double()[a2t], (C,)) * w["plddt_ln.weight"].double() + w["plddt_ln.bias"].double()
    ref = torch.einsum("nc,ncb->nb", aln, w["plddt_weight"].double()[a2ta])
    assert out.shape == (NA, B) and out.dtype == torch.float32
    assert (out.double() - ref).abs().max() < 1e-5
