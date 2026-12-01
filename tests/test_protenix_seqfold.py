# Integration test: sequence -> build_protein_features -> on-device Protenix.fold ->
# valid structure + pLDDT, with no protenix dependency. Covers the assembled data pipeline
# + model + confidence head. Gated on the v2 checkpoint.
import os
import pytest

CKPT = os.environ.get("PROTENIX_CKPT", os.path.expanduser("~/protenix_ckpt/protenix-v2.pt"))

pytestmark = [
    pytest.mark.device,
    pytest.mark.skipif(not os.path.exists(CKPT), reason="needs the v2 checkpoint"),
]


def test_protenix_sequence_to_structure():
    import torch
    import ttnn
    from tt_bio.tenstorrent import get_device
    from tt_bio.protenix import Protenix
    from tt_bio.protenix_data import build_protein_features

    feats = build_protein_features("GSSGSSGQITLWQRPLVT")
    dev = get_device()
    ckc = ttnn.init_device_compute_kernel_config(
        dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4,
        fp32_dest_acc_en=True, packer_l1_acc=True,
    )
    model = Protenix.load_from_checkpoint(CKPT, compute_kernel_config=ckc, device=dev)
    coords, conf = model.fold(feats, n_step=8, n_sample=1, seed=0, return_confidence=True)
    x = coords[0]
    rg = float((x - x.mean(0)).pow(2).sum(-1).mean().sqrt())
    plddt = float(conf["plddt"])
    assert bool(torch.isfinite(coords).all()), "non-finite coords"
    assert rg > 5.0, f"structure collapsed (Rg {rg})"
    assert 0.0 <= plddt <= 1.0, f"pLDDT {plddt} out of range"
