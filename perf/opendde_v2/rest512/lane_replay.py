"""Card-free replay of the host lane's queue during the confidence stage of one fold: how long the lane works
after the chip has finished its last sample.

The served fold enqueues, in this order on the one-worker lane: distogram logits, contact probabilities, then one
`_postprocess_read` per sample (untilize of the pae and pde logits and the block biases, single track, plddt head,
softmaxes, pTM/ipTM, chain keys, fp32 logits kept for the upstream writer). The chip needs `--chip-s` seconds a
sample and hands sample k to the lane when it is done. This runs the same jobs once each, in that order, with no
best-of, and reports the lane's total and how much of it is left when the chip is done.

    python lane_replay.py --ckpt opendde_v2_rc_bf16.pt --n 512 [--samples 5] [--chip-s 0.31]
ttnn is not imported (its host tilize asks for the cluster), so the untilize of each sample's reads is NOT in the
number: the lane time printed is a lower bound. Weights are the checkpoint's confidence head and the activations
are random, so this is timing only.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve()
ROOT = HERE.parents[3]
sys.path[:0] = [str(ROOT), str(HERE.parents[1] / "conftail")]
import host_replay as HR  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--n", type=int, nargs="+", default=[512])
    ap.add_argument("--samples", type=int, default=5)
    ap.add_argument("--chains", type=int, default=5)
    ap.add_argument("--chip-s", type=float, default=0.31, help="chip seconds a confidence sample (census, at clock)")
    ap.add_argument("--rounds", type=int, default=3)
    a = ap.parse_args()
    from tt_bio.confidence_export import DISTOGRAM_GRID
    from tt_bio.protenix_output import contact_probs
    CH = HR.lift("ConfidenceHead", ["_g", "_bias", "_s_path", "_plddt_logits", "_postprocess", "_ptm_iptm",
                                    "_chain_confidence"], path=ROOT / "tt_bio/protenix.py")
    w = HR.conf_weights(a.ckpt)
    ch = CH.__new__(CH)
    ch._w = {k: v for k, v in w.items() if not k.startswith("distogram_head.")}
    ch._c_s = ch._w["input_strunk_ln.weight"].shape[0]
    nblk = 1 + max(int(k.split(".")[2]) for k in ch._w if k.startswith("pairformer_stack.blocks."))
    H = ch._w["pairformer_stack.blocks.0.attention_pair_bias.linear_nobias_z.weight"].shape[0]
    nbins = ch._w["linear_no_bias_pae.weight"].shape[0]
    ch._bias_scale, ch._gf = [1.0] * nblk, {}
    dw, db = w["distogram_head.linear.weight"].float(), w["distogram_head.linear.bias"].float()
    grid = DISTOGRAM_GRID["opendde-v2"]
    torch.manual_seed(0)
    tile = lambda x: x.to(torch.bfloat16)
    for N in a.n:
        NA = int(N * 7.8)
        asym = torch.zeros(N, dtype=torch.long)
        for c in sorted(torch.randperm(N - 1)[: a.chains - 1].add(1).tolist()):
            asym[c:] += 1
        feats = {"asym_id": asym, "atom_to_token_idx": torch.sort(torch.randint(0, N, (NA,))).values,
                 "atom_to_tokatom_idx": torch.randint(0, ch._w["plddt_weight"].shape[0], (NA,))}
        s_t = torch.randn(N, ch._c_s)
        z_trunk = torch.randn(N, N, dw.shape[1])
        reads = [[tile(torch.randn(1, N, N, nbins)), tile(torch.randn(1, N, N, nbins)),
                  *(tile(torch.randn(1, H, N, N)) for _ in range(nblk))] for _ in range(a.samples)]

        def sample(rd):
            t0 = time.perf_counter()
            pae, pde, *biases = rd
            t1 = time.perf_counter()
            out = ch._postprocess(pae.float().reshape(N, N, -1), pde.float().reshape(N, N, -1),
                                  ch._plddt_logits(ch._s_path(s_t, biases), feats), feats, True)
            return out, t1 - t0, time.perf_counter() - t1

        for rnd in range(a.rounds):
            t0 = time.perf_counter()
            d = F.linear(z_trunk.float(), dw, db)
            dl = d + d.transpose(0, 1)
            contact_probs(dl, grid=grid)
            t_dist = time.perf_counter() - t0
            per = [sample(rd)[1:] for rd in reads]
            lane = t_dist + sum(u + p for u, p in per)
            # the lane starts sample k no earlier than the chip hands it over at (k+1) * chip_s
            t = t_dist
            for k, (u, p) in enumerate(per):
                t = max(t, (k + 1) * a.chip_s) + u + p
            chip_done = a.samples * a.chip_s
            print(json.dumps({"N": N, "round": rnd, "threads": torch.get_num_threads(),
                              "load": round(os.getloadavg()[0], 1), "distogram_contact_s": round(t_dist, 3),
                              "post_s": [round(p, 3) for _, p in per],
                              "lane_total_s": round(lane, 3), "chip_done_s": round(chip_done, 3),
                              "stage_end_s": round(t, 3), "lane_after_chip_s": round(t - chip_done, 3)}), flush=True)


if __name__ == "__main__":
    main()
