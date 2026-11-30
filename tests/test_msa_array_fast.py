"""The one-pass `sequences_to_array` and the bincount profile give exactly what the per-row loop and the
(rows, cols, types) comparison gave. Runs on CPU."""
import random

import numpy as np

from tt_bio._vendor.mol1 import msa_utils as U
from tt_bio._vendor.mol1.constants import MSA_PROTEIN_SEQ_TO_ID, MSA_RNA_SEQ_TO_ID, PROTEIN_CHAIN, RNA_CHAIN


def _loop(sequences, cmap):
    """`sequences_to_array` as it was: one row at a time."""
    lut = np.full(128, -1, dtype=np.int32)
    for char, val in cmap.items():
        lut[ord(char)] = val
    rows, cols = len(sequences), sum(1 for c in sequences[0] if c in cmap)
    msa_arr, del_arr = np.zeros((rows, cols), dtype=np.int32), np.zeros((rows, cols), dtype=np.int32)
    for i, seq in enumerate(sequences):
        mapped = lut[np.frombuffer(seq.encode("ascii"), dtype=np.uint8)]
        aligned_mask = mapped >= 0
        aligned_vals = mapped[aligned_mask]
        del_counts = np.diff(np.cumsum(~aligned_mask)[aligned_mask], prepend=0)
        n = min(len(aligned_vals), cols)
        msa_arr[i, :n] = aligned_vals[:n]
        del_arr[i, :n] = del_counts[:n]
    return msa_arr, del_arr


def _alignment(rng, cmap, cols, rows):
    up, low = [c for c in cmap if not c.islower()], "acdefghiklmnpqrstvwy"
    seqs = ["".join(rng.choice(up) for _ in range(cols))]
    for _ in range(rows - 1):
        n = rng.choice([cols, cols, cols, cols - 3, cols + 2, 0, 1])     # short, long and empty rows too
        s = []
        for _ in range(n):
            s.append("".join(rng.choice(low) for _ in range(rng.choice([0, 0, 0, 1, 4]))))   # insertions before
            s.append(rng.choice(up))
        s.append("".join(rng.choice(low) for _ in range(rng.choice([0, 0, 3]))))             # trailing insertion
        seqs.append("".join(s))
    return seqs


def test_one_pass_equals_the_row_loop():
    rng = random.Random(0)
    for ctype, cmap in ((PROTEIN_CHAIN, MSA_PROTEIN_SEQ_TO_ID), (RNA_CHAIN, MSA_RNA_SEQ_TO_ID)):
        for cols, rows in ((1, 1), (7, 40), (33, 300), (64, 2)):
            seqs = _alignment(rng, cmap, cols, rows)
            want, got = _loop(seqs, cmap), U.MSACore.sequences_to_array(seqs, ctype)
            for w, g in zip(want, got):
                assert w.dtype == g.dtype and w.shape == g.shape and np.array_equal(w, g), (ctype, cols, rows)
    lead = ["ACDE", "aaACDE", "A", "", "ccc", "ACDEFG"]                   # leading insertion, all-insertion, overlong
    for w, g in zip(_loop(lead, MSA_PROTEIN_SEQ_TO_ID), U.MSACore.sequences_to_array(lead, PROTEIN_CHAIN)):
        assert np.array_equal(w, g)


def test_residue_counts_equals_the_broadcast_compare():
    g = np.random.default_rng(0)
    for rows, cols, k in ((1, 1, 32), (50, 17, 32), (300, 64, 5)):
        msa = g.integers(-2, k + 3, (rows, cols)).astype(np.int32)       # ids outside [0, k) count nowhere
        want = (msa[..., None] == np.arange(k)).sum(axis=0)
        got = U.residue_counts(msa, k)
        assert want.shape == got.shape and np.array_equal(want, got)
        assert np.array_equal((want / rows).astype(np.float32), (got / rows).astype(np.float32))
