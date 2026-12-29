"""Boltz-2's online search of a heteromer nests the paired search inside its own single_flight.

Both used the lock ``paired-v2/.{complex}.lock``, and a flock taken twice through two open files
blocks even within one process, so every heteromer with ``--use_msa_server`` hung before folding.
"""
import multiprocessing as mp

from tt_bio import main
from tt_bio.cache import paired_msa_dir, seq_hash

A = "MKTAYIAKQRQISFVKSHFSRQ"
B = "GSHMLEDPVDAFWKLRAA"


def _search(msa_dir):
    main.run_mmseqs2 = lambda seqs, *a, **k: [f">101\n{s}\n" for s in seqs]
    main.search_boltz2_msas({seq_hash(s): s for s in (A, B)}, "t", msa_dir, use_msa=True, msa_db_path=None,
                            use_envdb=False, msa_url="http://unused", msa_strategy="greedy", msa_user=None,
                            msa_pass=None, api_key=None)


def test_online_heteromer_search_does_not_wait_on_its_own_lock(tmp_path):
    p = mp.get_context("fork").Process(target=_search, args=(tmp_path,))
    p.start()
    p.join(20)
    hung = p.is_alive()
    if hung:
        p.kill()
        p.join()
    assert not hung, "search_boltz2_msas deadlocked on its own paired-MSA lock"
    assert p.exitcode == 0
    pdir = paired_msa_dir(tmp_path, [A, B])
    for s in (A, B):
        assert (pdir / f"{seq_hash(s)}.csv").is_file()
        assert (pdir / f"{seq_hash(s)}.a3m").is_file()
