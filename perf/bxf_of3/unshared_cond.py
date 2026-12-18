#!/usr/bin/env python3
"""Does the batched rollout's win survive DISTINCT conditioning? (bxf-of3 pass 23)

`fold_timeline --samples S` measured the sampler at k(2)=1.45 fast / 1.49 normal, and that
looked like a `fold_many` was worth building. But `_denoise_samples`'s own docstring says
where an S>1 win comes from, and it is not the axis: the samples of one step SHARE their
noise level, so `si` is one tensor, `shared` is True, the DiT's conditioning linears run once
instead of S times, and the per-block pair bias stays [1, 16, N, N] and broadcasts. It also
says the atom transformers are device-bound and scale with S (235.05 s per sample vs 235.14 s
batched at 730 tokens on Wormhole), so they contribute nothing.

B DISTINCT targets share none of that: each member brings its own si and its own zij, so the
conditioning linears run B times and the pair bias is [B, 16, N, N]. If the measured k is
mostly the shared-conditioning effect, `fold_many` buys far less than the S curve implies and
the port is not worth writing.

This splits the two. `--unshared` hands `_denoise_samples` a distinct `si` per sample (a clone
of the same values, so the arithmetic is unchanged and the output must not move), which flips
`shared` to False and makes the DiT conditioning run per member -- exactly the B-targets cost
for the conditioning half. The pair bias stays shared; that half is priced separately.

    TT_VISIBLE_DEVICES=22 ... python3 perf/bxf_of3/unshared_cond.py --fast --samples 2 \
        --unshared --out out/u2.json
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import statistics
import sys
import time
from pathlib import Path

TREE = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--samples", type=int, default=2)
    ap.add_argument("--unshared", action="store_true")
    ap.add_argument("--member-cond", dest="member_cond", action="store_true",
                    help="give every member its OWN pair and atom conditioning (the fold_many shape)")
    # Which of the three to give a member axis. The first dry run stacked all of them and
    # died in openfold3_atom_transformer._invariants, which reshapes to a hardcoded leading 1
    # (`ttnn.reshape(zb, (1, nb, nq, nk, H))`). Since _denoise_samples already says the atom
    # transformers are device-bound and scale with S, a port gains nothing by stacking them,
    # so `--stack zij` is the shape worth pricing: batch the token DiT, loop the atom legs.
    ap.add_argument("--stack", default="cl_pad,plm,zij")
    ap.add_argument("--atom-loop", dest="atom_loop", action="store_true",
                    help="loop the atom encoder/decoder per member, batch the token DiT only "
                         "(the shape a cross-target fold_many is forced into)")
    ap.add_argument("--mps", type=int, default=None,
                    help="max_parallel_samples; the default 5 chunks S=8 into 5+3 and caps the "
                         "member axis below the width being priced")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--tree", type=Path, default=None)   # the shared .33 lane passes it
    a = ap.parse_args()
    global TREE
    TREE = (a.tree or TREE).resolve()
    for p in (TREE, TREE / "scripts" / "gpu_vs_tt", TREE / "perf"):
        sys.path.insert(0, str(p))
    import clocksample
    import ttnn
    import tt_baseline as B
    import tt_bio.openfold3_fold as F
    import tt_bio.tenstorrent as _T
    from tt_bio.main import (_detect_p300_devices, _find_ttnn_mesh_graph_descriptor,
                             _resolve_sampling_steps)
    if _detect_p300_devices() and not os.environ.get("TT_MESH_GRAPH_DESC_PATH"):
        mgd = _find_ttnn_mesh_graph_descriptor("p150_mesh_graph_descriptor.textproto")
        if mgd:
            os.environ["TT_MESH_GRAPH_DESC_PATH"] = mgd
    B.SAMPLING_STEPS = _resolve_sampling_steps(None, "openfold3")
    if a.mps:
        # fold() reads this as a module global when the caller passes none, and build_fold does
        # not expose it. Setting it here keeps all S members in ONE diffusion-module call, which
        # is the width the member axis is being measured at; left at 5, S=8 would silently be
        # two chunks and read back as a width-5 result.
        F.DEFAULT_MAX_PARALLEL_SAMPLES = a.mps
    fx = TREE / "perf" / "size512" / "fixtures"
    one_fold = B.build_fold("openfold3", TREE / ".msa_xmodel_openfold3_512",
                            fx / "cdk2x2_512.yaml", fx / "cdk2x2_512.a3m",
                            samples=a.samples, fast=a.fast)[0]
    one_fold()                                               # cold: compiles
    models = [o for o in gc.get_objects() if isinstance(o, F.OpenFold3)]
    assert len(models) == 1, f"expected one OpenFold3, got {len(models)}"
    m = models[0]
    dev = m.device

    dm = m.sampler.dm
    orig = dm._denoise_samples
    n_cloned = [0]

    def unshared(samples, *args, **kw):
        """Give every sample its OWN si tensor. Same values, so the output must not move;
        `shared` goes False, so the DiT conditioning runs per member, as B targets would."""
        if len(samples) > 1:
            new = []
            for (si, rl, xl, t) in samples:
                c = ttnn.clone(si)
                n_cloned[0] += 1
                new.append((c, rl, xl, t))
            try:
                return base(new, *args, **kw)
            finally:
                for (c, _r, _x, _t) in new:
                    ttnn.deallocate(c)
        return base(samples, *args, **kw)

    # --member-cond goes one level deeper than --unshared: it hands `_denoise_samples` a
    # cl_pad, plm and zij with a LEADING MEMBER AXIS instead of the shared [1, ...] the samples
    # path relies on, which is the exact shape a cross-target fold_many produces. Every member
    # gets a COPY of the one target's conditioning, so the arithmetic is unchanged and the pLDDT
    # must stay bit-identical to the shared arm; what changes is that the DiT's per-block pair
    # bias becomes [S, 16, N, N] instead of [1, 16, N, N] and stops broadcasting, and the atom
    # legs read a per-member cl/plm. That is the half of the fold_many cost I have only been
    # able to estimate (~0.095 s a target at B=2 from the 400 GB/s clone roof), and it is also
    # the first thing in the port that can simply REFUSE on device.
    #
    # The gather indices stay shared on purpose: every member here is the same target, so the
    # indices are valid for all of them, and offsetting them is the port's own problem.
    held: list = []
    stacked: dict = {}

    def member_cond(samples, cl_pad, plm, zij, *rest, **kw):
        """The stacked copies are keyed on the SOURCE tensors, not memoised once.

        The fold rebuilds `zij` / `cl_pad` / `plm` and frees the previous fold's, so a cache
        built on the first call and never reset makes rep 2 replay its captured graph against
        rep 1's freed tensor: the first op to touch the stale side throws
        `TT_THROW storage.cpp:60` (seen at `ql_at_np`'s `ttnn.add`). Rebuilding whenever any
        source identity changes keeps one stack alive per fold and no more."""
        S = len(samples)
        if S > 1:
            src = (cl_pad, plm, zij)
            if stacked.get("src") is None or any(
                    x is not y for x, y in zip(stacked["src"], src)):
                for t in held:
                    try:
                        ttnn.deallocate(t)
                    except Exception:            # already gone with its fold; not an error
                        pass
                held.clear()
                stacked.clear()
                want = {x for x in a.stack.split(",") if x}
                for name, t in (("cl_pad", cl_pad), ("plm", plm), ("zij", zij)):
                    if name in want and t is not None and int(t.shape[0]) == 1:
                        st = _T.stack_samples([t] * S)
                        stacked[name] = st
                        held.append(st)
                    else:
                        stacked[name] = t
                stacked["src"] = src
            cl_pad = stacked.get("cl_pad", cl_pad)
            plm = stacked.get("plm", plm)
            zij = stacked.get("zij", zij)
        return mid(samples, cl_pad, plm, zij, *rest, **kw)

    # --atom-loop is the last unpriced term. A cross-target fold_many CANNOT batch the atom
    # encoder/decoder: `--member-cond --stack cl_pad,plm` died in
    # openfold3_atom_transformer._invariants, whose `ttnn.reshape(zb, (1, nb, nq, nk, H))`
    # hardcodes a leading 1. The port therefore has to run the atom legs once per member and
    # batch only the token DiT. _denoise_samples' own docstring says that costs no DEVICE work
    # (235.05 s per sample against 235.14 s batched), but it does cost the dispatch the batched
    # call was amortising, and width 4 only clears the bar by 0.26 s fast / 0.15 s normal.
    #
    # This is the original call graph with the two atom legs unrolled and NOTHING else changed:
    # same ops, same order per member, one DiT call over the stacked token rep. It is not an
    # approximation of the port's shape, it is that shape.
    def atom_loop(samples, cl_pad, plm, zij, atom_mask_col, atom_mask_col_na,
                  atom_to_token_idx_tt, enc_key_block_idxs_tt, enc_valid_mask,
                  enc_mask_bias, atom_to_token_mean_tt, token_mask_pad_tt,
                  tok_mask_col_pad_tt, n_atom, NP, nb, n_token, n_tok_pad,
                  sigma_data, cache, edm=True):
        S = len(samples)
        if S == 1:
            return orig(samples, cl_pad, plm, zij, atom_mask_col, atom_mask_col_na,
                        atom_to_token_idx_tt, enc_key_block_idxs_tt, enc_valid_mask,
                        enc_mask_bias, atom_to_token_mean_tt, token_mask_pad_tt,
                        tok_mask_col_pad_tt, n_atom, NP, nb, n_token, n_tok_pad,
                        sigma_data, cache, edm=edm)
        # A member axis on cl_pad/plm is the thing the atom legs refuse, so under --atom-loop
        # they take member k's slice; shared conditioning (shape [1, ...]) is passed through.
        def slice_k(t, k):
            return t if t is None or int(t.shape[0]) == 1 else t[k:k + 1]

        si = samples[0][0]
        shared = all(x[0] is si for x in samples)
        glue = dm._si_glue(si, n_token) if shared else None
        ql_list, ai = [], []
        for k, (si_k, rl_k, _xl, _t) in enumerate(samples):
            cl_k, plm_k = slice_k(cl_pad, k), slice_k(plm, k)
            ql_pad = dm.npe.ql_at_np(cl_k, rl_k)
            ql_k = dm.enc_at(ql_pad, cl_k, plm_k, slice_k(atom_mask_col, k),
                             enc_key_block_idxs_tt, enc_valid_mask, enc_mask_bias,
                             n_atom, NP, nb, cache=cache)
            ttnn.deallocate(ql_pad)
            ql_list.append(ql_k)
            ai.append(dm._pre_dit(ql_k, si_k, atom_to_token_mean_tt, n_token, n_tok_pad,
                                  si_proj=glue)[0])
        if glue is not None:
            ttnn.deallocate(glue)
        a_b = _T.stack_samples(ai)
        s_b = si if shared else _T.stack_samples([x[0] for x in samples])
        for t in ai:
            ttnn.deallocate(t)
        a_b = dm.dit(a_b, s_b, zij, token_mask_pad_tt, tok_mask_col_pad_tt, cache=cache)
        if s_b is not si:
            ttnn.deallocate(s_b)
        out = []
        for k, (_si, _rl, xl_k, t_k) in enumerate(samples):
            rl_u = dm._decode(a_b[k:k + 1], ql_list[k], slice_k(cl_pad, k), slice_k(plm, k),
                              slice_k(atom_mask_col, k), atom_to_token_idx_tt,
                              enc_key_block_idxs_tt, enc_valid_mask, enc_mask_bias,
                              n_atom, NP, nb, cache)
            out.append(dm._edm(xl_k, rl_u, atom_mask_col_na, t_k, sigma_data) if edm else rl_u)
        ttnn.deallocate(a_b)
        return out

    # The three arms COMPOSE, innermost first: atom_loop is the call graph, unshared gives
    # every member its own si, member_cond gives every member its own pair. All three together
    # are the cross-target fold_many shape with nothing left shared but the gather indices.
    base = atom_loop if a.atom_loop else orig
    mid = unshared if a.unshared else base
    if a.member_cond:
        dm._denoise_samples = member_cond
    elif a.unshared or a.atom_loop:
        dm._denoise_samples = mid

    # Bracket the sampler alone, synced, the same way fold_timeline does.
    rec = {"n": 0, "synced_s": 0.0}
    saved = m.sampler

    def bracket(*args, **kw):
        ttnn.synchronize_device(dev)
        t0 = time.perf_counter()
        r = saved(*args, **kw)
        ttnn.synchronize_device(dev)
        rec["n"] += 1
        rec["synced_s"] += time.perf_counter() - t0
        return r

    m.sampler = bracket
    walls, samplers, plddts = [], [], []
    try:
        with clocksample.during(period=0.25) as clk:
            for _ in range(a.reps):
                rec["n"] = 0
                rec["synced_s"] = 0.0
                t0 = time.perf_counter()
                fold_s, out = one_fold()
                walls.append(round(time.perf_counter() - t0, 4))
                samplers.append(round(rec["synced_s"], 4))
                plddts.append(out.get("plddt", out.get("complex_plddt"))
                              if isinstance(out, dict) else None)
    finally:
        m.sampler = saved
        dm._denoise_samples = orig
    cs = clk.summary().get(0) or {}
    res = {"fast": a.fast, "samples": a.samples, "unshared": a.unshared,
           "atom_loop": a.atom_loop, "mps": a.mps,
           "member_cond": a.member_cond, "stack_arg": a.stack,
           "stacked": sorted(k for k, v in stacked.items()
                             if k != "src" and hasattr(v, "shape") and int(v.shape[0]) > 1),
           "clones": n_cloned[0], "wall_s": walls, "sampler_s": samplers,
           "sampler_median_s": round(statistics.median(samplers), 4),
           "sampler_per_sample_s": round(statistics.median(samplers) / a.samples, 4),
           "plddt": plddts, "aiclk_median": cs.get("median"), "aiclk_min": cs.get("min"),
           "loadavg": os.getloadavg()[0]}
    print(json.dumps(res), flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=2) + "\n")


if __name__ == "__main__":
    main()
