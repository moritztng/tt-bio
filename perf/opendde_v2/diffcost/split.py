"""Per-section device time of one batched diffusion denoise, on a real fold's conditioning.

Patches `protenix.DiffusionModule.rollout_device`: the first call in a process captures each section of
`_denoise_device_m` as its own trace on that fold's cond and M, replays it REPS times, and appends one JSON line
per section to $SPLIT_OUT (ms per call, AICLK min/median/max sampled during the replays). Then the fold runs as it
would. Sections:
  cond    fourier LN + linear + the two conditioning transitions
  enc     r projection + atom encoder (atxE)
  pool    linear_q + relu + token mean pool + the s path
  dit     the 24-block token DiT + layernorm_a
  apb     the DiT's 24 AttentionPairBias calls alone (q/k/v projection, attention, recentre), same inputs
  apb_norec  the same with the recentre off (recentred DiTs only); apb - apb_norec is the recentre
  dec     linear_a + broadcast + atom decoder (atxD) + layernorm_q + linear_out
  step    the whole `_denoise_device_m`
dit - apb is the DiT's adaLN, gates and transitions. Sum of sections vs step checks the split.
"""
import json
import os
import sys
import time

import torch
import ttnn

from tt_bio import protenix as P
import tt_bio.tenstorrent as _T

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import clocksample  # noqa: E402  perf/clocksample.py

REPS = int(os.environ.get("SPLIT_REPS", "20"))
OUT = os.environ.get("SPLIT_OUT", "split.jsonl")
_orig = P.DiffusionModule.rollout_device
_done = [False]


def _time(dm, name, run, meta):
    dev = dm.dev
    for _ in range(2):
        y = run()
    ttnn.synchronize_device(dev)
    tid, y = _T.capture_trace(dev, run)
    ttnn.synchronize_device(dev)
    with clocksample.during(period=0.5) as clk:
        t0 = time.perf_counter()
        for _ in range(REPS):
            ttnn.execute_trace(dev, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(dev)
        dt = (time.perf_counter() - t0) / REPS
    ttnn.release_trace(dev, tid)
    s = clk.summary().get(0, {})
    rec = dict(meta, section=name, ms=round(dt * 1e3, 3), reps=REPS, aiclk_min=s.get("min"),
               aiclk_med=s.get("median"), aiclk_max=s.get("max"), aiclk_n=s.get("n"))
    with open(OUT, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print("[split]", json.dumps(rec), flush=True)
    return y


def split(dm, x, cond):
    M, N = int(x.shape[0]), int(x.shape[1])
    NT = int(cond["s_inputs"].shape[0])
    meta = {"arm": os.environ.get("SPLIT_ARM"), "M": M, "N": N, "NT": NT, "dtype": str(dm.dtype), "dit_dtype": str(dm._dit_dtype),
            "levers": sorted(_T._LEVERS) if hasattr(_T, "_LEVERS") else None, "time": time.strftime("%FT%TZ", time.gmtime())}
    t_hat = torch.tensor([10.0])
    fou, r = dm._step_inputs(x.float(), t_hat)
    fou_dev, r_dev = dm._up(fou.contiguous()), dm._up(r.contiguous())
    E, DE = "atom_attention_encoder.", "atom_attention_decoder."
    mt = cond["mask_trunked"].float()
    c_la, p = cond["c_la_dev"], cond["p_dev"]
    c_la_1 = c_la if len(c_la.shape) == 3 else ttnn.reshape(c_la, (1, N, 128))
    Smean_m, S_m = dm._pool_mats(cond, M)
    if "dit_block_biases" not in cond:
        cond["dit_block_biases"] = dm._dit_block_biases(cond["dit_z"], cond.get("structural_pair_attn_bias"))
    biases = cond["dit_block_biases"]

    def s_cond():
        nn_ = dm._lin(dm._ln(fou_dev, "diffusion_conditioning.layernorm_n.weight"),
                      "diffusion_conditioning.linear_no_bias_n.weight")
        ssb = cond["ss_base"]; cs = ssb.shape[-1]
        ss = (ttnn.add(ssb, ttnn.reshape(nn_, (1, 1, cs))) if len(ssb.shape) == 3
              else ttnn.reshape(ttnn.add(ssb, nn_), (1, NT, cs)))
        for t in dm._cond_transitions:
            ss = ttnn.add(ss, ttnn.reshape(t(ss), tuple(ss.shape)))
        return ss
    s_single = _time(dm, "cond", s_cond, meta)

    def s_enc():
        q_l = ttnn.add(dm._lin(r_dev, E + "linear_no_bias_r.weight"), c_la_1)
        return dm.atxE(q_l, c_la_1, p, mt, bias_cache=cond.get("atxE_bias"), multiplicity=M,
                       terms=cond.get("atxE_terms"))
    q_out = _time(dm, "enc", s_enc, meta)

    def s_pool():
        qo = ttnn.relu(dm._lin(q_out, E + "linear_no_bias_q.weight"))
        a = ttnn.matmul(Smean_m, qo, compute_kernel_config=dm.compute_kernel_config, core_grid=P.CORE_GRID_MAIN)
        ms = s_single.shape[0]
        sb = ttnn.reshape(dm._lin(dm._ln(ttnn.reshape(s_single, (ms * NT, s_single.shape[-1])), "layernorm_s.weight"),
                                  "linear_no_bias_s.weight"), (ms, NT, 768))
        return ttnn.add(a, sb)
    a_tok = _time(dm, "pool", s_pool, meta)

    def s_dit():
        a = dm._token_dit_device(ttnn.reshape(a_tok, (M, NT, 768)), s_single, biases, NT)
        return (dm._ln_dit if dm._dit_fp32 else dm._ln)(a, "layernorm_a.weight")
    a_t = _time(dm, "dit", s_dit, meta)

    # apb alone: the 24 attention calls on one adaLN'd input at the DiT's padded length and dtype.
    a_in = ttnn.typecast(ttnn.reshape(a_tok, (M, NT, 768)), dm._dit_dtype)
    s_in = ttnn.typecast(s_single, dm._dit_dtype)
    NP = (_T.sdpa32_rows(NT) if dm._dit_sdpa32 else _T.dit_bias_pad_len(NT) if dm._dit_bpad else NT)
    if NP != NT:
        a_in, s_in = (ttnn.pad(t, [(0, 0)] * (len(t.shape) - 2) + [(0, NP - NT), (0, 0)], value=0.0)
                      for t in (a_in, s_in))
    lp = dm._dit_lp
    b_in = dm._dit[0][0](a_in, s_in, dtype=lp.act if lp else None)

    def s_apb():
        o = None
        for (_, apb, _, _, _), bias in zip(dm._dit, biases):
            if o is not None:
                ttnn.deallocate(o)
            o = apb(b_in, bias, bias_precomputed=True)
        return o
    _time(dm, "apb", s_apb, meta)
    # apb_norec: the same 24 calls with the recentre off; apb - apb_norec is what the recentre costs.
    apbs = [apb for (_, apb, _, _, _) in dm._dit]
    rec = [getattr(apb, "recentre", False) for apb in apbs]
    if any(rec):
        for apb in apbs:
            apb.recentre = False
        try:
            _time(dm, "apb_norec", s_apb, meta)
        finally:
            for apb, r in zip(apbs, rec):
                apb.recentre = r

    def s_dec():
        a_lin = dm._lin(ttnn.reshape(a_t, (M, NT, 768)), DE + "linear_no_bias_a.weight")
        q = ttnn.add(ttnn.matmul(S_m, a_lin, compute_kernel_config=dm.compute_kernel_config,
                                 core_grid=P.CORE_GRID_MAIN), q_out)
        qd = dm.atxD(q, c_la_1, p, mt, bias_cache=cond.get("atxD_bias"), multiplicity=M,
                     terms=cond.get("atxD_terms"))
        return dm._lin(dm._ln(qd, DE + "layernorm_q.weight"), DE + "linear_no_bias_out.weight")
    _time(dm, "dec", s_dec, meta)
    _time(dm, "step", lambda: dm._denoise_device_m(r_dev, fou_dev, cond, M), meta)
    ttnn.synchronize_device(dm.dev)


def rollout_device(self, x, cond, n_step, draw, progress_fn=None):
    if not _done[0]:
        _done[0] = True
        try:
            split(self, x, cond)
        except Exception as e:  # noqa: BLE001  a failed probe must say so, not kill the fold silently
            import traceback
            traceback.print_exc()
            with open(OUT, "a") as f:
                f.write(json.dumps({"error": repr(e)}) + "\n")
        if os.environ.get("SPLIT_EXIT"):
            os._exit(0)
    return _orig(self, x, cond, n_step, draw, progress_fn)


P.DiffusionModule.rollout_device = rollout_device
