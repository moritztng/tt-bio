#!/usr/bin/env python3
"""Synced WH phase + trunk sublayer census for ESMFold2 / ESMFold2-Fast (single fold, B=1).

Usage:
    python perf/whx_esmf/wh_census.py --model esmfold2-fast --fast --input ~/spd-data/inputs/9TH6_512.yaml --out out.json
"""
import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "perf"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=("esmfold2", "esmfold2-fast"), required=True)
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--loops", type=int, default=3)
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import ttnn
    from tt_bio import (
        bmm_res as BR,
        esmfold2 as E,
        esmfold2_runtime as ER,
        ln_split,
        pair_swiglu_ws as WS,
        trimul_tail as TT,
        weights as W,
    )
    from tt_bio.main import _read_bio_chains

    repo = W.ESMFOLD2_FAST_REPO if args.model == "esmfold2-fast" else "biohub/ESMFold2"
    raw = _read_bio_chains(Path(args.input).expanduser())
    chains = raw[0] if isinstance(raw, tuple) else raw
    chains = [(c[0], c[1], None) + tuple(c[3:]) for c in chains]

    env_tt = {k: v for k, v in sorted(os.environ.items()) if k.startswith("TT_BIO_") and "LEASE" not in k}
    print(f"START model={args.model} fast={args.fast} repo={repo} input={args.input}", flush=True)
    print(f"ENV_TT_BIO: {json.dumps(env_tt)}", flush=True)
    print(f"LEVERS: {ER.fold_levers(args.fast)}", flush=True)

    model = ER.load_ttnn_esmfold2(esmfold2_repo=repo, fast=args.fast, persistent_lm=True)
    model._esmc.preload()
    dev = model.structure_head.m.tt_device

    def _sync():
        ttnn.synchronize_device(dev)

    # 1. Warmup
    t_w0 = time.perf_counter()
    ER.fold_complex(
        model, chains, num_loops=args.loops, num_sampling_steps=args.steps,
        num_diffusion_samples=args.samples, seed=args.seed,
    )
    _sync()
    cold_s = time.perf_counter() - t_w0
    print(f"COLD_S={cold_s:.3f}", flush=True)

    # 2. Clean warm reps (no internal syncs)
    clean_reps = []
    for r in range(args.reps):
        _sync()
        t0 = time.perf_counter()
        res = ER.fold_complex(
            model, chains, num_loops=args.loops, num_sampling_steps=args.steps,
            num_diffusion_samples=args.samples, seed=args.seed,
        )
        _sync()
        dt = time.perf_counter() - t0
        pl = float(res.plddt.mean()) if hasattr(res, "plddt") else float("nan")
        clean_reps.append({"rep": r, "s": round(dt, 4), "plddt": round(pl, 4)})
        print(f"CLEAN r{r}: {dt:.4f}s plddt={pl:.4f}", flush=True)

    clean_med = sorted(x["s"] for x in clean_reps)[len(clean_reps) // 2]

    # 3. Synced phase breakdown of 1 warm fold
    ph = defaultdict(float)
    cnt = defaultdict(int)

    def _wrap_sync(name, fn):
        def w(*a, **kw):
            _sync()
            t0 = time.perf_counter()
            r = fn(*a, **kw)
            _sync()
            ph[name] += time.perf_counter() - t0
            cnt[name] += 1
            return r
        return w

    orig_lm = model._compute_lm_hidden_states
    model._compute_lm_hidden_states = _wrap_sync("lm_6b", orig_lm)

    orig_ft = E.FoldingTrunkModel.__call__
    def _w_ft(self, z, mask=None):
        nl = len(self.blocks)
        tag = {16: "lm_encoder_16", 48: "folding_trunk_48", 24: "folding_trunk_24",
               2: "parcae_coda_2", 4: "conf_trunk_4"}.get(nl, f"trunk_{nl}")
        _sync()
        t0 = time.perf_counter()
        out = orig_ft(self, z, mask)
        _sync()
        ph[tag] += time.perf_counter() - t0
        cnt[tag] += 1
        return out
    E.FoldingTrunkModel.__call__ = _w_ft

    orig_disto = ER._disto_from_dev
    orig_d2h = ttnn.copy_device_to_host_tensor
    d2h_in_disto = [False]
    def _w_d2h(*a, **kw):
        if d2h_in_disto[0]:
            _sync(); t0 = time.perf_counter()
            r = orig_d2h(*a, **kw)
            _sync()
            ph["disto_d2h"] += time.perf_counter() - t0
            cnt["disto_d2h"] += 1
            return r
        return orig_d2h(*a, **kw)
    ttnn.copy_device_to_host_tensor = _w_d2h

    def _w_disto(*a, **kw):
        _sync(); t0 = time.perf_counter()
        d2h_in_disto[0] = True
        try:
            r = orig_disto(*a, **kw)
        finally:
            d2h_in_disto[0] = False
        _sync()
        ph["disto_total"] += time.perf_counter() - t0
        cnt["disto_total"] += 1
        return r
    ER._disto_from_dev = _w_disto

    orig_conf = ER._conf_pair_dev
    def _w_conf(*a, **kw):
        _sync(); t0 = time.perf_counter()
        r = orig_conf(*a, **kw)
        _sync()
        ph["conf_total"] += time.perf_counter() - t0
        cnt["conf_total"] += 1
        return r
    ER._conf_pair_dev = _w_conf

    sh_m = model.structure_head.m
    orig_draw = sh_m.draw_many
    orig_cap = sh_m._capture_step
    orig_step = sh_m._step
    sh_m._capture_step = _wrap_sync("draw_capture", orig_cap)
    sh_m._step = _wrap_sync("draw_step", orig_step)
    sh_m.draw_many = _wrap_sync("draw_total", orig_draw)

    from tt_bio._vendor.esm.models import esmfold2 as _vesm
    orig_prep = _vesm.ESMFold2InputBuilder.prepare_input
    orig_dec = _vesm.ESMFold2InputBuilder.decode
    def _w_prep(self, *a, **kw):
        t0 = time.perf_counter()
        r = orig_prep(self, *a, **kw)
        ph["cpu_prep"] += time.perf_counter() - t0
        cnt["cpu_prep"] += 1
        return r
    def _w_dec(self, *a, **kw):
        t0 = time.perf_counter()
        r = orig_dec(self, *a, **kw)
        ph["cpu_decode"] += time.perf_counter() - t0
        cnt["cpu_decode"] += 1
        return r
    _vesm.ESMFold2InputBuilder.prepare_input = _w_prep
    _vesm.ESMFold2InputBuilder.decode = _w_dec

    _sync()
    t0 = time.perf_counter()
    ER.fold_complex(
        model, chains, num_loops=args.loops, num_sampling_steps=args.steps,
        num_diffusion_samples=args.samples, seed=args.seed,
    )
    _sync()
    tot_ph = time.perf_counter() - t0

    # Restore
    model._compute_lm_hidden_states = orig_lm
    E.FoldingTrunkModel.__call__ = orig_ft
    ER._disto_from_dev = orig_disto
    ttnn.copy_device_to_host_tensor = orig_d2h
    ER._conf_pair_dev = orig_conf
    sh_m._capture_step = orig_cap
    sh_m._step = orig_step
    sh_m.draw_many = orig_draw
    _vesm.ESMFold2InputBuilder.prepare_input = orig_prep
    _vesm.ESMFold2InputBuilder.decode = orig_dec

    ph_ms = {k: round(1000.0 * v, 2) for k, v in sorted(ph.items())}
    ph_ms["TOTAL_SYNCED"] = round(1000.0 * tot_ph, 2)
    ph_ms["disto_compute_only"] = round(ph_ms.get("disto_total", 0) - ph_ms.get("disto_d2h", 0), 2)
    ph_ms["conf_non_trunk"] = round(ph_ms.get("conf_total", 0) - ph_ms.get("conf_trunk_4", 0), 2)
    ph_ms["draw_non_step"] = round(ph_ms.get("draw_total", 0) - ph_ms.get("draw_step", 0) - ph_ms.get("draw_capture", 0), 2)
    known = (
        ph_ms.get("cpu_prep", 0) + ph_ms.get("lm_6b", 0)
        + ph_ms.get("lm_encoder_16", 0) + ph_ms.get("folding_trunk_48", 0)
        + ph_ms.get("folding_trunk_24", 0) + ph_ms.get("parcae_coda_2", 0)
        + ph_ms.get("disto_total", 0) + ph_ms.get("draw_total", 0)
        + ph_ms.get("conf_total", 0) + ph_ms.get("cpu_decode", 0)
    )
    ph_ms["unaccounted_rest"] = round(ph_ms["TOTAL_SYNCED"] - known, 2)
    print(f"PHASE_MS: {json.dumps(ph_ms)}", flush=True)
    print(f"PHASE_COUNTS: {json.dumps(dict(cnt))}", flush=True)

    # 4. Synced sub-layer census across ONE folding_trunk call (48 or 24 blocks)
    sub = defaultdict(float)
    sub_c = defaultdict(int)
    in_ft = [False]
    done_ft = [False]
    ft_blocks = [0]

    def _w_ft_sub(self, z, mask=None):
        if len(self.blocks) in (24, 48) and not done_ft[0]:
            in_ft[0] = True
            ft_blocks[0] = len(self.blocks)
            try:
                return orig_ft(self, z, mask)
            finally:
                in_ft[0] = False
                done_ft[0] = True
        return orig_ft(self, z, mask)

    def _mk_sub(name, fn):
        def w(*a, **kw):
            if in_ft[0]:
                _sync(); t0 = time.perf_counter()
                r = fn(*a, **kw)
                _sync()
                sub[name] += time.perf_counter() - t0
                sub_c[name] += 1
                return r
            return fn(*a, **kw)
        return w

    orig_t1_p = TT.fused_in_ln_pairs
    orig_t1 = TT.fused_in_ln
    orig_t1_o = TT.fused_in_ln_or
    orig_br = BR.matmul
    orig_t2cm = TT.fused_tail_ln_cm
    orig_t2 = TT.fused_tail_ln
    orig_ws = WS.pair_swiglu
    orig_wsh = WS.pair_swiglu_hsplit
    orig_pub = E.PairUpdateBlock.__call__

    E.FoldingTrunkModel.__call__ = _w_ft_sub
    TT.fused_in_ln_pairs = _mk_sub("T1_pairs", orig_t1_p)
    TT.fused_in_ln = _mk_sub("T1_single", orig_t1)
    TT.fused_in_ln_or = _mk_sub("T1_or", orig_t1_o)
    BR.matmul = _mk_sub("BRES", orig_br)
    TT.fused_tail_ln_cm = _mk_sub("T2CM", orig_t2cm)
    TT.fused_tail_ln = _mk_sub("T2PK_or_T2", orig_t2)
    WS.pair_swiglu = _mk_sub("WS", orig_ws)
    WS.pair_swiglu_hsplit = _mk_sub("WS_hsplit", orig_wsh)

    def _w_pub(self, z, mask=None, stats_buf=None, tri_out_stats=None, ws_stats_buf=None):
        if in_ft[0]:
            _sync(); t0 = time.perf_counter()
            z = self.tri_out(z, mask, add_to_input=True, stats=tri_out_stats, stats_out=stats_buf)
            _sync(); t1 = time.perf_counter()
            st_in = stats_buf if (stats_buf is not None and getattr(self.tri_out, "stats_written", False)) else None
            z = self.tri_in(z, mask, add_to_input=True, stats=st_in)
            _sync(); t2 = time.perf_counter()
            out = self.transition.residual(z, stats_out=ws_stats_buf)
            if out is not z:
                ttnn.deallocate(z)
            _sync(); t3 = time.perf_counter()
            sub["PUB_tri_out"] += t1 - t0; sub_c["PUB_tri_out"] += 1
            sub["PUB_tri_in"] += t2 - t1; sub_c["PUB_tri_in"] += 1
            sub["PUB_trans"] += t3 - t2; sub_c["PUB_trans"] += 1
            return out
        return orig_pub(self, z, mask, stats_buf=stats_buf, tri_out_stats=tri_out_stats, ws_stats_buf=ws_stats_buf)
    E.PairUpdateBlock.__call__ = _w_pub

    ER.fold_complex(model, chains, num_loops=1, num_sampling_steps=1, num_diffusion_samples=1, seed=args.seed)
    _sync()

    # Restore
    E.FoldingTrunkModel.__call__ = orig_ft
    E.PairUpdateBlock.__call__ = orig_pub
    TT.fused_in_ln_pairs = orig_t1_p
    TT.fused_in_ln = orig_t1
    TT.fused_in_ln_or = orig_t1_o
    BR.matmul = orig_br
    TT.fused_tail_ln_cm = orig_t2cm
    TT.fused_tail_ln = orig_t2
    WS.pair_swiglu = orig_ws
    WS.pair_swiglu_hsplit = orig_wsh

    nb = max(1, ft_blocks[0])
    # Total pair blocks across loops: ESMFold2 = 48*4+16+2+4 = 214, ESMFold2-Fast = 24*4+16+2+4 = 118
    tot_pb = 4 * nb + 22
    sub_avg = {
        k: {
            "n": sub_c[k],
            "total_ms": round(1000.0 * v, 2),
            "per_call_ms": round(1000.0 * v / sub_c[k], 4),
            "est_full_fold_ms": round(1000.0 * v * (tot_pb / nb), 1),
        }
        for k, v in sorted(sub.items())
    }
    print(f"TRUNK_SUBLAYER (nb={nb}, est_tot={tot_pb}): {json.dumps(sub_avg)}", flush=True)

    out = {
        "model": args.model,
        "fast": args.fast,
        "input": str(args.input),
        "levers": ER.fold_levers(args.fast),
        "env_tt_bio": env_tt,
        "cold_s": round(cold_s, 3),
        "clean_reps": clean_reps,
        "clean_med_s": clean_med,
        "phase_ms": ph_ms,
        "phase_counts": dict(cnt),
        "ft_blocks": nb,
        "est_total_pair_blocks": tot_pb,
        "trunk_sublayer": sub_avg,
        "ln_split_stats": list(getattr(ln_split, "STATS", ())),
        "t2cm_stats": list(getattr(TT, "T2CM_STATS", ())),
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2))
    print(f"SAVED: {out_p}", flush=True)


if __name__ == "__main__":
    main()
