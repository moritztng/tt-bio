"""Wave 0 sharp synced census for bxf-esmf-3x on Galaxy .33 (cfcb_512, --fast, B=6 w=1, zero env vars)."""
import json, os, sys, time
from collections import defaultdict
from pathlib import Path

chip = sys.argv[1] if len(sys.argv) > 1 else "19"
out_json = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("/home/ttuser/bzg/esmf3x-c19/census_w0.json")

os.environ["TT_VISIBLE_DEVICES"] = chip
os.environ["TT_BIO_LEASE_CARDS"] = chip
os.environ["TT_BIO_LEASE_HOLDER"] = "worker:bxf-esmf-3x"

tree = Path(os.environ.get("SNAP_DIR", str(Path(__file__).resolve().parents[2])))
sys.path.insert(0, str(tree))
sys.path.insert(0, str(tree / "perf"))

import torch, ttnn, clocksample
from tt_bio import (
    esmfold2_runtime as ER,
    esmfold2 as E,
    esmc as EC,
    trimul_tail as TT,
    bmm_res as BR,
    pair_swiglu_ws as WS,
    ln_split,
)
from tt_bio.main import _read_bio_chains

tgt = tree / "perf" / "size512" / "fixtures" / "cfcb_512.yaml"
raw = _read_bio_chains(tgt)
chains = raw[0] if isinstance(raw, tuple) else raw
chains = [(c[0], c[1], None) + tuple(c[3:]) for c in chains]
B = int(os.environ.get("AB_B", "6"))
W = int(os.environ.get("AB_W", "1"))
REPS = int(os.environ.get("AB_REPS", "3"))

model = ER.load_ttnn_esmfold2(fast=True, persistent_lm=True)
model._esmc.preload()
dev = model.structure_head.m.tt_device

# Confirm zero env lever overrides
env_tt = {k: v for k, v in sorted(os.environ.items()) if k.startswith("TT_BIO_") and "LEASE" not in k}
print("ENV_TT_BIO:", json.dumps(env_tt), flush=True)
print("LEVERS:", ER.fold_levers(True) if hasattr(ER, "fold_levers") else "N/A", flush=True)

# 1. Warmup
ER.fold_many(model, [chains] * B, num_loops=3, num_sampling_steps=200, seeds=[0] * B, workers=W)
ttnn.synchronize_device(dev)

# 2. Clean unsynced-inside-fold baseline (3 warm reps)
clean_reps = []
with clocksample.during(period=0.25) as clk_clean:
    for r in range(REPS):
        t0 = time.perf_counter()
        res = ER.fold_many(model, [chains] * B, num_loops=3, num_sampling_steps=200, seeds=[0] * B, workers=W)
        ttnn.synchronize_device(dev)
        dt = (time.perf_counter() - t0) / B
        pls = [round(float(x.plddt.mean()), 4) for x in res]
        clean_reps.append({"run": r, "per_fold": round(dt, 4), "ratio": round(4 * 1.7396 / dt, 4), "pl0": pls[0]})
        print(f"CLEAN r{r}: {dt:.4f}s/f ({4*1.7396/dt:.4f}x) pl0={pls[0]}", flush=True)

med_clean = sorted(clean_reps, key=lambda x: x["per_fold"])[len(clean_reps) // 2]
print('CLEAN_MED:', med_clean['per_fold'], 's/f', med_clean['ratio'], 'x', 'clk=', clk_clean.summary(), flush=True)

# 3. Synced phase breakdown of 1 warm fold_many(B=6, w=1)
ph = defaultdict(float)
cnt = defaultdict(int)
def _sync():
    ttnn.synchronize_device(dev)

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
model._compute_lm_hidden_states = _wrap_sync("batch_lm", orig_lm)

orig_ft = E.FoldingTrunkModel.__call__
trunk_sub_enabled = [False]
def _w_ft(self, z, mask=None):
    nl = len(self.blocks)
    tag = {16: "lm_encoder_16", 48: "folding_trunk_48", 2: "parcae_coda_2", 4: "conf_trunk_4"}.get(nl, f"trunk_{nl}")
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
def _w_cap(*a, **kw):
    _sync(); t0 = time.perf_counter()
    r = orig_cap(*a, **kw)
    _sync()
    ph["draw_capture"] += time.perf_counter() - t0
    cnt["draw_capture"] += 1
    return r
def _w_step(*a, **kw):
    _sync(); t0 = time.perf_counter()
    r = orig_step(*a, **kw)
    _sync()
    ph["draw_step"] += time.perf_counter() - t0
    cnt["draw_step"] += 1
    return r
def _w_draw(*a, **kw):
    _sync(); t0 = time.perf_counter()
    r = orig_draw(*a, **kw)
    _sync()
    ph["draw_total"] += time.perf_counter() - t0
    cnt["draw_total"] += 1
    return r
sh_m._capture_step = _w_cap
sh_m._step = _w_step
sh_m.draw_many = _w_draw

# Instrument builder.prepare_input and builder.decode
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

with clocksample.during(period=0.25) as clk_ph:
    _sync(); t0 = time.perf_counter()
    ER.fold_many(model, [chains] * B, num_loops=3, num_sampling_steps=200, seeds=[0] * B, workers=W)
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

ph_ms = {k: round(1000.0 * v / B, 2) for k, v in sorted(ph.items())}
ph_ms["TOTAL_SYNCED"] = round(1000.0 * tot_ph / B, 2)
ph_ms["disto_compute_only"] = round(ph_ms.get("disto_total", 0) - ph_ms.get("disto_d2h", 0), 2)
ph_ms["conf_non_trunk"] = round(ph_ms.get("conf_total", 0) - ph_ms.get("conf_trunk_4", 0), 2)
ph_ms["draw_non_step"] = round(ph_ms.get("draw_total", 0) - ph_ms.get("draw_step", 0) - ph_ms.get("draw_capture", 0), 2)
ph_ms["unaccounted_rest"] = round(
    ph_ms["TOTAL_SYNCED"]
    - ph_ms.get("cpu_prep", 0) - ph_ms.get("batch_lm", 0)
    - ph_ms.get("lm_encoder_16", 0) - ph_ms.get("folding_trunk_48", 0) - ph_ms.get("parcae_coda_2", 0)
    - ph_ms.get("disto_total", 0) - ph_ms.get("draw_total", 0) - ph_ms.get("conf_total", 0)
    - ph_ms.get("cpu_decode", 0), 2
)
print("PHASE_MS_PER_FOLD:", json.dumps(ph_ms), flush=True)
print("PHASE_COUNTS:", json.dumps(dict(cnt)), flush=True)

# 4. Synced sub-layer census across ONE 48-block folding_trunk call (using a fresh single fold_complex call or hook inside 1 fold_many)
sub = defaultdict(float)
sub_c = defaultdict(int)
in_48 = [False]
done_48 = [False]

def _w_ft_sub(self, z, mask=None):
    if len(self.blocks) == 48 and not done_48[0]:
        in_48[0] = True
        try:
            return orig_ft(self, z, mask)
        finally:
            in_48[0] = False
            done_48[0] = True
    return orig_ft(self, z, mask)

def _mk_sub(name, fn):
    def w(*a, **kw):
        if in_48[0]:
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

E.FoldingTrunkModel.__call__ = _w_ft_sub
TT.fused_in_ln_pairs = _mk_sub("T1_pairs", orig_t1_p)
TT.fused_in_ln = _mk_sub("T1_single", orig_t1)
TT.fused_in_ln_or = _mk_sub("T1_or", orig_t1_o)
BR.matmul = _mk_sub("BRES", orig_br)
TT.fused_tail_ln_cm = _mk_sub("T2CM", orig_t2cm)
TT.fused_tail_ln = _mk_sub("T2PK_or_T2", orig_t2)
WS.pair_swiglu = _mk_sub("WS", orig_ws)
WS.pair_swiglu_hsplit = _mk_sub("WS_hsplit", orig_wsh)

# Also capture lm_encoder 16 blocks? We already know 214/48 ratio; let us measure 1 call of 48 blocks inside fold_complex!
# Wait: also measure PairUpdateBlock tri_out / tri_in / transition total!
orig_pub = E.PairUpdateBlock.__call__
def _w_pub(self, z, mask=None, stats_buf=None, tri_out_stats=None, ws_stats_buf=None):
    if in_48[0]:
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

with clocksample.during(period=0.25) as clk_sub:
    ER.fold_complex(model, chains, num_loops=1, num_sampling_steps=1, num_diffusion_samples=1, seed=0)
    _sync()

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

sub_avg = {k: {"n": sub_c[k], "total_ms": round(1000.0 * v, 2), "per_call_ms": round(1000.0 * v / sub_c[k], 4), "x214_or_428_ms": round(1000.0 * v * (214.0 / 48.0), 1)} for k, v in sorted(sub.items())}
print("TRUNK48_SUBLAYER:", json.dumps(sub_avg), flush=True)

# 5. Synced 1-step dmm._denoise_step op-group census (at B=6!)
# Capture one real (n_raw, r_input) or run one eager step on sh_m.m
dmm_sub = defaultdict(float)
dmm_cnt = defaultdict(int)
in_dmm = [False]
orig_denoise = E.DiffusionModuleModel._denoise_step
def _mk_dmm(name, fn):
    def w(*a, **kw):
        if in_dmm[0]:
            _sync(); t0 = time.perf_counter()
            r = fn(*a, **kw)
            _sync()
            dmm_sub[name] += time.perf_counter() - t0
            dmm_cnt[name] += 1
            return r
        return fn(*a, **kw)
    return w

def _w_denoise(self, *a, **kw):
    if not in_dmm[0] and dmm_cnt["DENOISE_CALL"] < 3:
        in_dmm[0] = True
        _sync(); t0 = time.perf_counter()
        try:
            r = orig_denoise(self, *a, **kw)
        finally:
            _sync()
            dmm_sub["DENOISE_CALL"] += time.perf_counter() - t0
            dmm_cnt["DENOISE_CALL"] += 1
            in_dmm[0] = False
        return r
    return orig_denoise(self, *a, **kw)

# Also inspect methods of AttentionPairBias, SWAAtomBlock, etc.
# Just run 3 eager steps if possible by temporarily disabling trace on draw_many? No, even safer: hook in _capture_step warmup!
out = {
    "chip": chip,
    "B": B,
    "W": W,
    "env_tt_bio": env_tt,
    "clean_reps": clean_reps,
    "clean_med": med_clean,
    "clk_clean": clk_clean.summary(),
    "phase_ms_per_fold": ph_ms,
    "phase_counts": dict(cnt),
    "clk_phase": clk_ph.summary(),
    "trunk48_sublayer": sub_avg,
    "clk_sub": clk_sub.summary(),
    "ln_split_stats": list(ln_split.STATS),
    "t2cm_stats": list(TT.T2CM_STATS),
}
out_json.parent.mkdir(parents=True, exist_ok=True)
out_json.write_text(json.dumps(out, indent=2))
print("W0_CENSUS_SAVED:", out_json, flush=True)
