#!/usr/bin/env python3
"""Sweep `triatt_ln`'s schedule knobs ON THE FOLD'S OWN ARGUMENTS, with the board sampler on.

`perf/spd_m_protenix/tl_attr.py` builds its own tensors and writes all five outputs to DRAM in
bf16; the fold keeps q, gate and bias in L1 and writes k and v bfp8 (see `out/tlnargs.json`), which
is a different kernel configuration and 2.4x slower. So this sweep reaches into the live call: at
the 3rd Pairformer call of `triatt_ln._launch` it re-runs that exact call, with the same tensors,
under each knob setting, and reports ms/call, sustained W, AICLK and mJ/call.

Every knob here is a schedule choice (how the work is paced, blocked, batched or multicast), not a
format or a fidelity: a winner must be bit-exact against the baseline setting, and the run checks
that by copying all five outputs to host after one call under each setting.

    TT_VISIBLE_DEVICES=<chip> python perf/bzg_census_main66/sweep_tln.py --out sweep.json [--burn-s 3]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
for p in (ROOT, ROOT / "perf", ROOT / "perf" / "other512", ROOT / "scripts" / "gpu_vs_tt"):
    sys.path.insert(0, str(p))
sys.path.insert(0, str(ROOT / "perf" / "bzg_power"))

FIXTURE = ROOT / "perf" / "size512" / "fixtures" / "cfcb_512.yaml"

#: (name, {module attribute: value}). `None` on R_PACE/BG_CPU/W_MCAST/CMP_BATCH means "the arch default".
SETTINGS: list[tuple[str, dict]] = [
    ("base", {}),
    ("cmp_batch_1", {"CMP_BATCH": 1}),
    ("cmp_batch_2", {"CMP_BATCH": 2}),
    ("cmp_batch_8", {"CMP_BATCH": 8}),
    ("bblk_1", {"BBLK": 1}),
    ("bblk_4", {"BBLK": 4}),
    ("r_pace_0", {"R_PACE": 0}),
    ("r_pace_2", {"R_PACE": 2}),
    ("r_pace_4", {"R_PACE": 4}),
    ("bg_cpu_off", {"BG_CPU": False}),
    ("w_mcast_off", {"W_MCAST": False}),
    ("w_mcast_on", {"W_MCAST": True}),
    ("stagger_off", {"STAGGER": False}),
    ("rb_2", {"RB": 2}),
    ("rb_8", {"RB": 8}),
    ("rb_16", {"RB": 16}),
    ("out_rows_1", {"OUT_ROWS": 1}),
    ("out_rows_4", {"OUT_ROWS": 4}),
    ("ln_blk_4", {"LN_BLK": 4}),
    ("head_pitch_off", {"HEAD_PITCH": {"wormhole": True, "blackhole": False}}),
    ("base_again", {}),
]

#: `ABL` is the kernel's bench-only stage-skip mask (1 the LayerNorm, 2 the projection, 4 the DRAM
#: writes, 8 the DRAM reads of x, ORed). A skipped stage makes the output wrong by design, so these
#: arms are timing only: they say which stage the production configuration is actually bound by.
ABL_SETTINGS: list[tuple[str, dict]] = [
    ("base", {}),
    ("no_ln", {"ABL": 1}),
    ("no_proj", {"ABL": 2}),
    ("no_write", {"ABL": 4}),
    ("no_read", {"ABL": 8}),
    ("no_math", {"ABL": 3}),
    ("read_only", {"ABL": 7}),
    ("write_only", {"ABL": 11}),
    ("dram_only", {"ABL": 12}),
    ("ln_only", {"ABL": 14}),
    ("proj_only", {"ABL": 13}),
    ("base_again", {}),
]


#: Fidelity arms. The kernel takes its `(fidelity, approx, fp32_acc, full_sync)` as the `ckc` argument
#: of the live call, so an arm here is one argument swap, no lever and no rebuild of the model: it
#: prices the projection's fidelity exactly where the fold runs it. These change values by design,
#: so each reports its relative RMS against the base arm's outputs instead of bit-exactness.
#: name -> how to build the arm's ckc from the live one `(fidelity, approx, fp32_dest_acc, full_sync)`.
#: `tt` is the ttnn module, passed in because this file imports ttnn only after the device env is set.
FID_ARMS = {
    "base": lambda c, tt: c,
    "HiFi2": lambda c, tt: (tt.MathFidelity.HiFi2,) + tuple(c[1:]),
    "LoFi": lambda c, tt: (tt.MathFidelity.LoFi,) + tuple(c[1:]),
    "HiFi4": lambda c, tt: (tt.MathFidelity.HiFi4,) + tuple(c[1:]),
    "no_fp32_acc": lambda c, tt: (c[0], c[1], False, c[3]),
    "approx": lambda c, tt: (c[0], True, c[2], c[3]),
    "no_fp32_acc_approx": lambda c, tt: (c[0], True, False, c[3]),
    "hifi2_no_fp32_acc": lambda c, tt: (tt.MathFidelity.HiFi2, c[1], False, c[3]),
    "full_sync": lambda c, tt: (c[0], c[1], c[2], True),
    "base_again": lambda c, tt: c,
}


def _sequence(path: Path) -> str:
    for line in path.read_text().splitlines():
        if "sequence:" in line:
            return line.split("sequence:")[1].strip()
    raise SystemExit(f"no sequence in {path}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--burn-s", type=float, default=3.0)
    ap.add_argument("--call", type=int, default=3, help="which _launch call to sweep on")
    ap.add_argument("--fid", action="store_true",
                    help="sweep the projection's MathFidelity on the live call (changes values)")
    ap.add_argument("--abl", action="store_true",
                    help="sweep the kernel's stage-skip masks instead of its schedule knobs (timing only)")
    ap.add_argument("--gate16", action="store_true",
                    help="lever A (bzg-kl-tln2): base vs the gate packed bf16 (triatt_ln_b8g off) on the live call, ABAB")
    ap.add_argument("--ln1p", action="store_true",
                    help="lever B (bzg-kl-tln2): base vs one-pass LN statistics (TL.LN1P, only in commit 6719eee37a; measured "
                         "+0.044 ms/call and taken back out) on the live call, ABAB, with "
                         "every arm's outputs graded against a float64 reference of the same call")
    ap.add_argument("--quick", action="store_true",
                    help="base and base_again only: time the call the fold built (A/B a lever set via TT_BIO_LEVERS)")
    ap.add_argument("--gate-mem", default="L1", choices=("L1", "DRAM"), help="where the bf16 gate goes (--gate16)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import torch
    torch.set_grad_enabled(False)
    import ttnn
    from opburn import Sampler, summ
    from tt_bio import esmfold2 as _E
    import tt_bio.tenstorrent as T
    import tt_bio.triatt_ln as TL
    from tt_bio.main import to_batch
    from tt_bio.runtime import umd_index_to_dev_node
    from tt_bio.worker import _WorkerState, _ensure_local_artifacts
    import tt_baseline
    from fold_ab_multi import patch_boltz2_cfg

    chip = int(os.environ["TT_VISIBLE_DEVICES"])
    S = Sampler(umd_index_to_dev_node()[chip]).start()
    tt_baseline.RECYCLING_STEPS, tt_baseline.SAMPLING_STEPS, tt_baseline.DIFFUSION_SAMPLES = 3, 200, 1
    patch_boltz2_cfg(diffusion_trace=True)
    _E.set_progress(lambda *x, **k: None)
    T.get_device(trace="diffusion")
    dev = T.get_device()

    out = dict(chip=chip, B=a.batch, burn_s=a.burn_s, limits=dict(power1_max_W=S.pmax),
               started=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), rows=[])
    out_path = Path(a.out)

    def flush():
        out_path.write_text(json.dumps(out, indent=1) + "\n")

    _launch = TL._launch
    seen = {"n": 0, "done": False}
    if a.gate16:
        settings = [(n, {}) for n in ("base", "gate16", "base_again", "gate16_again")]
    elif a.quick:
        settings = [("base", {}), ("base_again", {})]
    elif a.ln1p:
        settings = [("base", {}), ("ln1p", {"LN1P": True}), ("base_again", {}), ("ln1p_again", {"LN1P": True})]
    else:
        settings = [(n, {}) for n in FID_ARMS] if a.fid else (ABL_SETTINGS if a.abl else SETTINGS)  # noqa: E501
    KNOBS = sorted({k for _, d in settings for k in d})

    def host_of(outs):
        return [ttnn.to_torch(o).clone() for o in outs]

    def rel_rms(h, base):
        out = []
        for p_, q_ in zip(h, base):
            if p_.shape != q_.shape:
                out.append(None)
                continue
            p64, q64 = p_.double(), q_.double()
            out.append(round(float((p64 - q64).pow(2).mean().sqrt() / q64.pow(2).mean().sqrt()), 6))
        return out

    ref = {}

    def fp64_ref(args):
        """float64 LayerNorm + projection of the live call, laid out as the five outputs (q, k, v, g head-major
        [S0, H, S1, 32], bias head-major [1, nb, S0, S1]), plus the rows' |mean|/std."""
        x = ttnn.to_torch(args[0]).double()
        w = ttnn.to_torch(args[1]).double()
        g = ttnn.to_torch(args[2]).double().reshape(-1)[: x.shape[-1]]
        b = ttnn.to_torch(args[3]).double().reshape(-1)[: x.shape[-1]]
        mu = x.mean(-1, keepdim=True)
        var = x.var(-1, unbiased=False, keepdim=True)
        r = (mu.abs() / var.sqrt()).flatten()
        ref["mu_over_std"] = dict(max=round(float(r.max()), 4), p99=round(float(r.quantile(0.99)), 4),
                                  mean=round(float(r.mean()), 4))
        y = ((x - mu) / (var + float(args[7])).sqrt() * g + b) @ w   # [S0, S1, 4c + nb]
        H, hd = int(args[8]), 32
        c = H * hd
        outs = [y[..., i * c:(i + 1) * c].reshape(y.shape[0], y.shape[1], H, hd).permute(0, 2, 1, 3) for i in range(4)]
        nb = int(args[10])
        outs.append(y[..., 4 * c:4 * c + nb].permute(2, 0, 1).unsqueeze(0))
        return outs

    def rel64(h):
        out = []
        for p_, q_ in zip(h, ref["outs"]):
            p_ = p_.double()
            if p_.dim() == 4 and q_.dim() == 4 and p_.shape[2] > q_.shape[2]:
                p_ = p_[:, :, : q_.shape[2]]   # head-pitched rows past S unwritten
            if p_.shape != q_.shape:
                out.append(f"shape {tuple(p_.shape)} vs {tuple(q_.shape)}")
                continue
            out.append(round(float((p_ - q_).pow(2).mean().sqrt() / q_.pow(2).mean().sqrt()), 6))
        return out

    def sweep(args, kw):
        if a.ln1p:
            ref["outs"] = fp64_ref(args)
            out["mu_over_std"] = ref["mu_over_std"]
        saved = {k: getattr(TL, k, None) for k in KNOBS}
        orig = list(args)
        base_host = None
        for name, knobs in settings:
            for k in KNOBS:
                setattr(TL, k, saved[k])
            for k, v in knobs.items():
                setattr(TL, k, v)
            row = dict(setting=name, knobs={k: str(v) for k, v in knobs.items()})
            args = list(orig)
            if a.fid:
                # args[6] is the live `ckc` tuple (fidelity, approx, fp32_acc, full_sync).
                args[6] = tuple(FID_ARMS[name](base_ckc, ttnn))
                row["ckc"] = [str(v) for v in args[6]]
            if a.gate16 and name.startswith("gate16"):
                # Lever A: what ln_qkvgb_heads builds with triatt_ln_b8g off, the gate a bf16 tensor of the same
                # shape and the bfp8 run only q|k|v (args: 4 outs, 8 H, 11 plan, 12 cols).
                g8 = args[4][3]
                mc = ttnn.L1_MEMORY_CONFIG if a.gate_mem == "L1" else ttnn.DRAM_MEMORY_CONFIG
                if gate16_t["t"] is None:
                    gate16_t["t"] = ttnn.allocate_tensor_on_device(g8.shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, mc)
                outs = list(args[4])
                outs[3] = gate16_t["t"]
                args[4] = outs
                args[12] = TL.b8_cols(args[11][0], args[11][1], args[8], False)
                row["cols"] = str(args[12])
                row["gate_mem"] = a.gate_mem
            try:
                r = _launch(*args, **kw)
                ttnn.synchronize_device(dev)
                if r is None:
                    row["declined"] = True
                else:
                    h = host_of(args[4])
                    if a.ln1p:
                        row["rel_rms_vs_fp64"] = rel64(h)
                    if base_host is None:
                        base_host = h
                        row["bit_exact_vs_base"] = True
                    elif a.gate16 or a.ln1p:
                        eq = [p.shape == q.shape and torch.equal(p, q) for p, q in zip(h, base_host)]
                        row["bit_exact_per_out"] = eq
                        row["bit_exact_vs_base"] = all(eq)
                        row["rel_rms_vs_base"] = rel_rms(h, base_host)
                    else:
                        row["bit_exact_vs_base"] = all(
                            p.shape == q.shape and torch.equal(p, q) for p, q in zip(h, base_host))
                        if not row["bit_exact_vs_base"]:
                            row["rel_rms_vs_base"] = rel_rms(h, base_host)
                    time.sleep(0.5)
                    n, t0 = 0, time.perf_counter()
                    while time.perf_counter() - t0 < a.burn_s:
                        for _ in range(16):
                            _launch(*args, **kw)
                        n += 16
                        ttnn.synchronize_device(dev)
                    t1 = time.perf_counter()
                    ms = 1e3 * (t1 - t0) / n
                    s = summ(S.window(t0 + 0.5, t1), S.pmax)
                    row.update(calls=n, ms_per_call=round(ms, 4), **s)
                    if s.get("n"):
                        row["mJ_per_call"] = round(s["W_mean"] * ms, 2)
                        row["s_per_fold_at_560"] = round(ms * 560 / 1e3, 4)
            except Exception as exc:
                row["error"] = f"{type(exc).__name__}: {exc}"[:300]
            print(json.dumps(row), flush=True)
            out["rows"].append(row)
            flush()
        for k in KNOBS:
            setattr(TL, k, saved[k])

    base_ckc = None
    gate16_t = {"t": None}

    def wrap(*args, **kw):
        nonlocal base_ckc
        seen["n"] += 1
        if seen["n"] == a.call and not seen["done"]:
            base_ckc = tuple(args[6])
            seen["done"] = True
            sweep(args, kw)
        return _launch(*args, **kw)

    TL._launch = wrap

    work = Path(tempfile.mkdtemp(prefix="bzg-tlnsweep-"))
    seq = _sequence(FIXTURE)
    paths = []
    for i in range(a.batch):
        k = (i * 37) % len(seq)
        p = work / f"v{i}.yaml"
        p.write_text("version: 1\nsequences:\n  - protein:\n      id: A\n"
                     f"      sequence: {seq[k:] + seq[:k]}\n      msa: empty\n")
        paths.append(p)
    cfg = dict(
        model="boltz2", fast=False, output_format="cif", recycling_steps=3, sampling_steps=200,
        diffusion_samples=1, seed=0, trace=True, msa_dir=str(work / "msa"), struct_dir=str(work / "out"),
        use_msa_server=False, msa_db_path=None, use_envdb=False, msa_endpoint=None, single_sequence=True,
        msa_server_url=None, msa_pairing_strategy="greedy", msa_server_username=None,
        msa_server_password=None, api_key_value=None, max_msa_seqs=8192,
        write_pae=False, write_pde=False, write_embeddings=False, method=None,
    )
    _ensure_local_artifacts(cfg)
    state = _WorkerState("tenstorrent")
    state.load_model(cfg)
    state.bind_run("bzg-tln-sweep", cfg)
    state.pfn = lambda *x, **k: None
    batches = [to_batch(state.prepare(p, method=None, progress=state.pfn)[0], state.torch_device) for p in paths]
    torch.manual_seed(0)
    with state._maybe_ref_bf16():
        state.model.predict_many(batches)
    TL._launch = _launch
    S.stop()
    out["levers_env"] = os.environ.get("TT_BIO_LEVERS", "")
    out["stats_served_declined_b8_hp_hm"] = list(TL.STATS)
    out["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    flush()

    ok = [r for r in out["rows"] if r.get("ms_per_call") and (a.abl or a.fid or a.gate16 or a.ln1p or r.get("bit_exact_vs_base"))]
    if ok:
        best = min(ok, key=lambda r: r["ms_per_call"])
        base = next((r for r in out["rows"] if r["setting"] == "base"), {})
        print(f"best{' (timing only)' if a.abl or a.fid or a.gate16 or a.ln1p else ' bit-exact'}: {best['setting']} {best['ms_per_call']} ms/call vs base "
              f"{base.get('ms_per_call')} ({best.get('mJ_per_call')} vs {base.get('mJ_per_call')} mJ/call)",
              flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
