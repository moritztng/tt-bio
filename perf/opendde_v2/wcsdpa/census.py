#!/usr/bin/env python3
"""Card-free census for a one-pass softmax in the triangle attention: is a shift known BEFORE the scores safe?

A one-pass kernel computes exp(score - shift) with no measured row max, so the row's largest term must stay inside
the exponential's range: score_max - shift in (-87, +88), or the row comes out 0/0 or inf. This runs the upstream
fold on CPU (fp32) and wraps the reference `_attention`, which sees exactly the scores the kernel forms (q already
scaled, the mask bias, the triangle bias). Per call, over the rows that have a valid key, it reads:

    m      the true row max: what NO shift leaves in the exponent (needs -64 < m < 88, and m <= 0 if the SFPU
           exponential is only good for negative inputs)
    d      m - max_k(bias): what a bias-only shift leaves (same window)
    over   (|q_i| max_k|k_k| + max_k bias) - m >= 0: the overshoot of the Cauchy-Schwarz shift, which can never
           overflow (needs over < 64)
    s      max_i|q_i| max_k|k_k| of one (batch row, head): ONE scalar an iteration, the shift a kernel can load
           into the exponential's constant for free once max_k(bias) is folded into the resident bias. Its
           overshoot s - d is under 2 s, so s < 32 proves the iteration safe with nothing but two norms
           (`iters_s_out` counts the iterations that fail that proof, `rows_over2` the rows truly outside)

The lower edge is -64, not -87: with the max at e^-64 the terms a float drops are under e^-87, K e^-23 of the row
sum, and below that the row loses precision before it loses its sum. Rows whose keys are all masked are counted
apart (`rows_masked`): two-pass gives them a uniform row, one-pass gives 0/0, and nothing valid reads them.

The fold stops at the first diffusion call: the trunk (and the template / MSA pair stacks) is all that is wanted.
The census works a chunk of batch rows at a time, so a 512-token call (2.1 G scores) stays under ~10 GB.

    cd <dir of INPUT.json> && python -I census.py OUT.json --input INPUT.json --src UPSTREAM --ckpt CKPT [--no-msa]
"""
import argparse, json, os, sys, time
from pathlib import Path

import torch

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--input", required=True)
ap.add_argument("--src", required=True)
ap.add_argument("--ckpt", required=True)
ap.add_argument("--no-msa", action="store_true")
ap.add_argument("--seed", type=int, default=0)
A = ap.parse_args()
sys.path.insert(0, A.src)

from runner.batch_inference import build_predict_config  # noqa: E402
from runner.inference import InferenceRunner  # noqa: E402
from opendde.utils.seed import seed_everything  # noqa: E402
from opendde.model.triangular import layers as L, triangular as TR  # noqa: E402

REC, CUR, T0 = [], [None], time.time()
_attention = L._attention
LO, HI, CHUNK = -64.0, 80.0, 1 << 28


def dump(done):
    Path(A.out).write_text(json.dumps(dict(done=done, wall_s=round(time.time() - T0), input=A.input, seed=A.seed,
                                           window=[LO, HI], calls=REC)))


def census(query, key, value, biases):
    ARGS = (query, key, value, biases)
    with torch.no_grad():
        v4 = lambda t: t.reshape(t.shape[-4:]) if t.dim() > 4 else t   # noqa: E731  leading dims past the batch are 1
        query, key, biases = v4(query), v4(key), [v4(b) for b in biases]
        B, H, Q, K = *query.shape[:-1], key.shape[-2]
        r = dict(name=CUR[0], shape=[B, H, Q, K], rows=0, rows_masked=0, rows_m_out=0, rows_m_pos=0, rows_d_out=0,
                 rows_over=0, rows_over2=0, iters=0, iters_s_out=0, s_max=0.0, m_max=-1e30, m_min=1e30, d_max=-1e30, d_min=1e30, over_max=0.0, cs_max=0.0,
                 qk_absmax=0.0, bias_spread_max=0.0)
        step = max(1, CHUNK // (H * Q * K))
        for s in range(0, B, step):
            q, k = query[s:s + step].float(), key[s:s + step].float()
            qk = q @ k.transpose(-1, -2)                                # [b, H, Q, K]
            bias = sum((b[s:s + step] if b.shape[0] == B else b).float() for b in biases).expand(qk.shape)
            valid = bias > -1e8                                         # the mask bias is -1e9 on a padded key
            m = (qk + bias).max(-1).values
            bmax = bias.max(-1).values
            live = bmax > -1e8                                          # the row has a valid key
            bmin = torch.where(valid, bias, bias.new_tensor(float("inf"))).min(-1).values
            kn = torch.where(valid.any(-2), k.norm(dim=-1), k.new_zeros(())).max(-1).values   # [b, H], valid keys
            cs = q.norm(dim=-1) * kn[..., None]
            sc = torch.where(live, cs, cs.new_zeros(())).max(-1).values                   # [b, H]
            r["iters"] += sc.numel()
            r["iters_s_out"] += int((sc >= -LO / 2).sum())
            r["s_max"] = max(r["s_max"], sc.max().item())
            r["rows_over2"] += int(((sc[..., None] - (m - bmax) > -LO) & live).sum())
            m, d, over, cs, spread = m[live], (m - bmax)[live], (cs + bmax - m)[live], cs[live], (bmax - bmin)[live]
            r["rows"] += m.numel()
            r["rows_masked"] += int((~live).sum())
            if not m.numel():
                continue
            out = lambda x: int(((x > HI) | (x < LO)).sum())            # noqa: E731
            r["rows_m_out"] += out(m)
            r["rows_m_pos"] += int((m > 0).sum())
            r["rows_d_out"] += out(d)
            r["rows_over"] += int((over > -LO).sum())
            for key_, v, f in (("m_max", m, max), ("m_min", m, min), ("d_max", d, max), ("d_min", d, min),
                               ("over_max", over, max), ("cs_max", cs, max), ("bias_spread_max", spread, max),
                               ("qk_absmax", qk.abs(), max)):
                r[key_] = f(r[key_], (v.max() if f is max else v.min()).item())
        REC.append(r)
        if len(REC) % 10 == 0:
            dump(False)
            print(f"{len(REC)} calls {time.time() - T0:.0f} s {r['name']} {r['shape']} m [{r['m_min']:.1f}, "
                  f"{r['m_max']:.1f}] d [{r['d_min']:.1f}, {r['d_max']:.1f}] over {r['over_max']:.1f} s {r['s_max']:.1f} "
                  f"iters out {r['iters_s_out']}/{r['iters']} rows out {r['rows_over2']}", flush=True)
    return _attention(*ARGS)


L._attention = census
cfg = build_predict_config(out_dir=str(Path(A.out).with_suffix("")), device="cpu", model_name="opendde_v2",
                           load_checkpoint_path=A.ckpt, trimul_kernel="torch", triatt_kernel="torch",
                           enable_tf32=False, use_msa=not A.no_msa)
rnr = InferenceRunner(cfg)
for n, mod in rnr.model.named_modules():
    if isinstance(mod, TR.TriangleAttention):
        mod.register_forward_pre_hook(lambda _m, _a, _n=n: CUR.__setitem__(0, _n))


def stop(*_):
    dump(True)
    print(f"{len(REC)} attention calls, stopped at the diffusion module, {time.time() - T0:.0f} s", flush=True)
    os._exit(0)


rnr.model.diffusion_module.register_forward_pre_hook(stop)
seed_everything(seed=A.seed, deterministic=rnr.configs.deterministic)
rnr.predict_job(json.loads(Path(A.input).read_text())[0], A.seed)
dump(True)
