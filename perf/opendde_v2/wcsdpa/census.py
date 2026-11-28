#!/usr/bin/env python3
"""Card-free census for a one-pass softmax in the triangle attention: is a shift known BEFORE the scores safe?

A one-pass kernel computes exp(score - shift) with no measured row max, so the row's largest term must stay inside
the exponential's range: score_max - shift in (-87, +88), or the row comes out 0/0 or inf. This runs the upstream
fold on CPU (fp32, the wcprec harness and its venv) and wraps the reference `_attention`, which sees exactly the
scores the kernel forms (q already scaled, the mask bias, the triangle bias). Per call and per row it reads:

    m      the true row max
    d      m - max_k(bias): what a bias-only shift leaves in the exponent (needs -87 < d < 88)
    over   (|q_i| max_k|k_k| + max_k bias) - m >= 0: the overshoot of the Cauchy-Schwarz shift, which can never
           overflow (needs over < 87, and < ~70 to keep 17 nats under the max)

The fold stops at the first diffusion call: the trunk (and the template / MSA pair stacks) is all that is wanted.

    cd ~/conf/opendde-v2/wcprec && venv/bin/python -I <this file> OUT.json [--feature msa] [--seed 0]
"""
import argparse, json, os, sys, time
from pathlib import Path

import torch

WC = Path.home() / "conf/opendde-v2/wcprec"
sys.path.insert(0, str(WC / "src/OpenDDE-beta-opendde-v2-release-rc"))
CKPT = Path.home() / "conf/opendde-v2/drop/opendde_v2_rc_bf16.pt"
ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--feature", default="msa")
ap.add_argument("--seed", type=int, default=0)
A = ap.parse_args()

from runner.batch_inference import build_predict_config  # noqa: E402
from runner.inference import InferenceRunner  # noqa: E402
from opendde.utils.seed import seed_everything  # noqa: E402
from opendde.model.triangular import layers as L, triangular as TR  # noqa: E402

REC, CUR, T0 = [], [None], time.time()
_attention = L._attention


def dump(done):
    Path(A.out).write_text(json.dumps(dict(done=done, wall_s=round(time.time() - T0), feature=A.feature, seed=A.seed,
                                           calls=REC)))


def census(query, key, value, biases):
    with torch.no_grad():
        q, k = query.double(), key.double()
        qk = q @ k.transpose(-1, -2)                                  # [*, H, Q, K]
        bias = sum(b.double() for b in biases).expand(qk.shape)
        valid = bias > -1e8                                           # the mask bias is -1e9 on a padded key
        a = qk + bias
        m = a.max(-1).values
        bmax = bias.max(-1).values
        bmin = torch.where(valid, bias, torch.full_like(bias, float("inf"))).min(-1).values
        kn = torch.where(valid.any(-2), k.norm(dim=-1), torch.zeros(())).max(-1).values      # [*, H] over valid keys
        cs = q.norm(dim=-1) * kn[..., None]                           # [*, H, Q]
        over = cs + bmax - m
        d = m - bmax
        REC.append(dict(name=CUR[0], shape=list(qk.shape), m_max=m.max().item(), m_min=m.min().item(),
                        d_max=d.max().item(), d_min=d.min().item(), over_max=over.max().item(),
                        over_p999=over.flatten().kthvalue(max(1, int(0.999 * over.numel()))).values.item(),
                        over_med=over.median().item(), cs_max=cs.max().item(), qk_absmax=qk.abs().max().item(),
                        bias_spread_max=(bmax - bmin).max().item(), rows=m.numel(),
                        rows_over70=int((over > 70).sum()), rows_d_out=int(((d > 80) | (d < -70)).sum()),
                        rows_m_out=int(((m > 80) | (m < -70)).sum())))
        if len(REC) % 100 == 0:
            dump(False)
    return _attention(query, key, value, biases)


L._attention = census
cfg = build_predict_config(out_dir=str(Path(A.out).with_suffix("")), device="cpu", model_name="opendde_v2",
                           load_checkpoint_path=str(CKPT), trimul_kernel="torch", triatt_kernel="torch",
                           enable_tf32=False,
                           **{"use_msa": False, **json.loads((WC / "inputs/flags.json").read_text())[A.feature]})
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
rnr.predict_job(json.loads((WC / f"inputs/{A.feature}.json").read_text())[0], A.seed)
dump(True)
