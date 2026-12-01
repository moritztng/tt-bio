"""Card-free precision map for the OpenDDE v2 model: per op family, the error a weight/activation format and a math
fidelity add to a module, emulated on the CPU against the upstream float64 golden. CONFIDENTIAL (row opendde-v2-wc-precision).

    venv/bin/python -I perf/opendde_v2/wcprec/prec_emu.py --golden ~/conf/opendde-v2/wcprec/goldens/<module>__call0.pt [--arms A,B] --out <json>

Every nn.Linear inside the module is replaced by a float64 matmul whose operands are first cast to the arm's formats
and truncated as the arm's fidelity truncates them; everything else (LN, softmax, the triangle einsum, attention)
runs in float64, so an arm's error is that family's linear formats alone. Family = the first child of the module
under test that owns the linear (tri_mul_out, tri_att_start, pair_transition, attention_pair_bias, ...), plus "all".

Formats follow the chip: bfp8_b / bfp4_b share one exponent over 16 consecutive values of a tile face row (weights
stored [K, N] so the block runs along N, activations [M, K] along K), 7 / 3 magnitude bits, round to nearest.
Fidelity (perf/rfd4/relu/fidelity_emu.py): srcA = weight, srcB = activation. Phase 1 = A hi (hidden + 4 MSBs) x B hi
(hidden + 6 MSBs), phase 2 = A lo x B hi, phase 3 = A hi x B lo, phase 4 = A lo x B lo. LoFi = phase 1, HiFi2 = 1+2,
HiFi3 = 1+2+3, HiFi4 = all. Accumulation float64 (fp32 dest on chip).
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

WC = Path.home() / "conf/opendde-v2/wcprec"
CKPT = Path.home() / "conf/opendde-v2/drop/opendde_v2_rc_bf16.pt"


def trunc(x, bits):
    m, e = torch.frexp(x)
    s = 2.0 ** bits
    return torch.ldexp(torch.trunc(m * s) / s, e)


def bf16(x):
    return x.to(torch.bfloat16).double()


def bfp(x, mbits):
    """Block float along the last dim, 16 values per block, `mbits` magnitude bits below the shared exponent."""
    sh = x.shape
    n = sh[-1]
    pad = (-n) % 16
    if pad:
        x = torch.nn.functional.pad(x, (0, pad))
    b = x.reshape(*x.shape[:-1], -1, 16)
    _, e = torch.frexp(b.abs().amax(-1, keepdim=True))
    q = torch.ldexp(torch.ones_like(b[..., :1]), e - mbits)
    lim = 2 ** mbits - 1
    out = (torch.round(b / q).clamp(-lim, lim) * q).reshape(*x.shape[:-1], -1)
    return out[..., :n]


FMT = {"f64": lambda t: t, "fp32": lambda t: t.float().double(), "bf16": bf16,
       "bfp8": lambda t: bfp(t, 7), "bfp4": lambda t: bfp(t, 3)}


PHASES = {"LoFi": 1, "HiFi2": 2, "HiFi3": 3, "HiFi4": 4}


def fid_mm(x, w, fid):
    """x [M, K] (srcB), w [K, N] (srcA), product under a math fidelity. A trailing 'b' (HiFi2b, ...) is the
    fp32_dest_acc_en=False mode: dest holds bf16, so the running sum is rounded to bf16 after every phase of every
    32-wide K tile (the order the FPU walks it); without it dest is fp32-like and float64 stands in for it."""
    if fid.endswith("b"):
        n = PHASES[fid[:-1]]
        xh, wh = trunc(x, 7), trunc(w, 5)
        terms = [(xh, wh), (xh, w - wh), (x - xh, wh), (x - xh, w - wh)][:n]
        acc = None
        for k in range(0, x.shape[-1], 32):
            for xa, wa in terms:
                p = xa[..., k:k + 32] @ wa[..., k:k + 32, :]
                acc = bf16(p if acc is None else acc + p)
        return acc
    if fid == "HiFi4":
        return x @ w
    xh, wh = trunc(x, 7), trunc(w, 5)
    if fid == "LoFi":
        return xh @ wh
    if fid == "HiFi2":
        return xh @ w
    if fid == "HiFi3":
        return x @ w - (x - xh) @ (w - wh)
    raise ValueError(fid)


class QLinear(nn.Module):
    def __init__(self, lin, arm):
        super().__init__()
        self.lin, self.arm = lin, arm

    @property
    def weight(self):
        """Code that reads the weight directly (upstream folds an LN into the pair-bias projection) gets the stored
        format; its matmul then runs outside the fidelity emulation."""
        return FMT[self.arm[0]](self.lin.weight.double().t().contiguous()).t().to(self.lin.weight.dtype)

    @property
    def bias(self):
        return self.lin.bias

    def forward(self, x):
        wf, af, fid = self.arm
        w = FMT[wf](self.lin.weight.double().t().contiguous())       # [K, N], blocks along N
        sh = x.shape
        xa = FMT[af](x.double().reshape(-1, sh[-1]))                  # [M, K], blocks along K
        y = fid_mm(xa, w, fid)
        if self.lin.bias is not None:
            y = y + self.lin.bias.double()
        return y.reshape(*sh[:-1], -1).to(x.dtype)   # the e2e fold runs fp32, the module sweep float64


def q_combine(mod, arm):
    """Triangle-multiplication einsum (`_combine_projections`, a @ b per channel) under an arm: a is in0 (srcB, the
    activation format, blocks along the contraction), b is in1 (srcA, the weight format, blocks along its rows)."""
    orig = type(mod)._combine_projections
    perm = (lambda t, d: t.permute(*range(t.dim() - 3), *(t.dim() - 3 + i for i in d)))

    def f(a, b):
        if mod._outgoing:
            a, b = perm(a, (2, 0, 1)), perm(b, (2, 1, 0))
        else:
            a, b = perm(a, (2, 1, 0)), perm(b, (2, 0, 1))
        wf, af, fid = arm
        p = fid_mm(FMT[af](a.double()), FMT[wf](b.double()), fid)
        return perm(p, (1, 2, 0)).to(a.dtype)
    return f


EINSUM = "@einsum"


def apply_map(mod, lins, assign):
    """assign: linear name (or '<trimul>.@einsum') -> arm; returns an undo closure."""
    undo = []
    for n, arm in assign.items():
        parent, _, leaf = n.rpartition(".")
        owner = mod.get_submodule(parent) if parent else mod
        if leaf == EINSUM:
            owner._combine_projections = q_combine(owner, arm)
            undo.append(lambda o=owner: o.__dict__.pop("_combine_projections"))
        else:
            setattr(owner, leaf, QLinear(lins[n], arm))
            undo.append(lambda o=owner, l=leaf, m=lins[n]: setattr(o, l, m))
    return lambda: [u() for u in undo]


def parse_map(spec):
    """'regex=w:a:f;regex=w:a:f' -> [(regex, arm)], first match wins."""
    out = []
    for item in filter(None, spec.split(";")):
        r, _, arm = item.rpartition("=")
        out.append((re.compile(r), tuple(arm.split(":"))))
    return out


def family_of(name):
    return name.split(".")[0] if "." in name else "_self"


def build_model():
    import opendde.model.opendde as om
    from runner.batch_inference import build_predict_config
    from runner.inference import apply_runtime_compatibility, inference_model_state, load_checkpoint_file, skip_weight_init
    cfg = build_predict_config(out_dir="/tmp/wcprec-out", device="cpu", model_name="opendde_v2",
                               load_checkpoint_path=str(CKPT), trimul_kernel="torch", triatt_kernel="torch",
                               enable_tf32=False, use_msa=True)
    cfg = apply_runtime_compatibility(cfg, torch.device("cpu"))
    with skip_weight_init():
        model = om.OpenDDE(cfg)
    built = [m for m in om.OpenDDE.TRAINING_ONLY_MODULES if hasattr(model, m)]
    model.load_state_dict(inference_model_state(load_checkpoint_file(str(CKPT)), keep=built), strict=cfg.load_strict)
    return model.eval()


def to64(o):
    if isinstance(o, torch.Tensor):
        return o.double() if o.is_floating_point() else o
    if isinstance(o, (list, tuple)):
        return type(o)(to64(v) for v in o)
    if isinstance(o, dict):
        return {k: to64(v) for k, v in o.items()}
    return o


def flat(o):
    if isinstance(o, torch.Tensor):
        return [o]
    if isinstance(o, (list, tuple)):
        return [t for v in o for t in flat(v)]
    if isinstance(o, dict):
        return [t for k in sorted(o) for t in flat(o[k])]
    return []


def rel_rms(a, ref):
    return [float(((x.double() - r.double()).pow(2).mean().sqrt() / r.double().pow(2).mean().sqrt().clamp_min(1e-30)))
            for x, r in zip(flat(a), flat(ref)) if r.is_floating_point() and r.numel() > 1]


DEFAULT_ARMS = [("bf16", "bf16", "HiFi4"), ("bf16", "bf16", "HiFi3"), ("bf16", "bf16", "HiFi2"),
                ("bfp8", "bf16", "HiFi4"), ("bfp8", "bf16", "HiFi2"), ("bfp8", "bf16", "LoFi"),
                ("bfp8", "bfp8", "HiFi2"), ("bfp8", "bfp8", "LoFi"),
                ("bfp4", "bf16", "HiFi2"), ("bfp4", "bf16", "LoFi"), ("bfp4", "bfp8", "LoFi")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--golden", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--arms", default="")
    ap.add_argument("--families", default="", help="comma list; default every family plus 'all'")
    ap.add_argument("--base", default="", help="today's map, 'regex=w:a:f;...' over linear names and "
                    "'<trimul>.@einsum'; first match wins, unmatched stay float64")
    ap.add_argument("--groups", default="", help="'name=regex;...': each group switched alone to every arm on top of "
                    "--base (replaces the family loop); adds key 'today' = --base alone")
    ap.add_argument("--src", default=str(WC / "src/OpenDDE-beta-opendde-v2-release-rc"), help="upstream source tree")
    a = ap.parse_args()
    sys.path.insert(0, a.src)
    g = torch.load(a.golden, map_location="cpu", weights_only=False)
    model = build_model()
    mod = model.get_submodule(g["module"]).double()
    lins = {n: m for n, m in mod.named_modules() if isinstance(m, nn.Linear)}
    fams = sorted({family_of(n) for n in lins})
    want = a.families.split(",") if a.families else fams + (["all"] if len(fams) > 1 else [])
    arms = [tuple(s.split(":")) for s in a.arms.split(",")] if a.arms else DEFAULT_ARMS
    args, kwargs = to64(g["args"]), to64(g["kwargs"])
    ref = g.get("output_f64")

    def run():
        with torch.no_grad():
            return mod(*args, **kwargs)

    t0 = time.time()
    base = run()
    if ref is None:                                   # golden without a float64 output: our float64 rerun is the ref
        ref = base
    res = {"module": g["module"], "cls": g["cls"], "feature": g["feature"], "families": fams,
           "linears": {f: [n for n in lins if family_of(n) == f] for f in fams},
           "floor_f64_rerun": rel_rms(base, ref), "floor_fp32_golden": rel_rms(g["output"], ref), "arms": {}}
    print(g["module"], "f64 rerun", res["floor_f64_rerun"], "fp32 golden", res["floor_fp32_golden"],
          f"{time.time() - t0:.1f}s", flush=True)
    if a.groups:
        names = list(lins) + [n + "." + EINSUM for n, m in mod.named_modules() if hasattr(m, "_combine_projections")]
        base = {}
        for n in names:
            arm = next((arm for r, arm in parse_map(a.base) if r.search(n)), None)
            if arm:
                base[n] = arm
        res["base"] = {n: ":".join(v) for n, v in base.items()}
        undo = apply_map(mod, lins, base)
        res["arms"]["today"] = rel_rms(run(), ref)
        undo()
        print("today", ["%.2e" % e for e in res["arms"]["today"]], flush=True)
        groups = [(g.split("=", 1)[0], re.compile(g.split("=", 1)[1])) for g in filter(None, a.groups.split(";"))]
        res["groups"] = {}
        for gname, r in groups:
            members = [n for n in names if r.search(n)]
            res["groups"][gname] = members
            for arm in arms:
                undo = apply_map(mod, lins, {**base, **{n: arm for n in members}})
                err = rel_rms(run(), ref)
                undo()
                key = f"{gname}|{':'.join(arm)}"
                res["arms"][key] = err
                print(key, ["%.2e" % e for e in err], flush=True)
        want = []
    for fam in want:
        names = [n for n in lins if fam == "all" or family_of(n) == fam]
        for arm in arms:
            for n in names:
                parent, _, leaf = n.rpartition(".")
                setattr(mod.get_submodule(parent) if parent else mod, leaf, QLinear(lins[n], arm))
            err = rel_rms(run(), ref)
            for n in names:
                parent, _, leaf = n.rpartition(".")
                setattr(mod.get_submodule(parent) if parent else mod, leaf, lins[n])
            key = f"{fam}|{':'.join(arm)}"
            res["arms"][key] = err
            print(key, ["%.2e" % e for e in err], flush=True)
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
