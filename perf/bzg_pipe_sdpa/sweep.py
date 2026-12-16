#!/usr/bin/env python3
"""Replay sweep for triatt_sdpa_tail and triatt_ln on real in-fold operands (cfcb_512, warm trunk).

One cfcb_512 fold (the trunk runs per fold at any batch width, so its kernel shapes at B=8 are these), cold then warm.
A third run captures cloned operands of the 3rd and 4th call of each kernel (one starting, one ending block). Each
config in the sweep then replays every captured call: reps x a block of `--per` calls between two device syncs, ms/call
is the median block / per. The output of every config is compared byte for byte with the default config's.

    TT_VISIBLE_DEVICES=11 python3 perf/bzg_pipe_sdpa/sweep.py --out out/sweep_c11.json
"""
from __future__ import annotations

import argparse, json, os, socket, statistics, subprocess, sys, tempfile, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
for p in (ROOT, ROOT / "perf", ROOT / "perf" / "other512", ROOT / "scripts" / "gpu_vs_tt"):
    sys.path.insert(0, str(p))
FIXTURE = ROOT / "perf" / "size512" / "fixtures" / "cfcb_512.yaml"

# config name -> {module: {global: value}}; the first is the default the rest are compared to
SDPA = {
    "default": {},
    "r8": {"ZT_R_OVERRIDE": 8},
    "r4": {"ZT_R_OVERRIDE": 4},
    "r16": {"ZT_R_OVERRIDE": 16},
    "kb1": {"K_BUF_OVERRIDE": 1},
    "r4_kb1": {"ZT_R_OVERRIDE": 4, "K_BUF_OVERRIDE": 1},
}
LN = {
    "default": {},
    "rb2": {"RB": 2},
    "rb8": {"RB": 8},
    "lnblk2": {"LN_BLK": 2},
    "lnblk4": {"LN_BLK": 4},
    "rb8_lnblk2": {"RB": 8, "LN_BLK": 2},
    "out3": {"OUT_ROWS": 3},
    "out4": {"OUT_ROWS": 4},
    "out6": {"OUT_ROWS": 6},
    "rb8_out4": {"RB": 8, "OUT_ROWS": 4},
}


def _sequence(path: Path) -> str:
    for line in path.read_text().splitlines():
        if line.strip().startswith("sequence:"):
            return line.split(":", 1)[1].strip()
    raise ValueError(f"no sequence in {path}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reps", type=int, default=7)
    ap.add_argument("--per", type=int, default=10)
    ap.add_argument("--passes", type=int, default=2, help="sweeps over every config, so a load drift shows up as disagreement")
    ap.add_argument("--kernels", default="sdpa,ln")
    ap.add_argument("--sdpa", default=",".join(SDPA))
    ap.add_argument("--ln", default=",".join(LN))
    ap.add_argument("--tokens", type=int, default=0, help="crop cfcb_512's chain to this many residues (0: all 512)")
    ap.add_argument("--save", default="", help="torch.save the default config's ln outputs and captured inputs here")
    ap.add_argument("--ref", default="", help="compare every ln config to outputs --save wrote (e.g. on the parent commit)")
    ap.add_argument("--soak", type=int, default=0, help="per ln config and call, this many more rebuilt + compared calls")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    import torch
    torch.set_grad_enabled(False)
    import ttnn
    from clocksample import during
    from tt_bio import esmfold2 as _E
    import tt_bio.tenstorrent as T
    import tt_bio.triatt_sdpa_tail as ST
    import tt_bio.triatt_ln as TL
    from tt_bio.main import to_batch
    from tt_bio.worker import _WorkerState, _ensure_local_artifacts
    import tt_baseline
    from fold_ab_multi import patch_boltz2_cfg
    tt_baseline.RECYCLING_STEPS, tt_baseline.SAMPLING_STEPS, tt_baseline.DIFFUSION_SAMPLES = 3, 200, 1
    patch_boltz2_cfg(diffusion_trace=True)
    _E.set_progress(lambda *x, **k: None)
    T.get_device(trace="diffusion")
    work = Path(tempfile.mkdtemp(prefix="bzg-pipe-sdpa-"))
    p = work / "v0.yaml"
    p.write_text("version: 1\nsequences:\n  - protein:\n      id: A\n"
                 f"      sequence: {_sequence(FIXTURE)[:a.tokens or None]}\n      msa: empty\n")
    cfg = dict(model="boltz2", fast=False, output_format="cif", recycling_steps=3, sampling_steps=200,
               diffusion_samples=1, seed=0, trace=True, msa_dir=str(work / "msa"), struct_dir=str(work / "out"),
               use_msa_server=False, msa_db_path=None, use_envdb=False, msa_endpoint=None, single_sequence=True,
               msa_server_url=None, msa_pairing_strategy="greedy", msa_server_username=None,
               msa_server_password=None, api_key_value=None, max_msa_seqs=8192,
               write_pae=False, write_pde=False, write_embeddings=False, method=None)
    _ensure_local_artifacts(cfg)
    state = _WorkerState("tenstorrent")
    state.load_model(cfg)
    state.bind_run("bzg-pipe-sdpa", cfg)
    state.pfn = lambda *x, **k: None
    model = state.model
    batches = [to_batch(state.prepare(p, method=None, progress=state.pfn)[0], state.torch_device)]

    def run():
        torch.manual_seed(0)
        with state._maybe_ref_bf16():
            return model.predict_many(batches)

    dev = T.get_device()
    sync = lambda: ttnn.synchronize_device(dev)  # noqa: E731
    out = dict(machine=socket.gethostname(), visible=os.environ.get("TT_VISIBLE_DEVICES"),
               git=subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                                  capture_output=True, text=True).stdout.strip(),
               grid=list(T.COMPUTE_GRID_MAIN), tokens=a.tokens or 512, started=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    flush = lambda: out_path.write_text(json.dumps(out, indent=1) + "\n")  # noqa: E731
    t0 = time.perf_counter(); run(); out["cold_s"] = round(time.perf_counter() - t0, 3)
    t0 = time.perf_counter(); run(); out["warm_s"] = round(time.perf_counter() - t0, 3)
    flush()

    def clone(v):
        if isinstance(v, ttnn.Tensor):
            return ttnn.clone(v, memory_config=v.memory_config(), dtype=v.dtype)
        if isinstance(v, (tuple, list)):
            return type(v)(clone(x) for x in v)
        return v

    def free(v):
        if isinstance(v, ttnn.Tensor):
            ttnn.deallocate(v)
        elif isinstance(v, (tuple, list)):
            for x in v:
                free(x)

    kernels = set(a.kernels.split(","))
    caps = {"sdpa": [], "ln": []}
    cnt = {"sdpa": 0, "ln": 0}
    lev = {}
    orig = {"sdpa": ST.sdpa_tail, "ln": TL.ln_qkvgb_heads}

    def wrap(name):
        fn = orig[name]

        def w(*args, **kw):
            cnt[name] += 1
            if cnt[name] in (3, 4):
                caps[name].append((clone(args), {k: clone(v) for k, v in kw.items()}))
                lev[name] = (T._LEVERS, T._ALSO)   # levers are bound only inside the fold; replay under them
            return fn(*args, **kw)
        return w

    ST.sdpa_tail, TL.ln_qkvgb_heads = wrap("sdpa"), wrap("ln")
    run()
    ST.sdpa_tail, TL.ln_qkvgb_heads = orig["sdpa"], orig["ln"]
    out["captured"] = {k: len(v) for k, v in caps.items()}
    out["shapes"] = {k: [[list(x.shape) + [str(x.dtype)] for x in ar if isinstance(x, ttnn.Tensor)]
                         + [f"{kk}={vv}" for kk, vv in kw.items() if not isinstance(vv, ttnn.Tensor)]
                         for ar, kw in v] for k, v in caps.items()}
    flush()

    def call(name, ar, kw):
        if name == "sdpa":
            r = ST.sdpa_tail(*ar, **kw)
            assert r is not None, "sdpa_tail declined"
            return r, None
        r = TL.ln_qkvgb_heads(*ar, **kw)
        assert r is not None, "ln_qkvgb_heads declined"
        (q, k, v), g, b = r
        return [q, k, v, g, b], r

    def host(t):
        if isinstance(t, list):
            return [host(x) for x in t]
        return ttnn.to_torch(ttnn.typecast(t, ttnn.bfloat16) if t.dtype != ttnn.bfloat16 else t)

    mods = {"sdpa": (ST, SDPA, a.sdpa), "ln": (TL, LN, a.ln)}
    saved_io = []
    ref = torch.load(a.ref) if a.ref else None
    if ref is not None:   # replay the reference run's own x (the fold upstream may differ), same dtype / layout / memory
        for ci, (ar, kw) in enumerate(caps["ln"]):
            x = ar[0]
            out[f"ln_c{ci}_fold_input_equal_ref"] = bool(torch.equal(host(x), ref[ci]["in"][0]))
            xr = ttnn.from_torch(ref[ci]["in"][0], dtype=x.dtype, layout=x.layout, device=dev, memory_config=x.memory_config())
            assert torch.equal(host(xr), ref[ci]["in"][0])
            caps["ln"][ci] = ((xr,) + tuple(ar[1:]), kw)
            ttnn.deallocate(x)
    res = out.setdefault("sweep", {})
    for name in ("sdpa", "ln"):
        if name not in kernels:
            continue
        mod, table, sel = mods[name]
        T._LEVERS, T._ALSO = lev[name]
        out.setdefault("levers", {})[name] = sorted(T._LEVERS)
        base = {}
        for cname in [c for _ in range(a.passes) for c in sel.split(",")]:
            over = table[cname]
            saved = {k: getattr(mod, k) for k in over}
            for k, v in over.items():
                setattr(mod, k, v)
            mod._CACHE.clear()
            row = res.setdefault(name, {}).setdefault(cname, {"over": {k: str(v) for k, v in over.items()}})
            try:
                for ci, (ar, kw) in enumerate(caps[name]):
                    o, owned = call(name, ar, kw); sync()          # compile + reference output
                    h = host(o)
                    same = lambda h, r: (all(torch.equal(x, y) for x, y in zip(h, r)) if isinstance(h, list)  # noqa: E731
                                         else torch.equal(h, r))
                    if cname == "default" and ci not in base:
                        base[ci] = h
                        row[f"c{ci}_equal"] = True
                        if name == "ln" and a.save:
                            saved_io.append({"in": [host(x) for x in ar[0:1]], "out": h})
                    else:   # every pass must agree, not just the last
                        row[f"c{ci}_equal"] = row.get(f"c{ci}_equal", True) and bool(same(h, base[ci]))
                    if name == "ln" and ref is not None:
                        row[f"c{ci}_equal_ref"] = row.get(f"c{ci}_equal_ref", True) and bool(same(h, ref[ci]["out"]))
                    if owned is not None:
                        free(owned)
                    for _ in range(a.soak if name == "ln" else 0):   # rebuilt each time, so each call is poisoned first
                        mod._CACHE.clear()
                        o, owned = call(name, ar, kw); sync()
                        ok = bool(same(host(o), base[ci]))
                        row[f"c{ci}_soak"] = row.get(f"c{ci}_soak", 0) + 1
                        row[f"c{ci}_soak_fail"] = row.get(f"c{ci}_soak_fail", 0) + (not ok)
                        free(owned)
                    blocks = []
                    with during(period=0.2) as clk:
                        for _ in range(a.reps):
                            sync(); t0 = time.perf_counter()
                            for _ in range(a.per):
                                o, owned = call(name, ar, kw)
                                if owned is not None:
                                    free(owned)
                            sync(); blocks.append((time.perf_counter() - t0) / a.per * 1e3)
                    row.setdefault(f"c{ci}_ms", []).append(round(statistics.median(blocks), 4))
                    row.setdefault(f"c{ci}_ms_all", []).append([round(b, 4) for b in blocks])
                    row.setdefault(f"c{ci}_clock", []).append(clk.line())
                print(name, cname, json.dumps({k: v for k, v in row.items() if not k.endswith("_all")}), flush=True)
            except Exception as e:  # a config that cannot build is recorded, not fatal
                row["error"] = repr(e)[:400] + (f" rejects={dict(list(TL.REJECTS.items())[-3:])}" if name == "ln" else "")
                print(name, cname, "ERROR", row["error"], flush=True)
            finally:
                for k, v in saved.items():
                    setattr(mod, k, v)
                mod._CACHE.clear()
            flush()
    if a.save:
        torch.save(saved_io, a.save)
    out["loadavg_end"] = os.getloadavg()[0]
    flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
