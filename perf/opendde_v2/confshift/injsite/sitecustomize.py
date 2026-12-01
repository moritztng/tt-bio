# opendde-v2-confshift test arm (CONFIDENTIAL, perf/opendde_v2): matched-draw stage bisect of the TT trunk against upstream.
#   KCS_TAPS=<upstream taps_seed<S>.pt from up_capture --record_rows --taps pf_in,msa_in,-1>
#   KCS_REPLAY=1        every cycle reads upstream's recorded MSA rows instead of its own draw
#   KCS_INJECT=pf_in|msa_in   on the last cycle, overwrite the real block of that stage's input with upstream's
#   KCS_INJECT=pf_in@K|pf_out@K  with per-cycle taps (up_capture --taps pf_in_all,pf_out_all): swap upstream's
#                       cycle-K pairformer input / output in; every cycle logs its TT-vs-upstream rel
#   KCS_LOG=<json>      rel_fro (float64) of TT vs upstream at the last cycle's msa_in, pf_in and pf_out (before any
#                       injection), one record per fold
# Applied after tt_bio.protenix imports, so ttnn is not imported before the CLI sets up the device.
import os

if os.environ.get("KCS_TAPS"):
    import importlib.abc
    import sys

    def _patch(P):
        import json
        import torch
        import ttnn
        taps = torch.load(os.environ["KCS_TAPS"], weights_only=False)
        inject = os.environ.get("KCS_INJECT", "")
        log, rec = os.environ.get("KCS_LOG"), {}

        if os.environ.get("KCS_REPLAY") == "1":
            def _rows(msa, n_cycles, depth, generator):
                rows = taps["rows"]
                assert len(rows) == n_cycles and all(len(r) == min(depth, msa.shape[0]) for r in rows), \
                    (len(rows), n_cycles, [len(r) for r in rows], depth)
                return [r.clone() for r in rows]
            P.msa_cycle_rows = _rows

        def _rel(t, u):
            h = ttnn.to_torch(t).double()
            n = u.shape[0]
            h = h.reshape(-1, *h.shape[-(u.dim()):])[0] if u.dim() == 2 else h.reshape(h.shape[-3:])
            h = h[:n, :n] if u.dim() == 3 else h[:n]
            u = u.double()
            return round(float((h - u).norm() / u.norm()), 5), round(float(h.norm() / u.norm()), 5)

        def _swap(t, u):
            h = ttnn.to_torch(t)
            shp = h.shape
            g = h.float().reshape(shp[-3:] if u.dim() == 3 else (-1, shp[-1]))
            n = u.shape[0]
            if u.dim() == 3:
                g[:n, :n] = u.float()
            else:
                g[:n] = u.float()
            return ttnn.from_torch(g.reshape(shp).to(h.dtype), dtype=t.dtype, layout=t.layout, device=t.device(),
                                   memory_config=t.memory_config())

        def _dump():
            if log:
                with open(log, "a") as fp:
                    fp.write(json.dumps(rec) + "\n")

        # KCS_HOSTOP=<tmul_out,tmul_in,tatt_start,tatt_end,trans_z | all>: inside the TRUNK pairformer only, those z
        # ops run as upstream's own fp32 modules on the host (the checkpoint's block i for layer i) instead of on the
        # device: the device's input z goes down, upstream's update comes back (z + u rounded to bf16 RNE by torch for
        # add_to_input, else u in bf16 for the device's residual add). Op-type bisect of the per-pass device error.
        names = {"tmul_out": "triangle_multiplication_start", "tmul_in": "triangle_multiplication_end",
                 "tatt_start": "triangle_attention_start", "tatt_end": "triangle_attention_end",
                 "trans_z": "transition_z"}
        hs = os.environ.get("KCS_HOSTOP", "")
        HOST = {"on": False, "blk": 0, "paths": {},
                "ops": set(names) if hs == "all" else set(filter(None, hs.split(",")))}
        if HOST["ops"]:
            sys.path.append(os.environ["KCS_UPSITE"])  # upstream's own package (ref venv site-packages), after ours
            from runner.batch_inference import build_predict_config
            from runner.inference import InferenceRunner
            import tt_bio.tenstorrent as T
            torch.set_num_threads(int(os.environ.get("KCS_HOST_THREADS", "16")))
            up = InferenceRunner(build_predict_config(
                out_dir="/tmp/kcs_hostop", dtype="fp32", device="cpu", model_name="opendde_v2",
                load_checkpoint_path=os.environ["KCS_CKPT"], trimul_kernel="torch", triatt_kernel="torch",
                enable_tf32=False, use_msa=True)).model.pairformer_stack.blocks.eval()
            UPN = {"tmul_out": "tri_mul_out", "tmul_in": "tri_mul_in", "tatt_start": "tri_att_start",
                   "tatt_end": "tri_att_end", "trans_z": "pair_transition"}
            n_tok = taps["pf_in_all"][0][1].reshape(taps["pf_in_all"][0][1].shape[-3:]).shape[0]

            def _host(op, blk, orig):
                mod = getattr(up[blk], UPN[op])

                def run(x, *a, add_to_input=False, **k):
                    h = ttnn.to_torch(x)
                    shp = h.shape
                    g = h.float().reshape(shp[-3:])
                    zin = g[:n_tok, :n_tok].contiguous()
                    m = torch.ones(n_tok, n_tok)
                    with torch.no_grad():
                        if op == "tatt_end":
                            u = mod(zin.transpose(0, 1).contiguous(), mask=m, triangle_attention="torch").transpose(0, 1)
                        elif op == "trans_z":
                            u = mod(zin)
                        elif op.startswith("tatt"):
                            u = mod(zin, mask=m, triangle_attention="torch")
                        else:
                            u = mod(zin, mask=m, triangle_multiplicative="torch")
                    key = f"{op}:{'add' if add_to_input else 'upd'}"
                    HOST["paths"][key] = HOST["paths"].get(key, 0) + 1
                    if add_to_input:
                        g[:n_tok, :n_tok] = zin + u
                        out = ttnn.from_torch(g.reshape(shp).to(torch.bfloat16), dtype=x.dtype, layout=x.layout,
                                              device=x.device(), memory_config=x.memory_config())
                        ttnn.copy(out, x)  # in place, as the device's add_to_input path is
                        ttnn.deallocate(out)
                        return x
                    o = torch.zeros_like(g)
                    o[:n_tok, :n_tok] = u
                    return ttnn.from_torch(o.reshape(shp), dtype=x.dtype, layout=x.layout,
                                           device=x.device(), memory_config=x.memory_config())
                return run

            layer_call = T.PairformerLayer.__call__

            def _layer(self, *a, **k):
                if not HOST["on"]:
                    return layer_call(self, *a, **k)
                blk = HOST["blk"]
                HOST["blk"] += 1
                saved = {}
                for op in HOST["ops"]:
                    attr = names[op]
                    orig = getattr(self, attr, None)
                    if orig is None:
                        continue
                    saved[attr] = orig
                    object.__setattr__(self, attr, _host(op, blk, orig))
                try:
                    return layer_call(self, *a, **k)
                finally:
                    for attr, v in saved.items():
                        object.__setattr__(self, attr, v)
            T.PairformerLayer.__call__ = _layer

        init = P.Trunk.__init__

        def _init(self, *a, **k):
            init(self, *a, **k)
            pf, msa, last = self.PF, self._msa, lambda: self.N_CYCLES - 1
            calls = {"pf": 0, "msa": 0}

            def _msa(z3, *a, **k):
                c = calls["msa"]
                calls["msa"] += 1
                if c == last():
                    rec["msa_in"] = _rel(z3, taps["msa_in"])
                    if inject == "msa_in":
                        z3 = _swap(z3, taps["msa_in"])
                return msa(z3, *a, **k)

            def _pf(s, z3, *a, **k):
                c = calls["pf"]
                calls["pf"] += 1
                if "pf_in_all" in taps:
                    return _pf_cycle(c, s, z3, *a, **k)
                if c != last():
                    return pf(s, z3, *a, **k)
                s_up, z_up = taps["pf_in"]
                s_up, z_up = s_up.reshape(-1, s_up.shape[-1]), z_up.reshape(z_up.shape[-3:])
                rec["pf_in_s"], rec["pf_in_z"] = _rel(s, s_up), _rel(z3, z_up)
                if inject == "pf_in":
                    s, z3 = _swap(s, s_up), _swap(z3, z_up)
                s, z3 = pf(s, z3, *a, **k)
                so, zo = taps["-1"]
                rec["pf_out_s"], rec["pf_out_z"] = _rel(s, so.reshape(-1, so.shape[-1])), _rel(z3, zo.reshape(zo.shape[-3:]))
                rec["inject"], rec["replay"] = inject, os.environ.get("KCS_REPLAY") == "1"
                _dump()
                print(f"[kcs] {rec}", file=sys.stderr, flush=True)
                return s, z3
            def _pf_cycle(c, s, z3, *a, **k):
                # Per-cycle taps: rel (and norm ratio) of the TT pairformer input/output to upstream's at EVERY cycle;
                # pf_in@K swaps upstream's cycle-K input in, pf_out@K swaps upstream's cycle-K output out (so the
                # recycle, template and MSA module of cycle K+1 run on the device from upstream's carry).
                s_up, z_up = taps["pf_in_all"][c]
                s_up, z_up = s_up.reshape(-1, s_up.shape[-1]), z_up.reshape(z_up.shape[-3:])
                r = {"cycle": c, "in_s": _rel(s, s_up), "in_z": _rel(z3, z_up)}
                if inject == f"pf_in@{c}":
                    s, z3 = _swap(s, s_up), _swap(z3, z_up)
                    r["swap"] = "in"
                HOST["blk"] = 0
                HOST["on"] = bool(HOST["ops"])
                s, z3 = pf(s, z3, *a, **k)
                HOST["on"] = False
                if HOST["ops"]:
                    r["hostop"] = {"ops": sorted(HOST["ops"]), "blocks": HOST["blk"], "paths": dict(HOST["paths"])}
                so, zo = taps["pf_out_all"][c]
                so, zo = so.reshape(-1, so.shape[-1]), zo.reshape(zo.shape[-3:])
                r["out_s"], r["out_z"] = _rel(s, so), _rel(z3, zo)
                if inject == f"pf_out@{c}":
                    s, z3 = _swap(s, so), _swap(z3, zo)
                    r["swap"] = "out"
                r["inject"], r["replay"] = inject, os.environ.get("KCS_REPLAY") == "1"
                if log:
                    with open(log, "a") as fp:
                        fp.write(json.dumps(r) + "\n")
                print(f"[kcs] {r}", file=sys.stderr, flush=True)
                return s, z3

            self.PF, self._msa = _pf, _msa
        P.Trunk.__init__ = _init

    class _Hook(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name != "tt_bio.protenix":
                return None
            sys.meta_path.remove(self)
            import importlib.util
            spec = importlib.util.find_spec(name)
            ex = spec.loader.exec_module

            def _exec(mod):
                ex(mod)
                _patch(mod)
            spec.loader.exec_module = _exec
            return spec

    sys.meta_path.insert(0, _Hook())

# OPENDDE_V2_RNE_ADD=1 (OPENDDE_V2_RNE_DIR=<tree>/perf/opendde_v2): every bf16 ttnn.add/add_ through fp32 + SFPU typecast (RNE),
# the rnesite arm, so a matched-draw replay can carry it (one sitecustomize per process).
if os.environ.get("OPENDDE_V2_RNE_ADD") == "1":
    import atexit
    import sys
    sys.path.insert(0, os.environ["OPENDDE_V2_RNE_DIR"])
    import rne_add
    rne_add.install()
    atexit.register(lambda: sys.stderr.write(f"[rne_add] pid {os.getpid()} served {rne_add.STATS[0]}\n"))

# KCS_STATS=1: at exit, how many pair residual sums the engine's own RNE path served and what rne_add declined.
if os.environ.get("KCS_STATS") == "1":
    import atexit
    import sys

    def _stats():
        T, R = sys.modules.get("tt_bio.tenstorrent"), sys.modules.get("tt_bio.rne_add")
        if T is None:
            return
        sys.stderr.write(f"[kcs-stats] pid {os.getpid()} PAIR_RNE_ADD {getattr(T, 'PAIR_RNE_ADD_STATS', None)} "
                         f"PAIR_INPLACE {T.PAIR_INPLACE_STATS} ADD_ROWS {T.TRANSITION_ADD_ROWS_STATS} "
                         f"rne_add {getattr(R, 'STATS', None)} rejects {sorted(getattr(R, 'REJECTS', {}).items())[:20]}\n")
    atexit.register(_stats)
