#!/usr/bin/env python3
"""Who frees the DiT output under dit_shoist? (OpenFold3 dies at openfold3_diffusion_module.py `_decode`'s
layer_norm on a freed `ai_pad`, first eager diffusion step.)

Wraps `ttnn.deallocate` to remember, per buffer address and per python id, the stack of every free, and
wraps `_decode` so that when it throws, the free that hit `ai_pad` is printed. A view (reshape, slice) can
share the buffer of the tensor it came from, so the address key catches a free through another name.

    TT_VISIBLE_DEVICES=2 TT_BIO_LEASE_CARDS=2 TT_BIO_LEASE_HOLDER=worker:bxf-of3 \
      TT_BIO_LEVERS=+dit_shoist python3 perf/bxf_of3/shoist_probe.py [--normal] --out out.json
"""
import argparse, json, os, sys, traceback
from pathlib import Path

TREE = Path(__file__).resolve().parents[2]


def _addr(t):
    try:
        return int(t.buffer_address())
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--normal", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    for p in (TREE, TREE / "scripts" / "gpu_vs_tt", TREE / "perf"):
        sys.path.insert(0, str(p))
    import ttnn
    import tt_baseline as B
    import tt_bio.openfold3_diffusion_module as DM
    from tt_bio.main import _detect_p300_devices, _find_ttnn_mesh_graph_descriptor, _resolve_sampling_steps
    if _detect_p300_devices() and not os.environ.get("TT_MESH_GRAPH_DESC_PATH"):
        mgd = _find_ttnn_mesh_graph_descriptor("p150_mesh_graph_descriptor.textproto")
        if mgd:
            os.environ["TT_MESH_GRAPH_DESC_PATH"] = mgd
    by_addr, by_id = {}, {}
    real_dealloc = ttnn.deallocate

    def dealloc(t, *args, **kw):
        st = "".join(traceback.format_stack(limit=7)[:-1])
        ad = _addr(t)
        if ad is not None:
            by_addr.setdefault(ad, []).append(st)
        by_id[id(t)] = st
        return real_dealloc(t, *args, **kw)

    ttnn.deallocate = dealloc
    report = {"levers": os.environ.get("TT_BIO_LEVERS", ""), "fast": not a.normal}
    cls = DM.OF3DiffusionModule
    real_decode = cls._decode

    def decode(self, ai_pad, *args, **kw):
        ad, ident = _addr(ai_pad), id(ai_pad)
        try:
            return real_decode(self, ai_pad, *args, **kw)
        except Exception as e:
            report.update(error=str(e)[:400], ai_pad_addr=ad, ai_pad_shape=str(getattr(ai_pad, "shape", "?")),
                          freed_by_id=by_id.get(ident), freed_by_addr=by_addr.get(ad) if ad else None,
                          dit_out_addr=out_addr.get("dit_out"), dit_out_is_ai_pad=out_addr.get("dit_out_id") == ident,
                          freed_dit_out=by_addr.get(out_addr.get("dit_out")),
                          is_allocated=getattr(ai_pad, "is_allocated", lambda: "?")())
            raise

    cls._decode = decode
    import tt_bio.openfold3_diffusion_transformer as DT
    dit_cls = DT.OF3DiffusionTransformer
    real_dit = dit_cls.__call__
    out_addr = {}

    def dit_call(self, *args, **kw):
        out = real_dit(self, *args, **kw)
        out_addr["dit_out"] = _addr(out)
        out_addr["dit_out_id"] = id(out)
        return out

    dit_cls.__call__ = dit_call
    B.SAMPLING_STEPS = _resolve_sampling_steps(None, "openfold3")
    fx = TREE / "perf" / "size512" / "fixtures"
    try:
        one_fold = B.build_fold("openfold3", TREE / ".msa_xmodel_openfold3_512", fx / "cdk2x2_512.yaml",
                                fx / "cdk2x2_512.a3m", samples=1, fast=not a.normal)[0]
        one_fold()
        report["outcome"] = "fold completed (no crash)"
    except Exception as e:
        report.setdefault("error", str(e)[:400])
        report["outcome"] = "crashed"
    print(json.dumps({k: v for k, v in report.items() if not k.startswith("freed")}), flush=True)
    for k in ("freed_by_id", "freed_by_addr", "freed_dit_out"):
        v = report.get(k)
        if isinstance(v, list):
            v = f"{len(v)} free(s) at this address:\n" + "\n--\n".join(v)
        print(f"--- {k}:\n{v}", flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
