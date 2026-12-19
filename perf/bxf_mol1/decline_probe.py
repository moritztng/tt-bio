"""Which trunk calls MISS their fused kernel in a real Mol-1 fold, and why.

`census_cand_c10` counted the misses (160 `triatt_sdpa_tail` declines/fold, template `trimul`
missing T1 and T2 entirely, ~1,044 separate `pair_ln` calls) but not their reason. This runs one
warm fold with the op entry points wrapped, and prints every decline grouped by (op, shape, reason)
with its count. No timing claim: it is an eligibility read, so a loaded box is fine.
"""
from __future__ import annotations
import argparse, os, sys
from collections import Counter
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--target", default="cdk2x2")
    ap.add_argument("--levers", default=None)
    ap.add_argument("--fast", action="store_true")
    a = ap.parse_args()
    if a.levers is not None:
        os.environ["TT_BIO_LEVERS"] = a.levers

    tree = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(tree))
    sys.path.insert(0, str(tree / "scripts" / "gpu_vs_tt"))
    sys.path.insert(0, str(tree / "perf"))

    from tt_bio.main import _detect_p300_devices, _find_ttnn_mesh_graph_descriptor
    if _detect_p300_devices() and not os.environ.get("TT_MESH_GRAPH_DESC_PATH"):
        mgd = _find_ttnn_mesh_graph_descriptor("p150_mesh_graph_descriptor.textproto")
        if mgd:
            os.environ["TT_MESH_GRAPH_DESC_PATH"] = mgd

    import tt_bio.trimul_tail as T
    import tt_bio.triatt_ln as TLN
    import tt_bio.triatt_sdpa_tail as TST
    import tt_bio.pair_ln as PLN
    import tt_baseline as B

    dec = Counter()
    srv = Counter()

    def shp(t):
        try:
            return "x".join(str(int(d)) for d in t.shape)
        except Exception:
            return "?"

    def wrap_t1(orig):
        def f(x, ln_w, ln_b, wpT, wgT, wgo, ckc, grid, mask=None, **kw):
            out = orig(x, ln_w, ln_b, wpT, wgT, wgo, ckc, grid, mask=mask, **kw)
            key = ("T1", shp(x))
            if out is None:
                why = None
                try:
                    why = T.t1_eligible(x, ln_w, ln_b, wpT, wgT, wgo, mask)
                except Exception as e:
                    why = f"<eligible raised {type(e).__name__}>"
                dec[key + (str(why),)] += 1
            else:
                srv[key] += 1
            return out
        return f

    def wrap_t2(orig):
        def f(x, ln_w, ln_b, wp, g, resid, *args, **kw):
            out = orig(x, ln_w, ln_b, wp, g, resid, *args, **kw)
            key = ("T2", shp(x))
            if out is None:
                try:
                    why = T.t2_eligible(x, ln_w, ln_b, wp, g, resid)
                except Exception as e:
                    why = f"<eligible raised {type(e).__name__}>"
                dec[key + (str(why),)] += 1
            else:
                srv[key] += 1
            return out
        return f

    def wrap_sdpa(orig):
        def f(q, k, v, mask, g, wo, z_in, z_out, scale, **kw):
            out = orig(q, k, v, mask, g, wo, z_in, z_out, scale, **kw)
            key = ("sdpa_tail", f"q={shp(q)}")
            if out is None:
                H = int(q.shape[1]) if len(q.shape) > 1 else -1
                DH = int(q.shape[-1])
                S = int(kw.get("rows") or q.shape[-2])
                try:
                    from tt_bio.triatt_sdpa_tail import SUPPORTED_HEADS, core_groups, plan_chunks, max_s
                    from tt_bio.tenstorrent import COMPUTE_GRID_MAIN
                    grid = tuple(COMPUTE_GRID_MAIN)
                    groups = core_groups(grid, H)
                    why = (f"H={H}({'ok' if H in SUPPORTED_HEADS else 'UNSUPPORTED'}) DH={DH} S={S}"
                           f" max_s={max_s()} groups={bool(groups)}"
                           f" chunks={plan_chunks(S, int(q.shape[0]), len(groups)) is not None if groups else 'n/a'}")
                except Exception as e:
                    why = f"<probe raised {type(e).__name__}: {e}>"
                dec[key + (why,)] += 1
            else:
                srv[key] += 1
            return out
        return f

    T.fused_in_ln = wrap_t1(T.fused_in_ln)
    if hasattr(T, "fused_tail_ln"):
        T.fused_tail_ln = wrap_t2(T.fused_tail_ln)
    TST.sdpa_tail = wrap_sdpa(TST.sdpa_tail)

    fixdir = tree / "perf" / "size512" / "fixtures"
    tgt, a3m = fixdir / f"{a.target}_{a.size}.yaml", fixdir / f"{a.target}_{a.size}.a3m"
    _c = os.environ.get("TT_VISIBLE_DEVICES", "0").replace(",", "_")
    msa_dir = tree / f".msa_xmodel_mol1_{a.size}_c{_c}"
    one_fold = B.build_fold("mol1", msa_dir, tgt, a3m, fast=a.fast, instrument=False)[0]

    print("=== cold fold (declines below are from cold+warm together) ===", flush=True)
    one_fold()
    dec.clear(); srv.clear()
    TLN.REJECTS.clear()
    print("=== warm fold: counting declines ===", flush=True)
    fold_s, meta = one_fold()
    print(f"warm fold_s={fold_s:.3f} plddt={meta.get('plddt') if isinstance(meta, dict) else None}", flush=True)

    print("\n=== SERVED (op, shape) ===", flush=True)
    for k, n in sorted(srv.items(), key=lambda kv: -kv[1]):
        print(f"  {n:5d}  {k[0]:10s} {k[1]}", flush=True)
    print("\n=== DECLINED (op, shape, reason) ===", flush=True)
    for k, n in sorted(dec.items(), key=lambda kv: -kv[1]):
        print(f"  {n:5d}  {k[0]:10s} {k[1]:28s} {k[2]}", flush=True)
    print("\n=== triatt_ln REJECTS (why, padded_shape) ===", flush=True)
    for k, n in sorted(TLN.REJECTS.items(), key=lambda kv: -kv[1]):
        print(f"  {n:5d}  {k}", flush=True)
    for name, mod in (("triatt_ln", TLN), ("triatt_sdpa_tail", TST), ("pair_ln", PLN), ("trimul_tail", T)):
        st = getattr(mod, "STATS", None)
        if st is not None:
            print(f"  STATS {name}: {list(st)}", flush=True)
    print("\n=== DECLINE_PROBE DONE ===", flush=True)


if __name__ == "__main__":
    main()
