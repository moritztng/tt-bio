"""Default-path smoke after promotion: cdk2x2_512 normal, no lever overrides, AICLK during the fold.

Checks: opm_fused and atom_dit_fuse are in the model's lever set and fire, the fold is finite, and the
CA deviation against the pre-promotion default (the same set minus the two levers) is under the bar.
"""
import hashlib, sys, threading, time
from pathlib import Path
import numpy as np

WT = Path("/home/ttuser/.coworker/wt/bzx-atom-fuse")
sys.path.insert(0, str(WT))
sys.path.insert(0, str(WT / "scripts" / "gpu_vs_tt"))
sys.path.insert(0, str(WT / "perf" / "bzx_atom_fuse"))

import tt_bio.tenstorrent as T
import tt_baseline as B
from tt_bio import opm_fused as OF, atom_dit_fuse as ADF
from tt_bio.main import _resolve_sampling_steps, _resolve_recycling_steps
from fold_parity import ca_coords, kabsch_rmsd

clk = []
def sample_clock(stop):
    node = Path("/sys/class/tenstorrent/tenstorrent!2/tt_aiclk")
    while not stop.is_set():
        try:
            clk.append(int(node.read_text().split()[0]))
        except Exception:
            pass
        stop.wait(1)

def main():
    B.SAMPLING_STEPS = _resolve_sampling_steps(None, "boltz2")
    B.RECYCLING_STEPS = _resolve_recycling_steps(None, "boltz2")
    snap = list(sys.path)
    sys.path.insert(0, str(WT / "perf" / "other512"))
    from fold_ab_multi import patch_boltz2_cfg
    sys.path[:] = snap
    patch_boltz2_cfg(diffusion_trace=True)
    fx = WT / "perf" / "size512" / "fixtures"
    one_fold, meta, state = B.build_fold("boltz2", WT / ".msa_xmodel_boltz2_512", fx / "cdk2x2_512.yaml",
                                         fx / "cdk2x2_512.a3m", fast=False, trace=True)[:3]
    struct_dir = Path(meta["struct_dir"])
    holders = [o for o in [state.model, *vars(state.model).values()]
               if isinstance(getattr(o, "_levers", None), frozenset)]
    default = {id(o): o._levers for o in holders}
    print("in default set:", {n: all(n in o._levers for o in holders) for n in ("opm_fused", "atom_dit_fuse", "atom_sdpa_frame")}, flush=True)

    calls = {"adf": 0}
    orig = ADF.adaln_qkvg
    def wrap(*a, **kw):
        calls["adf"] += 1
        return orig(*a, **kw)
    ADF.adaln_qkvg = wrap

    def arm(name, drop):
        for o in holders:
            o._levers = default[id(o)] - frozenset(drop)
        OF.STATS[:] = [0, 0]
        calls["adf"] = 0
        clk.clear()
        stop = threading.Event()
        th = threading.Thread(target=sample_clock, args=(stop,), daemon=True)
        th.start()
        s, m = one_fold()
        stop.set(); th.join()
        cif = sorted(struct_dir.glob("*.cif"))[0]
        data = cif.read_bytes()
        dst = WT / "perf" / "bzx_atom_fuse" / "out" / f"default_smoke_{name}.cif"
        dst.write_bytes(data)
        pl = float(m.get("complex_plddt", m.get("plddt")))
        print(f"[{name:8s}] {s:.3f}s plddt={pl:.5f} finite={np.isfinite(pl)} sha={hashlib.sha256(data).hexdigest()[:16]} "
              f"opm={list(OF.STATS)} adf={calls['adf']} aiclk={min(clk) if clk else None}..{max(clk) if clk else None} n={len(clk)}", flush=True)
        return ca_coords(dst)

    arm("warm", ())
    on = arm("default", ())
    off = arm("pre", ("opm_fused", "atom_dit_fuse"))
    print(f"CA default vs pre-promotion: {kabsch_rmsd(on, off):.4f} A (bar 0.60)", flush=True)

if __name__ == "__main__":
    main()
