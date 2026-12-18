#!/usr/bin/env python3
"""How much of an OpenFold3 rate-cell fold is HOST featurisation? (bxf-of3)

The rate cell folds real targets out of `spd-data`, so every fold pays
`openfold3_host_inputs` (yaml -> MSA -> features) before the chip sees anything. The page
fixture does not: it is one pre-featurised 512-aa page, which is why the two cells disagree
about what batching is worth. 12.5 s/fold on `.33` against a ~5 s device budget says several
seconds per fold are host, but says it by subtraction. This measures it directly.

No device is opened. Per target: wall, process CPU and main-thread CPU around
`openfold3_host_inputs` alone. Run it on the same host as the rate lane so the numbers compare.

    python3 perf/bxf_of3/hostsplit.py --tree $WT --data ~/spd-data --out out/hostsplit.json
"""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path

ELEVEN = ("28VJ_512 9DBP_512 9HL2_512 9LLG_512 9LV4_512 9PCQ_512 9TH6_512 9TY2_512 "
          "9W3L_512 9W89_512 9W8A_512").split()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--inputs", default=",".join(ELEVEN))
    ap.add_argument("--repeat", type=int, default=2, help="passes; pass 0 warms caches, pass 1 is read")
    ap.add_argument("--fast", action="store_true")
    a = ap.parse_args()
    sys.path.insert(0, str(a.tree))
    from tt_bio.main import _resolve_sampling_steps
    from tt_bio.worker import openfold3_host_inputs, _ensure_local_artifacts

    names = [n for n in a.inputs.split(",") if n]
    # The cfg the rate lane folds with, so this times the serving path's own featurisation.
    cfg = dict(model="openfold3", fast=a.fast, output_format="cif", recycling_steps=None,
               sampling_steps=_resolve_sampling_steps(None, "openfold3"), diffusion_samples=1,
               seed=101, trace=False, msa_dir=str(a.data / "msa"), msa_cache_only=True,
               struct_dir=None, use_msa_server=True, msa_db_path=None, use_envdb=False,
               msa_endpoint=None, single_sequence=False,
               msa_server_url="https://api.colabfold.com", msa_pairing_strategy="greedy",
               msa_server_username=None, msa_server_password=None, api_key_value=None,
               max_msa_seqs=8192, write_pae=False, write_pde=False, write_embeddings=False,
               method=None)
    _ensure_local_artifacts(cfg)
    rec = {"tree": str(a.tree), "host": os.uname().nodename, "fast": a.fast,
           "inputs": names, "passes": []}
    for p in range(a.repeat):
        rows = []
        for n in names:
            path = a.data / "inputs" / f"{n}.yaml"
            c0, m0, w0 = time.process_time(), time.thread_time(), time.perf_counter()
            try:
                openfold3_host_inputs(path, dict(cfg))
                err = None
            except Exception as exc:                      # a target that cannot featurise is data, not a crash
                err = f"{type(exc).__name__}: {exc}"[:200]
            row = {"input": n, "wall_s": round(time.perf_counter() - w0, 3),
                   "proc_cpu_s": round(time.process_time() - c0, 3),
                   "main_cpu_s": round(time.thread_time() - m0, 3)}
            if err:
                row["error"] = err
            rows.append(row)
            print(f"[hostsplit] p{p} {n} wall {row['wall_s']} proc_cpu {row['proc_cpu_s']} "
                  f"main_cpu {row['main_cpu_s']}{' ERR ' + err if err else ''}", flush=True)
        ok = [r for r in rows if "error" not in r]
        med = sorted(r["wall_s"] for r in ok)[len(ok) // 2] if ok else None
        rec["passes"].append({"pass": p, "folds": rows, "median_wall_s": med,
                              "mean_wall_s": round(sum(r["wall_s"] for r in ok) / len(ok), 3) if ok else None,
                              "loadavg": round(os.getloadavg()[0], 2)})
        print(f"[hostsplit] pass {p} median {med} mean "
              f"{rec['passes'][-1]['mean_wall_s']} s/target, load {rec['passes'][-1]['loadavg']}", flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rec, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
