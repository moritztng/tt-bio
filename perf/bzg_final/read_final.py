#!/usr/bin/env python3
"""Summarise and verify bzg-final runs:
  read_final.py digest <digest_dir>           # 11-set + cropped-512 + B=8 real-MSA bit-exactness
  read_final.py abba   <abba_dir>             # width-16 160 W paired ABBA vs main + digest gate
  read_final.py conc   <conc_dir> [abba_dir]  # concurrent server cell + FAIRMPS ratios vs 8x GPUs
"""
from __future__ import annotations

import glob
import hashlib
import json
import math
import pathlib
import re
import statistics
import sys

# FAIRMPS constants (state/bzg/fair_glx.py)
GPUS = {"GH200": 1.137, "A100": 2.08, "B200": 0.830}
GPU_PACK = {"GH200": 0.8915, "A100": 0.934, "B200": 0.7768}
N_GPU = 8
N_CHIP = 32

SET11 = ["28VJ", "9DBP", "9HL2", "9LLG", "9LV4", "9PCQ", "9TH6", "9TY2", "9W3L", "9W89", "9W8A"]
SET512 = [f"{x}_512" for x in SET11]
EXPECTED_22 = set(SET11 + SET512)


def _cif_digests(struct_dir: pathlib.Path) -> dict[str, str]:
    if not struct_dir.is_dir():
        return {}
    out = {}
    for p in sorted(struct_dir.glob("*.cif")):
        out[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()[:16]
    return out


def _read_tdp(json_path: pathlib.Path) -> tuple[str, bool]:
    tf = json_path.with_suffix(".tdp")
    if not tf.exists():
        return "?", False
    vals = []
    for ln in tf.read_text().splitlines():
        m = re.search(r"tdp_limit (\d+)", ln)
        if m:
            vals.append(m.group(1))
    ok = len(vals) >= 2 and all(v == "160" for v in vals)
    return ("/".join(vals) if vals else "?"), ok


def _fph(s_per_fold: float, units: int, scaling: float = 1.0) -> float:
    return 3600.0 / s_per_fold * units * scaling


def _fair_ratios(tt_s: float, scaling: float = 1.0) -> dict[str, float]:
    mine = _fph(tt_s, N_CHIP, scaling)
    return {
        g: mine / _fph(gs * GPU_PACK[g], N_GPU)
        for g, gs in GPUS.items()
    }


def _t_crit_95(df: int) -> float:
    table = {
        1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
        8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160,
        14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093,
    }
    return table.get(df, 1.96)


def cmd_digest(d: pathlib.Path) -> int:
    def load(arm: str) -> dict[tuple[str, int], dict]:
        out: dict[tuple[str, int], dict] = {}
        for p in sorted(d.glob(f"{arm}/c*/bench.jsonl")):
            for line in p.read_text().splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                if r.get("ev") != "rep":
                    continue
                key = (r["input"], int(r["seed"]))
                sdir = pathlib.Path(r["struct_dir"]) if r.get("struct_dir") else p.parent / f"s_{r['input']}_s{r['seed']}"
                m = r.get("metrics") or {}
                out[key] = {
                    "sha256": r.get("digest") or r.get("sha256"),
                    "tokens": r.get("tokens"),
                    "chip": r.get("chip"),
                    "finite": r.get("finite"),
                    "plddt": m.get("plddt", r.get("plddt")),
                    "iptm": m.get("iptm", r.get("iptm")),
                    "cifs": _cif_digests(sdir),
                }
        return out

    fin = load("final")
    mn = load("main")
    keys = sorted(set(fin) | set(mn))
    seen_inputs = {k[0] for k in keys}
    missing = sorted(EXPECTED_22 - seen_inputs)

    eq_11, n_11 = 0, 0
    eq_512, n_512 = 0, 0
    cif_eq, cif_tot = 0, 0
    failures = []

    print(f"{'input':12s} {'seed':>4s} {'tok':>4s} {'chip':>5s} {'coords_final':16s} {'coords_main':16s} {'cifs':>6s} {'status'}")
    for k in keys:
        a, b = fin.get(k), mn.get(k)
        coords_ok = (
            a is not None and b is not None
            and a["sha256"] is not None
            and a["sha256"] == b["sha256"]
            and a["finite"] is True and b["finite"] is True
        )
        cifs_a = a["cifs"] if a else {}
        cifs_b = b["cifs"] if b else {}
        cifs_ok = bool(cifs_a) and (cifs_a == cifs_b)
        same = coords_ok and cifs_ok
        if k[0] in SET11:
            n_11 += 1
            if same:
                eq_11 += 1
        elif k[0] in SET512:
            n_512 += 1
            if same:
                eq_512 += 1
        cif_tot += 1
        if cifs_ok:
            cif_eq += 1
        if not same:
            failures.append((k, coords_ok, cifs_ok, a, b))
        c_str = f"{len(cifs_a)}/{len(cifs_b)}"
        status = "EQ" if same else f"DIFF(coords={coords_ok},cifs={cifs_ok})"
        print(
            f"{k[0]:12s} {k[1]:4d} {str(a['tokens'] if a else '-'):>4s} "
            f"{str(a['chip'] if a else '-')}/{str(b['chip'] if b else '-'):<3s} "
            f"{str(a['sha256'] if a else '-'):16s} {str(b['sha256'] if b else '-'):16s} "
            f"{c_str:>6s} {status}"
        )

    # Optional B=8 real-MSA check
    b8_ok = True
    b8_files = sorted(d.glob("b8_*/summary.json"))
    if b8_files:
        print("\nB=8 real-MSA checks:")
        for bf in b8_files:
            br = json.loads(bf.read_text())
            ok = bool(br.get("bit_exact"))
            b8_ok = b8_ok and ok
            print(f"  {bf.parent.name}: bit_exact={ok} target={br.get('target')} width={br.get('width')} "
                  f"final_dg={br.get('final_cifs', ['-'])[0]} main_dg={br.get('main_cifs', ['-'])[0]} "
                  f"addcmul_at={br.get('addcmul_at_stats')} mm_gres={br.get('mm_gres_stats')}")

    print(f"\nSUMMARY 11-set:      {eq_11}/{n_11} bit-identical (coords + mmCIF)")
    print(f"SUMMARY cropped-512: {eq_512}/{n_512} bit-identical (coords + mmCIF)")
    print(f"SUMMARY CIF files:   {cif_eq}/{cif_tot} byte-identical")
    if missing:
        print(f"MISSING inputs: {missing}")
    all_ok = (eq_11 == 11 and eq_512 == 11 and not missing and not failures and b8_ok)
    print(f"DIGEST_VERDICT: {'PASS' if all_ok else 'FAIL'}")
    return 0 if all_ok else 5


def cmd_abba(d: pathlib.Path) -> int:
    legs: dict[str, dict] = {}
    for f in sorted(d.glob("c*-*/out/*.json")):
        m = re.fullmatch(r"(final|main)_w(\d+)_c(\d+)_p(\d+)", f.stem)
        if not m:
            continue
        raw = json.loads(f.read_text())
        s = raw.get("summary")
        if not s:
            print(f"{f.stem}: no summary (leg failed)")
            continue
        tdp_s, tdp_ok = _read_tdp(f)
        digs = s.get("steady_digest_sample", [])
        legs[f.stem] = dict(
            arm=m[1], w=int(m[2]), chip=int(m[3]), p=int(m[4]),
            spf=s["block_median_s_per_fold"], mean_spf=s["mean_s_per_fold"],
            clk=s["aiclk_median_of_blocks"], art=s["n_clock_artifacts"],
            n=s["n_blocks"], folds=s["n_folds"], cv=s["cv_pct"],
            same=s["all_digests_identical"], digs=digs,
            dig0=digs[0] if digs else "-", tdp=tdp_s, tdp_ok=tdp_ok,
            host_mode=raw.get("host_mode", "thread"),
            load_max=s.get("loadavg_max"),
        )

    fin = [v for v in legs.values() if v["arm"] == "final"]
    mn = [v for v in legs.values() if v["arm"] == "main"]
    main_dig_sets = {tuple(v["digs"]) for v in mn}
    fin_dig_sets = {tuple(v["digs"]) for v in fin}
    expected_dig = next(iter(main_dig_sets)) if len(main_dig_sets) == 1 else None

    print("leg                     s/fold(med)  s/fold(mean)  AICLK  blk  CV%  art  tdp(W)   mode     stable  eq_main  dig0")
    any_bad = False
    for k, v in sorted(legs.items(), key=lambda kv: (kv[1]["chip"], kv[1]["p"], kv[1]["arm"])):
        eq_main = (expected_dig is not None and tuple(v["digs"]) == expected_dig)
        if not (v["same"] and eq_main and v["art"] == 0 and v["tdp_ok"]):
            any_bad = True
        print(
            f"{k:23s} {v['spf']:11.4f}  {v['mean_spf']:12.4f}  {str(v['clk']):>6s}  "
            f"{v['n']:3d}  {v['cv']:4.2f}  {v['art']:3d}  {v['tdp']:7s}  {v['host_mode']:7s}  "
            f"{str(v['same']):6s}  {str(eq_main):7s}  {v['dig0']}"
        )

    deltas = []
    mean_deltas = []
    clk_norm_deltas = []
    chips = sorted({v["chip"] for v in fin})
    for v in sorted(fin, key=lambda x: (x["chip"], x["p"])):
        b = legs.get(f"main_w{v['w']}_c{v['chip']}_p{v['p']}")
        if b:
            deltas.append(v["spf"] - b["spf"])
            mean_deltas.append(v["mean_spf"] - b["mean_spf"])
            if v["clk"] and b["clk"]:
                # Normalize both to 1335 MHz (e=0.86 clock elasticity)
                f_n = v["spf"] * (v["clk"] / 1335.0) ** 0.86
                b_n = b["spf"] * (b["clk"] / 1335.0) ** 0.86
                clk_norm_deltas.append(f_n - b_n)

    print(f"\nABBA w16 on chips {chips}: {len(fin)} final legs, {len(mn)} main legs, {len(deltas)} pairs")
    if fin:
        f_med = statistics.median(v["spf"] for v in fin)
        f_clk = statistics.median(v["clk"] for v in fin)
        r = _fair_ratios(f_med)
        print(f"  final median {f_med:.4f} s/fold @ AICLK {f_clk:.1f} MHz "
              f"(mean {statistics.mean(v['spf'] for v in fin):.4f}, range {min(v['spf'] for v in fin):.4f} .. {max(v['spf'] for v in fin):.4f})")
        print(f"  final FAIRMPS (32-chip linear): {_fph(f_med, 32):,.0f} f/h = "
              f"{r['GH200']:.2f}x vs 8x GH200, {r['A100']:.2f}x vs 8x A100, {r['B200']:.2f}x vs 8x B200")
    if mn:
        m_med = statistics.median(v["spf"] for v in mn)
        m_clk = statistics.median(v["clk"] for v in mn)
        print(f"  main  median {m_med:.4f} s/fold @ AICLK {m_clk:.1f} MHz "
              f"(mean {statistics.mean(v['spf'] for v in mn):.4f}, range {min(v['spf'] for v in mn):.4f} .. {max(v['spf'] for v in mn):.4f})")
    if deltas:
        n_neg = sum(1 for x in deltas if x < 0)
        d_med = statistics.median(deltas)
        d_mean = statistics.mean(deltas)
        if len(deltas) > 1:
            sd = statistics.stdev(deltas)
            se = sd / math.sqrt(len(deltas))
            tc = _t_crit_95(len(deltas) - 1)
            ci = f"[{d_mean - tc * se:+.4f}, {d_mean + tc * se:+.4f}]"
            tstat = d_mean / se if se else 0.0
        else:
            ci, tstat = "[n/a]", 0.0
        print(f"  paired delta median {d_med:+.4f} s/fold, mean {d_mean:+.4f} 95% CI {ci} (t={tstat:.2f}, {n_neg}/{len(deltas)} neg, range {min(deltas):+.4f} .. {max(deltas):+.4f})")
        print(f"  paired mean-of-means delta {statistics.mean(mean_deltas):+.4f} s/fold")
        if clk_norm_deltas:
            print(f"  clock-norm (1335 MHz, e=0.86) median {statistics.median(clk_norm_deltas):+.4f}, mean {statistics.mean(clk_norm_deltas):+.4f} s/fold")

    dig_ok = (len(main_dig_sets) == 1 and fin_dig_sets == main_dig_sets)
    print(f"\nDIGEST_CHECK: main_unique={len(main_dig_sets)} final_unique={len(fin_dig_sets)} exact_match={dig_ok}")
    if not dig_ok:
        print("DIGEST_MISMATCH: final and main digests differ!")
        return 5
    if any_bad:
        print("QUALITY_GATE_FAIL: clock artifact, non-160W TDP, or unstable digest detected")
        return 6
    return 0


def cmd_conc(d: pathlib.Path, abba_dir: pathlib.Path | None) -> int:
    expected_dig = None
    if abba_dir is not None and abba_dir.is_dir():
        ms = set()
        for f in sorted(abba_dir.glob("c*-main/out/main_*.json")):
            s = json.loads(f.read_text()).get("summary")
            if s:
                ms.add(tuple(s.get("steady_digest_sample", [])))
        if len(ms) == 1:
            expected_dig = next(iter(ms))

    legs: dict[int, dict] = {}
    for f in sorted(d.glob("c*-final/out/conc*_w*_c*.json")):
        m = re.fullmatch(r"conc\d*_w(\d+)_c(\d+)", f.stem)
        if not m:
            continue
        raw = json.loads(f.read_text())
        s = raw.get("summary")
        if not s:
            print(f"{f.stem}: no summary (leg failed)")
            continue
        tdp_s, tdp_ok = _read_tdp(f)
        digs = s.get("steady_digest_sample", [])
        legs[int(m[2])] = dict(
            chip=int(m[2]), w=int(m[1]),
            spf=s["block_median_s_per_fold"], mean_spf=s["mean_s_per_fold"],
            clk=s["aiclk_median_of_blocks"], art=s["n_clock_artifacts"],
            n=s["n_blocks"], folds=s["n_folds"], cv=s["cv_pct"],
            same=s["all_digests_identical"], digs=digs,
            dig0=digs[0] if digs else "-", tdp=tdp_s, tdp_ok=tdp_ok,
            host_mode=raw.get("host_mode", "thread"),
            load_min=s.get("loadavg_min"), load_max=s.get("loadavg_max"),
        )

    dig_sets = {tuple(v["digs"]) for v in legs.values()}
    if expected_dig is None and len(dig_sets) == 1:
        expected_dig = next(iter(dig_sets))

    print("chip  s/fold(med)  s/fold(mean)   AICLK  blk  folds  CV%  art  tdp(W)   mode     load      dig_ok  dig0")
    any_bad = False
    for c, v in sorted(legs.items()):
        dig_ok = v["same"] and (expected_dig is not None and tuple(v["digs"]) == expected_dig)
        if not (dig_ok and v["art"] == 0 and v["tdp_ok"]):
            any_bad = True
        print(
            f"{c:4d}  {v['spf']:11.4f}  {v['mean_spf']:12.4f}  {str(v['clk']):>6s}  "
            f"{v['n']:3d}  {v['folds']:5d}  {v['cv']:4.2f}  {v['art']:3d}  {v['tdp']:7s}  "
            f"{v['host_mode']:7s}  {v['load_min']}-{v['load_max']:<5}  {str(dig_ok):6s}  {v['dig0']}"
        )

    if legs:
        med_spf = statistics.median(v["spf"] for v in legs.values())
        mean_spf = statistics.mean(v["spf"] for v in legs.values())
        mean_of_means = statistics.mean(v["mean_spf"] for v in legs.values())
        med_clk = statistics.median(v["clk"] for v in legs.values())
        r1 = _fair_ratios(med_spf, 1.0)
        r991 = _fair_ratios(med_spf, 0.991)
        print(
            f"\nCONC w16 ({len(legs)} chips): median {med_spf:.4f} s/fold/chip "
            f"(mean-of-med {mean_spf:.4f}, mean-of-mean {mean_of_means:.4f}) "
            f"@ AICLK {med_clk:.1f} MHz @ 160 W "
            f"(range {min(v['spf'] for v in legs.values()):.4f} .. {max(v['spf'] for v in legs.values()):.4f})"
        )
        print(f"  FAIRMPS linear (scaling=1.000): {_fph(med_spf, 32, 1.0):,.0f} f/h -> "
              f"{r1['GH200']:.2f}x vs 8x GH200, {r1['A100']:.2f}x vs 8x A100, {r1['B200']:.2f}x vs 8x B200")
        print(f"  FAIRMPS scaled (scaling=0.991): {_fph(med_spf, 32, 0.991):,.0f} f/h -> "
              f"{r991['GH200']:.2f}x vs 8x GH200, {r991['A100']:.2f}x vs 8x A100, {r991['B200']:.2f}x vs 8x B200")
        print(f"  Gate (<= 3.119 s/fold/chip for >= 1.30x vs 8x GH200): {'PASS' if med_spf <= 3.119 else 'FAIL'} (margin {3.119 - med_spf:+.4f} s)")
    if any_bad:
        print("CONC_GATE_FAIL: digest mismatch, clock artifact, or non-160W TDP")
        return 5
    return 0


def main() -> int:
    mode = sys.argv[1]
    path = pathlib.Path(sys.argv[2])
    if mode == "digest":
        return cmd_digest(path)
    if mode == "abba":
        return cmd_abba(path)
    if mode == "conc":
        abba_dir = pathlib.Path(sys.argv[3]) if len(sys.argv) > 3 else None
        return cmd_conc(path, abba_dir)
    raise SystemExit(f"unknown mode: {mode}")


if __name__ == "__main__":
    sys.exit(main())
