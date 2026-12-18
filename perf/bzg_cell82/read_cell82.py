#!/usr/bin/env python3
"""Summarise bzg-cell82 Phase 1 (ABBA) or Phase 2 (8-chip concurrent) runs and check sp1000 digest parity."""
import json
import pathlib
import re
import statistics
import sys

SP1000_DIGESTS = [
    "028575bd665a4fcf", "028575bd665a4fcf",
    "4d9888d76646743c", "4d9888d76646743c",
    "6403b865ae0a38a1", "6403b865ae0a38a1",
    "662c32a9298c336b", "662c32a9298c336b",
    "805f260cd3d2f2bb", "805f260cd3d2f2bb",
    "bcb0ef05fa2ef5f5", "bcb0ef05fa2ef5f5",
    "d88285b417a91566", "d88285b417a91566",
    "ee8e0d3d7192dad2", "ee8e0d3d7192dad2",
]
N0_DIGESTS = [
    "4581f739071133df", "4581f739071133df",
    "53dffacf335a4b52", "53dffacf335a4b52",
    "5edded871eb73a06", "5edded871eb73a06",
    "9446e60a6ca261fb", "9446e60a6ca261fb",
    "94bdbbc67a776601", "94bdbbc67a776601",
    "975f084580b24dea", "975f084580b24dea",
    "a3e435023f3ea6b2", "a3e435023f3ea6b2",
    "b66acba7435d8b18", "b66acba7435d8b18",
]


def read_tdp(json_path: pathlib.Path) -> str:
    tf = json_path.with_suffix(".tdp")
    if not tf.exists():
        return "?"
    lines = [ln.strip() for ln in tf.read_text().splitlines() if ln.strip()]
    vals = []
    for ln in lines:
        m = re.search(r"tdp_limit (\d+) W", ln)
        if m:
            vals.append(m.group(1))
    return "/".join(vals) if vals else "?"


def read_abba(d: pathlib.Path) -> int:
    legs = {}
    digest_mismatch = False
    for f in sorted(d.glob("c*-*/out/*.json")):
        m = re.fullmatch(r"(pr82|base)_w(\d+)_c(\d+)_p(\d+)", f.stem)
        if not m:
            continue
        s = json.loads(f.read_text()).get("summary")
        if not s:
            print(f"{f.stem}: no summary (leg failed)")
            continue
        digs = s.get("steady_digest_sample", [])
        expected = SP1000_DIGESTS if m[1] == "pr82" else N0_DIGESTS
        dig_ok = (digs == expected) and s.get("all_digests_identical", False)
        if m[1] == "pr82" and not dig_ok:
            digest_mismatch = True
        legs[f.stem] = dict(
            arm=m[1], w=int(m[2]), chip=int(m[3]), p=int(m[4]),
            spf=s["block_median_s_per_fold"], clk=s["aiclk_median_of_blocks"],
            art=s["n_clock_artifacts"], n=s["n_blocks"], cv=s["cv_pct"],
            same=s["all_digests_identical"], dig_ok=dig_ok,
            dig0=digs[0] if digs else "-", tdp=read_tdp(f),
        )

    print("leg                    s/fold   AICLK  blocks  CV%   art  tdp(W)   dig_ok  dig0")
    for k, v in sorted(legs.items(), key=lambda kv: (kv[1]["chip"], kv[1]["p"], kv[1]["arm"])):
        print(f"{k:22s} {v['spf']:.4f}  {str(v['clk']):>6s}  {v['n']:6d}  {v['cv']:4.2f}  {v['art']:3d}  {v['tdp']:7s}  {str(v['dig_ok']):6s}  {v['dig0']}")

    pr = [v for v in legs.values() if v["arm"] == "pr82"]
    ba = [v for v in legs.values() if v["arm"] == "base"]
    deltas = []
    for v in pr:
        b = legs.get(f"base_w{v['w']}_c{v['chip']}_p{v['p']}")
        if b:
            deltas.append(v["spf"] - b["spf"])
    chips = sorted({v["chip"] for v in pr})
    print(f"\nABBA w16 on chips {chips}: {len(pr)} pr82 legs, {len(ba)} base legs, {len(deltas)} pairs")
    if pr:
        print(f"  pr82 median {statistics.median(v['spf'] for v in pr):.4f} s/fold "
              f"@ AICLK {statistics.median(v['clk'] for v in pr):.0f} MHz "
              f"(range {min(v['spf'] for v in pr):.4f} .. {max(v['spf'] for v in pr):.4f})")
    if ba:
        print(f"  base median {statistics.median(v['spf'] for v in ba):.4f} s/fold "
              f"@ AICLK {statistics.median(v['clk'] for v in ba):.0f} MHz "
              f"(range {min(v['spf'] for v in ba):.4f} .. {max(v['spf'] for v in ba):.4f})")
    if deltas:
        n_neg = sum(1 for x in deltas if x < 0)
        print(f"  paired delta median {statistics.median(deltas):+.4f} s/fold "
              f"({n_neg}/{len(deltas)} negative, range {min(deltas):+.4f} .. {max(deltas):+.4f})")
    if digest_mismatch:
        print("DIGEST_MISMATCH: one or more pr82 legs differed from DITSTEPPREC sp1000 digests!")
        return 5
    return 0


def read_conc8(d: pathlib.Path) -> int:
    legs = {}
    digest_mismatch = False
    for f in sorted(d.glob("c*-pr82/out/conc8_w16_c*.json")):
        m = re.fullmatch(r"conc8_w16_c(\d+)", f.stem)
        if not m:
            continue
        s = json.loads(f.read_text()).get("summary")
        if not s:
            print(f"{f.stem}: no summary (leg failed)")
            continue
        digs = s.get("steady_digest_sample", [])
        dig_ok = (digs == SP1000_DIGESTS) and s.get("all_digests_identical", False)
        if not dig_ok:
            digest_mismatch = True
        legs[int(m[1])] = dict(
            chip=int(m[1]), spf=s["block_median_s_per_fold"],
            mean_spf=s["mean_s_per_fold"], clk=s["aiclk_median_of_blocks"],
            art=s["n_clock_artifacts"], n=s["n_blocks"], folds=s["n_folds"],
            cv=s["cv_pct"], dig_ok=dig_ok, dig0=digs[0] if digs else "-",
            tdp=read_tdp(f),
        )

    print("chip  s/fold(med)  s/fold(mean)   AICLK  blocks  folds  CV%   art  tdp(W)   dig_ok  dig0")
    for c, v in sorted(legs.items()):
        print(f"{c:4d}  {v['spf']:11.4f}  {v['mean_spf']:12.4f}  {str(v['clk']):>6s}  "
              f"{v['n']:6d}  {v['folds']:5d}  {v['cv']:4.2f}  {v['art']:3d}  {v['tdp']:7s}  {str(v['dig_ok']):6s}  {v['dig0']}")

    if legs:
        med_spf = statistics.median(v["spf"] for v in legs.values())
        mean_of_med = statistics.mean(v["spf"] for v in legs.values())
        med_clk = statistics.median(v["clk"] for v in legs.values())
        print(f"\nCONC8 w16 ({len(legs)} chips): median {med_spf:.4f} s/fold/chip "
              f"(mean {mean_of_med:.4f}) @ AICLK {med_clk:.0f} MHz "
              f"(range {min(v['spf'] for v in legs.values()):.4f} .. {max(v['spf'] for v in legs.values()):.4f})")
    if digest_mismatch:
        print("DIGEST_MISMATCH: one or more conc8 legs differed from DITSTEPPREC sp1000 digests!")
        return 5
    return 0


def main() -> int:
    mode, path = sys.argv[1], pathlib.Path(sys.argv[2])
    return read_abba(path) if mode == "abba" else read_conc8(path)


if __name__ == "__main__":
    sys.exit(main())
