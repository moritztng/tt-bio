#!/usr/bin/env python3
"""Print linburn.py results: each arm against the mean of its two neighbouring base burns.

    python perf/bzg_dit_power/show.py out/lb_c28.json [...]
Columns: ms, ms_at_1350 (cycles), mJ/call, W, AICLK, A, mV, each arm's delta vs its neighbouring base in %, bit-exact,
and the fold value of the ms delta at the site's calls/step (x 200 steps / 8 folds).
"""
import json
import sys


def main():
    for path in sys.argv[1:]:
        r = json.load(open(path))
        print(f"== {path} chip {r['chip']} grid {r['grid']}")
        for site, c in r["sites"].items():
            arms = c["arms"]
            keys = list(arms)
            print(f"-- {site} K={c['K']} N={c['N']} form={c['form']} calls/step={c['per_step']}")
            b0 = arms.get("base#0", {})
            print(f"   {'base#0':24s} ms {b0.get('ms', 0):.4f} @1350 {b0.get('ms_at_1350', 0):.4f} "
                  f"mJ {b0.get('mJ_call', 0):6.2f} W {b0.get('W_mean', 0):5.1f} clk {b0.get('aiclk_mean', 0):6.0f} "
                  f"A {b0.get('I_mean', 0):5.1f} mV {b0.get('V_mean', 0):5.0f}")
            for i, k in enumerate(keys):
                if k.startswith("base#"):
                    continue
                a = arms[k]
                if "error" in a:
                    print(f"   {k:24s} ERROR {a['error'][:70]}")
                    continue
                nb = [arms[x] for x in (keys[i - 1], keys[i + 1] if i + 1 < len(keys) else keys[i - 1])
                      if x.startswith("base#") and "mJ_call" in arms[x]]
                if not nb or "mJ_call" not in a:
                    print(f"   {k:24s} ms {a['ms']:.4f} (no sampler rows)")
                    continue
                avg = lambda f: sum(b[f] for b in nb) / len(nb)  # noqa: E731
                d = lambda f: 100 * (a[f] / avg(f) - 1)  # noqa: E731
                fold = (a["ms"] - avg("ms")) * c["per_step"] * 200 / 8 / 1e3
                print(f"   {k:24s} ms {a['ms']:.4f} ({d('ms'):+5.1f}%) @1350 {a['ms_at_1350']:.4f} ({d('ms_at_1350'):+5.1f}%) "
                      f"mJ {a['mJ_call']:6.2f} ({d('mJ_call'):+5.1f}%) W {a['W_mean']:5.1f} clk {a['aiclk_mean']:6.0f} "
                      f"A {a['I_mean']:5.1f} mV {a['V_mean']:5.0f} exact {a.get('bitexact')} fold {fold:+.4f}s")


if __name__ == "__main__":
    main()
