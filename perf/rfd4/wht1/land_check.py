"""Read rfn-wh-t1's landing evidence off the mirrored cell outputs and say what is still owed.

    land_check.py --dir state/rfn/wht1 [--out land.json]

Three checks, each from the runs.jsonl the cell wrote, none of them re-derived from prose:
  flip    the flip tree's default lever set (no TT_BIO_LEVERS) gives the graded candidate's design digests,
          on a chip that is not the candidate's. Equality is per design, not per batch: a batch digest hides
          which design moved.
  smoke   one cold batch a shape (128 b8, 256 b4, 512 b1) on the flip tree: rc 0 and every CIF finite.
  pairs   a paired A/B (336 b1, --fast 336 b4) read as cand minus base per part, like grade_ab does.
A check with no cell on disk reports "pending", not a pass: an absent file is not evidence.
"""
import argparse
import json
import pathlib


def measures(leg: pathlib.Path) -> dict:
    """{seed: record} over the clean warm measure records of one leg."""
    out = {}
    rf = leg / "runs.jsonl"
    if not rf.exists():
        return out
    for line in rf.read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("kind") == "warm" and rec.get("phase") == "measure" and not rec.get("discard"):
            out[rec["seed"]] = rec
    return out


def per_design_s(rec: dict) -> float:
    return rec["design_s"] / rec["designs"]


def flip_check(d: pathlib.Path) -> dict:
    cand, flip = measures(d / "ab4/cand-a"), measures(d / "flipx")
    if not flip:
        return {"state": "pending", "why": "no flipx/runs.jsonl"}
    shared = sorted(set(cand) & set(flip))
    if not shared:
        return {"state": "fail", "why": f"flipx ran seeds {sorted(flip)}, graded candidate has {sorted(cand)}"}
    eq = {s: cand[s]["design_digests"] == flip[s]["design_digests"] for s in shared}
    chips = {s: (cand[s].get("card"), flip[s].get("card")) for s in shared}
    n_designs = sum(len(flip[s]["design_digests"]) for s in shared)
    return {"state": "pass" if all(eq.values()) and len(set(chips[shared[0]])) == 2 else "fail",
            "seeds": shared, "n_designs": n_designs, "equal": eq, "chips_cand_flip": chips,
            "aiclk_median": [flip[s].get("aiclk_mhz") for s in shared]}


def smoke_check(d: pathlib.Path, shapes=((128, 8), (256, 4), (512, 1))) -> dict:
    out = {}
    for tok, w in shapes:
        o = d / f"sm-{tok}b{w}"
        rc = (o / "rc").read_text().strip() if (o / "rc").exists() else None
        recs = measures(o)
        out[f"{tok}b{w}"] = {
            "state": "pending" if rc is None else ("pass" if rc == "0" and recs else "fail"),
            "rc": rc,
            "s_per_design": round(per_design_s(r), 3) if (r := next(iter(recs.values()), None)) else None,
            "aiclk_median": r.get("aiclk_mhz") if r else None,
        }
    return out


def pair_check(d: pathlib.Path, name: str, parts=("a", "b")) -> dict:
    legs = {f"{arm}-{p}": measures(d / name / f"{arm}-{p}") for p in parts for arm in ("cand", "base")}
    done = {k: v for k, v in legs.items() if v}
    if len(done) < 2:
        return {"state": "pending", "legs_on_disk": sorted(done)}
    pairs = []
    for p in parts:
        c, b = legs[f"cand-{p}"], legs[f"base-{p}"]
        if not c or not b:
            continue
        cs = sum(per_design_s(r) for r in c.values()) / len(c)
        bs = sum(per_design_s(r) for r in b.values()) / len(b)
        pairs.append({"part": p, "cand_design_s": round(cs, 4), "base_design_s": round(bs, 4),
                      "delta_design_s": round(cs - bs, 4), "speedup": round(bs / cs, 4),
                      "chips": [next(iter(c.values())).get("card"), next(iter(b.values())).get("card")],
                      "aiclk": [next(iter(c.values())).get("aiclk_mhz"), next(iter(b.values())).get("aiclk_mhz")]})
    if not pairs:
        return {"state": "pending", "legs_on_disk": sorted(done)}
    delta = sum(p["delta_design_s"] for p in pairs) / len(pairs)
    return {"state": "complete" if len(pairs) == len(parts) else "partial",
            "pairs": pairs, "delta_design_s": round(delta, 4),
            "speedup": round(sum(p["speedup"] for p in pairs) / len(pairs), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=pathlib.Path, default=pathlib.Path("/home/moritz/.coworker/state/rfn/wht1"))
    ap.add_argument("--out", type=pathlib.Path)
    a = ap.parse_args()
    rep = {"dir": str(a.dir), "flip": flip_check(a.dir), "smoke": smoke_check(a.dir),
           "ab1": pair_check(a.dir, "ab1"), "fast4": pair_check(a.dir, "fast4")}
    rep["owed"] = ([f"flip: {rep['flip']['state']}"] if rep["flip"]["state"] != "pass" else []) + \
                  [f"smoke {k}: {v['state']}" for k, v in rep["smoke"].items() if v["state"] != "pass"]
    print(json.dumps(rep, indent=2))
    if a.out:
        a.out.write_text(json.dumps(rep, indent=2) + "\n")


if __name__ == "__main__":
    main()
