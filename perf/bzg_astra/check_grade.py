"""Validate the three rotated shards before running perf/spd/grade.py in normal mode."""
import argparse
import json
from pathlib import Path

from perf.bzg_astra.grade_run import CANDIDATES, shard_inputs


def read_arm(root, arm):
    name = "dram" if arm == "dram" else "astra_" + arm.replace("+", "_")
    digests = {}
    chips = set()
    for shard in range(3):
        directory, = (root / arm).glob(f"shard-{shard}-c*")
        chip = int(directory.name.split("-c")[-1])
        chips.add(chip)
        expected = {(target, seed) for target in shard_inputs(shard) for seed in range(101, 105)}
        served = 0
        with (directory / "bench.jsonl").open() as stream:
            for event in map(json.loads, stream):
                if event["ev"] != "rep":
                    continue
                key = event["input"], event["seed"]
                if key not in expected:
                    raise ValueError(f"{directory} unexpected or duplicate fold {key}")
                expected.remove(key)
                if (event["arm"] != name or event["model"] != "boltz2" or int(event["chip"]) != chip
                        or event["arch"] != "blackhole" or event["fast"] or event["recycles"] != 3
                        or event["samples"] != 5 or len(event["samples_conf"]) != 5
                        or event["err"] or not event["finite"] or not event["digest"]):
                    raise ValueError(f"{directory} invalid normal fold {key}")
                structures = directory / Path(event["struct_dir"]).name
                if len(list(structures.glob("*.cif"))) != 5:
                    raise ValueError(f"{directory} missing structures for {key}")
                if arm != "dram":
                    served += 624
                    if event["latches"][name]["served"] != served:
                        raise ValueError(f"{directory} incomplete dispatch for {key}")
                digests[key] = event["digest"]
        if expected:
            raise ValueError(f"{directory} missing {sorted(expected)}")
    if chips != {13, 14, 15}:
        raise ValueError(f"{arm} incomplete chip rotation {chips}")
    return digests


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("arm", choices=CANDIDATES)
    args = parser.parse_args()
    control = read_arm(args.root, "dram")
    candidate = read_arm(args.root, args.arm)
    matches = sum(candidate[k] == v for k, v in control.items())
    print(f"{args.arm} {matches}/{len(control)} identical digests, normal grade still required")
