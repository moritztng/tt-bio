"""Save one real RFD4 engine output (S336 fixture) so the CIF write path can be timed and
digested on the host alone (bxf-split). One device design call; everything after is CPU only."""
from __future__ import annotations

import argparse, sys, tempfile
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tree", type=Path, required=True)
    ap.add_argument("--designs", type=int, default=4)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    tree = a.tree.resolve()
    sys.path[:0] = [str(tree)]
    import torch
    torch.set_grad_enabled(False)
    import tt_bio.rfd4.io as IO
    from tt_bio.rfd4.run import design
    from tt_bio.rfd4.engine import get_engine
    assert Path(IO.__file__).resolve().is_relative_to(tree), IO.__file__

    real = IO.write_designs

    def capture(output, features, atom_array, paths):
        paths = list(paths)
        torch.save({"output": output, "features": features, "atom_array": atom_array,
                    "names": [p.name for p in paths]}, a.out)
        return real(output, features, atom_array, paths)
    IO.write_designs = capture
    fixture = tree / "perf" / "dsfix" / "fixtures" / "rfd4_S336.yaml"
    out = Path(tempfile.mkdtemp(prefix="bxf-split-cap-"))
    written = design(fixture, out, num_designs=a.designs, seed=42, engine=get_engine())
    print("captured", a.out, [p.name for p in written])
    return 0


if __name__ == "__main__":
    sys.exit(main())
