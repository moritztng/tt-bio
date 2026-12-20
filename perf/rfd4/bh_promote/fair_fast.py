"""Run perf/rfd4/fair/run.py with optional `--fast` mode (`tt_bio.tenstorrent.set_fast_mode(True)`)."""
import runpy
import sys
from pathlib import Path

from tt_bio.tenstorrent import set_fast_mode


def main():
    fast = "--fast" in sys.argv
    if fast:
        sys.argv.remove("--fast")
    set_fast_mode(fast)
    target = Path(__file__).resolve().parents[1] / "fair" / "run.py"
    sys.argv[0] = str(target)
    runpy.run_path(str(target), run_name="__main__")


if __name__ == "__main__":
    main()
