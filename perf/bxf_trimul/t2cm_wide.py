"""T2CM at a wide key past its two planner caps: `--maxp` row parts (Blackhole ships 2) and the stage gate at
`--gate` x L1 (ships 0.85). Runs perf/spd_trimul/t2cm.py with both patched, so a candidate the planner refuses by a
margin is priced and its L1 fit is tested on the device instead of argued (a static-CB clash throws at program creation).
usage: t2cm_wide.py --maxp 4 --gate 0.95 -- <t2cm.py args>"""
import runpy, sys
from pathlib import Path
i = sys.argv.index("--")
own, rest = sys.argv[1:i], sys.argv[i + 1:]
maxp = int(own[own.index("--maxp") + 1]); gate = float(own[own.index("--gate") + 1])
root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root))
from tt_bio import trimul_tail as T
T.T2CM_MAX_P = {k: maxp for k in T.T2CM_MAX_P}
orig = T._t2_tiles
def t2m_parts(kt, nt, Mb, g, cp, min_parts=1, extra=0):
    from tt_bio import tenstorrent as TT
    for P in (p for p in (1, 2, 4) if p >= min_parts):
        if (T.TILE // P) % Mb == 0 and orig(kt, nt, Mb, g, (cp, P), extra) * T.MG.tile_bytes(T.ttnn.bfloat16) \
                <= gate * TT._l1_bank_bytes():
            print(f"T2CM_WIDE kt={kt} Mb={Mb} P={P} bytes={orig(kt, nt, Mb, g, (cp, P), extra) * 2048}", flush=True)
            return P
    return None
T.t2m_parts = t2m_parts
sys.argv = [str(root / "perf/spd_trimul/t2cm.py")] + rest
runpy.run_path(sys.argv[0], run_name="__main__")
