"""Stack dumps for a census cell that spins: put this directory first on PYTHONPATH and set RFN_SPIN_DUMP.

faulthandler's watchdog is a C thread, so it writes every Python thread's stack even while the spinning
thread holds the GIL. One file per process, a dump every RFN_SPIN_EVERY seconds (default 420).
"""
import faulthandler
import os

_dir = os.environ.get("RFN_SPIN_DUMP")
if _dir:
    os.makedirs(_dir, exist_ok=True)
    _f = open(os.path.join(_dir, f"stacks-{os.getpid()}.txt"), "w")
    faulthandler.dump_traceback_later(float(os.environ.get("RFN_SPIN_EVERY", "420")), repeat=True, file=_f)
