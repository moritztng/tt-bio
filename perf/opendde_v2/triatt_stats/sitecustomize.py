"""Put this directory first on PYTHONPATH to append triatt_ln's served/declined counts and reject reasons of every
process (multiprocessing children too) to $TRIATT_STATS_LOG as one JSON line at exit. Bench-only."""
import atexit
import json
import os
import sys

_done = []


def _dump():
    m = sys.modules.get("tt_bio.triatt_ln")
    if _done or m is None or not os.environ.get("TRIATT_STATS_LOG"):
        return
    _done.append(1)
    q = sys.modules.get("tt_bio.triatt_qkv")
    rec = {"pid": os.getpid(), "stats": list(m.STATS), "rejects": {f"{k[0]}:{list(k[1])}": v for k, v in m.REJECTS.items()},
           "gop": list(getattr(q, "GOP_STATS", [])) if q else None}
    with open(os.environ["TRIATT_STATS_LOG"], "a") as f:
        f.write(json.dumps(rec) + "\n")


atexit.register(_dump)
try:   # a multiprocessing child leaves through os._exit, after its finalizers but past atexit
    from multiprocessing import util
    util.Finalize(None, _dump, exitpriority=0)
except Exception:
    pass
