"""S3 reach counter: put this directory first on PYTHONPATH and every python process (fair run.py and its chip
workers) counts how often each S3 lever's own route served, written to $S3REACH_OUT/reach-<pid>.json at exit.
A lever that never served in a fold is not in the stack that fold measured."""
import atexit, builtins, json, os, sys
from collections import Counter

_N = Counter()
_DONE = set()


def _wrap(mod, name, key):
    f = getattr(mod, name)

    def g(*a, **k):
        r = f(*a, **k)
        key(r, a, k)
        if sum(_N.values()) % 500 == 1:      # a daemon worker killed at the end may never reach atexit
            _dump()
        return r
    setattr(mod, name, g)


def _patch():
    m = sys.modules
    if "tt_bio.tenstorrent" in m and "tt" not in _DONE:
        T = m["tt_bio.tenstorrent"]; _DONE.add("tt")
        _wrap(T, "_tri_att_head_groups", lambda r, a, k: _N.update([f"triatt_head_groups served={r is not None}"]))
        _wrap(T, "_dit_step_mm", lambda r, a, k: _N.update([f"dit_step_mm served={r is not None}"]))
        _wrap(T, "_with_fidelity", lambda r, a, k: _N.update(
            [f"with_fidelity {a[1]} from {sys._getframe(2).f_code.co_name} dit_hifi2={T.lever('dit_hifi2')}"])
            if len(a) > 1 and a[1] == "hifi2" else None)
    if "tt_bio.triatt_qkv" in m and "qkv" not in _DONE:
        Q = m["tt_bio.triatt_qkv"]; _DONE.add("qkv")
        _wrap(Q, "_tail_t_rows", lambda r, a, k: _N.update(
            [f"tail_t_rows R={r} N={int(a[1].shape[-1])} triatt_tail_free={sys.modules['tt_bio.tenstorrent'].lever('triatt_tail_free')}"]))
    if "tt_bio.pair_swiglu_ws" in m and "ws" not in _DONE:
        W = m["tt_bio.pair_swiglu_ws"]; _DONE.add("ws")
        _wrap(W, "pair_swiglu_hsplit", lambda r, a, k: _N.update(["ws_hsplit served"]))


_imp = builtins.__import__


def _import(name, *a, **k):
    r = _imp(name, *a, **k)
    caller = str((a[0] or {}).get("__name__", "")) if a else ""
    if len(_DONE) < 3 and (name.startswith("tt_bio") or caller.startswith("tt_bio")):
        _patch()
    return r


builtins.__import__ = _import


def _dump():
    if _N and os.environ.get("S3REACH_OUT"):
        with open(os.path.join(os.environ["S3REACH_OUT"], f"reach-{os.getpid()}.json"), "w") as fh:
            json.dump(dict(_N), fh, indent=1, sort_keys=True)


atexit.register(_dump)
