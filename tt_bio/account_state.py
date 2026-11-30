"""What an engine keeps of a user's input after the run that brought it.

A serving worker stays up across runs and accounts. Anything derived from one run's input
that is kept for the next (a constant reused when the same input returns, a trace's input
buffers, an upload cache) is account data: the holder registers how to drop it, and the
worker's host calls :func:`drop_all` before a run of a different account. Weights and
compiled programs are not registered, they belong to no account.

A drop frees its device tensors too, so the pages are free when the host zeroes free memory.
"""
from __future__ import annotations

import weakref

_drops: list = []


def register(drop):
    """Have :func:`drop_all` call ``drop``. A bound method is held weakly, so registering does
    not keep its object alive; a module function is held as is. Returns ``drop`` (a decorator)."""
    _drops.append(weakref.WeakMethod(drop) if hasattr(drop, "__self__") else (lambda: drop))
    return drop


def drop_all() -> int:
    """Drop everything registered whose holder is still alive; the number of drops called."""
    live = [(ref, drop) for ref in _drops if (drop := ref()) is not None]
    _drops[:] = [ref for ref, _ in live]
    for _, drop in live:
        drop()
    return len(live)


def free(*tensors) -> None:
    """Deallocate device tensors that are still allocated (None is skipped)."""
    import ttnn

    for t in tensors:
        if t is not None and t.is_allocated():
            ttnn.deallocate(t)
