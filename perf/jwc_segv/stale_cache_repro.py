"""A module cache's device tensor after the chip is closed and reopened, as a worker's model switch does.

Prod chip workers died of SIGSEGV in TensorAccessorArgs -> AllocatorImpl::get_alignment right after a model
switch (`_WorkerState.reset` -> `tenstorrent.cleanup()`, then a fresh `get_device`). col_mix._const is keyed on
`device.id()`, which the reopened chip shares, so before the fix it hands back the tensor made on the closed
device, and building a program's compile-time args on it reads the freed allocator. With
`tenstorrent.drop_device_caches()` in cleanup() the entry is gone and the second call makes a new tensor.

    TT_VISIBLE_DEVICES=<leased chip> python perf/jwc_segv/stale_cache_repro.py

Prints `stale: True` and dies (or reads garbage) on 07d41e7aa6; prints `stale: False` and `OK` with the fix.
"""
import faulthandler

faulthandler.enable(all_threads=True)

import ttnn  # noqa: E402

from tt_bio import col_mix  # noqa: E402
from tt_bio import tenstorrent as T  # noqa: E402

dev = T.get_device()
before = col_mix._const(dev, 0.5)
print("before close:", list(ttnn.TensorAccessorArgs(before).get_compile_time_args()), flush=True)
key = (dev.id(), 0.5)
del before                         # the cache is now the only holder, as in a worker after reset()
T.cleanup()
print("stale:", key in col_mix._CONST, flush=True)
faulthandler.enable(all_threads=True)   # after any handler the reopen installs
dev = T.get_device()
after = col_mix._const(dev, 0.5)
print("after reopen:", list(ttnn.TensorAccessorArgs(after).get_compile_time_args()), flush=True)
T.cleanup()
print("OK", flush=True)
