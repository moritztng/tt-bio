from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("tt-bio")
except PackageNotFoundError:  # running from a source tree, not an installed dist
    __version__ = "0+unknown"

# $TT_BIO_CACHE relocates every weight, both the flat checkpoints and the Hugging Face
# hub cache. The hub reads its cache path from the environment at import time, so the
# default has to be in place before anything imports huggingface_hub. A user's own
# HF_HOME/HF_HUB_CACHE is left alone.
from tt_bio.weights import configure_hf_cache as _configure_hf_cache  # noqa: E402

_configure_hf_cache()

# glibc gives every fold thread its own 64 MB malloc arena, and each arena is another anonymous
# mapping the kernel has to unmap when the process exits -- on the bounded per-CPU system_wq,
# where a long teardown is the documented host livelock (see tt_bio.runtime). The cap has to be
# in place before torch starts its thread pools, so it goes here, at the first tt_bio import
# every process reaches, CLI and spawned worker alike. TT_BIO_MALLOC_ARENAS=0 leaves glibc's
# default (8 * cores) alone.
from tt_bio.envflags import env_int as _env_int  # noqa: E402
from tt_bio.runtime import cap_malloc_arenas as _cap_malloc_arenas  # noqa: E402

_cap_malloc_arenas(_env_int("TT_BIO_MALLOC_ARENAS", 2))

# numpy hints huge pages for every large array, and on a host short of free 2 MB blocks each hinted
# fault stalls in kernel compaction. Off before numpy is imported; see tt_bio.runtime.
from tt_bio.runtime import drop_numpy_hugepage_hint as _drop_numpy_hugepage_hint  # noqa: E402

_drop_numpy_hugepage_hint()

# Every process that opens a device starts tt-metal's bundled OpenMPI, whose tcp BTL would otherwise
# listen on the LAN for the whole fold. Spawned workers inherit the default from here.
from tt_bio.runtime import keep_mpi_local as _keep_mpi_local  # noqa: E402

_keep_mpi_local()

# Blackhole only: JIT-build every kernel with the 2 KiB DRAM-read split of tt-metal#59622 (a NoC stall that hangs
# the chip). It redirects the runtime root, so it has to run before anything imports ttnn. See tt_bio.metal_overlay.
from tt_bio.metal_overlay import ensure_bh_dram_read_split as _ensure_bh_dram_read_split  # noqa: E402

_ensure_bh_dram_read_split()

# A chip that stops answering must end as an error, not as a spin. tt-metal bounds its two device waits (the
# completion queue and fetch-queue space) only when this is set, and reads it once, before the first device opens;
# unset, a stalled core leaves the process in the wait for ever (RFD4 batched calls on Wormhole, 2026-11-29: with
# the bound at 60 s the same stall raised after 60 s). The bound is on a single wait, and a wait can cover a whole
# queued pass, so the default sits far above the longest pass served. A user's own value wins.
import os as _os  # noqa: E402

_os.environ.setdefault("TT_METAL_OPERATION_TIMEOUT_SECONDS", "1800")
