#!/bin/bash
set -u
WT=/home/ttuser/.coworker/wt/bzx-dit-fuse
cd "$WT" || exit 1
export BENCHLOCK_LOAD_WAIT_S=7200
export BENCHLOCK_WAIT_S=7200
exec /home/ttuser/.coworker/scripts/benchlock.sh worker:bzx-dit-fuse -- "$WT/perf/bzx_ditfuse/chain2_inner.sh"
