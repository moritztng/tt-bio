#!/bin/bash
# Build tdp against a pinned tt-umd (set_tdp_limit exists from v0.9.11; the ttnn 0.68.0 wheel does not ship it).
#   build.sh OUTDIR   -> OUTDIR/build/tdp
set -euo pipefail
OUT=$(realpath -m "${1:?outdir}"); HERE=$(cd "$(dirname "$0")" && pwd); UMD_TAG=v0.9.20
mkdir -p "$OUT"
[ -d "$OUT/tt-umd" ] || git clone -q --depth 1 --branch $UMD_TAG https://github.com/tenstorrent/tt-umd.git "$OUT/tt-umd"
cmake -S "$HERE" -B "$OUT/build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DUMD_SRC="$OUT/tt-umd"
cmake --build "$OUT/build" --target tdp -j "$(nproc)"
echo "built $OUT/build/tdp"
