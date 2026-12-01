#!/usr/bin/env bash
# Bisection arm for the radial bond error: the same fold with the 24-block token DiT on the host in torch fp32
# (the engine's own device_dit=False fallback) instead of on the chip. Runs from a probe copy of this tree with that
# one line flipped; the engine itself is never patched.
#   bash ab_hostdit.sh OUT CHIP OWNER CASE SEED [LEVERS]    # LEVERS default "none", to pair with ab.sh's z arm
set -euo pipefail
OUT=${1:?out}; CHIP=${2:?chip}; OWNER=${3:?owner}; CASE=${4:?case}; SEED=${5:?seed}; LEV=${6:-none}
HERE=$(cd "$(dirname "$0")" && pwd); TREE=$(cd "$HERE/../../.." && pwd)
umask 077; mkdir -p "$OUT"
P=$OUT/tree-hostdit
rm -rf "$P"; git clone -q --shared "$TREE" "$P"; git -C "$P" checkout -q "$(git -C "$TREE" rev-parse HEAD)"
F=$P/tt_bio/protenix.py
grep -q '^        self.device_dit = True$' "$F"
sed -i 's/^        self.device_dit = True$/        self.device_dit = False/' "$F"
grep -q '^        self.device_dit = False$' "$F"
exec bash "$P/perf/opendde_v2/diffprec/ab.sh" "$OUT" "$CHIP" "$OWNER" "$CASE" "$SEED" "h=$LEV"
