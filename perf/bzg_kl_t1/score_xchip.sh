#!/bin/bash
# Cross-chip CIF parity: every .cif produced on the parity chip must be byte-identical to the
# same path produced by the graded arm on its own chip.  Usage: score_xchip.sh <xdir> <armdir>
set -u
X=${1:?xdir}; A=${2:?armdir}
same=0; diff=0; missing=0
while read -r f; do
    rel=${f#"$X"/}
    if [ ! -f "$A/$rel" ]; then missing=$((missing + 1)); echo "MISSING $rel"; continue; fi
    if [ "$(sha256sum < "$f")" = "$(sha256sum < "$A/$rel")" ]; then same=$((same + 1));
    else diff=$((diff + 1)); echo "DIFF $rel"; fi
done < <(find "$X" -name '*.cif' | sort)
echo "XCHIP identical=$same differing=$diff missing=$missing"
[ "$diff" = 0 ] && [ "$missing" = 0 ] && [ "$same" -gt 0 ]
