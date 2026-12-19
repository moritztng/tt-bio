#!/usr/bin/env bash
# bxf-of3: how does the batched fold's distance from the solo fold scale with batch size?
#
# The fast gate reads 5.439 A at B=6 and the old two-member parity lane read 0.414 A, so the
# deviation grows with B. Where it grows tells us what is wrong: linear in B points at the member
# axis (indexing, slicing, a shared buffer), flat points at the atom-block bucket, which is the only
# other thing that differs between the two arms.
#
# Arms here: alone, B=2 (one mate), B=3 (two mates), and the serial fallback as the control that
# must stay bit-exact. Waits for the normal-mode gate to release card 1 first.
set -u
O=/home/ttuser/.coworker/wt/bxf-of3/artifacts/bxf-of3/bindep1219
for _ in $(seq 1 240); do [ -f "$O/DONE-normal" ] && break; sleep 30; done
exec bash /home/ttuser/.coworker/wt/bxf-of3/perf/bxf_of3/of3_bindep_ladder.sh 1 fast
