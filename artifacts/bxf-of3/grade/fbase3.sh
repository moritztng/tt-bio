#!/bin/bash
# bxf-of3 pass 12: s11-fbase is NOT single-tree. Its 44 reps straddle 9462d4b1a (07:58:51Z): 120 cifs
# before it, 100 after. That commit is NOT latent as its message claims: byte-comparing the base-vs-base
# 512 normal pair (s512-nbaspre-c3 vs s512-nbase-c3b) shows 90 of 220 cifs differ, 18 of 44 reps across
# 8 of 11 complexes. So the shipped fast base must be re-folded whole at the current head before the
# noG2 stack (s11-ftest2, folded 09:59-10:20Z at this head) can be graded against it.
# Split across qb2 cards 2 and 3; both were free, both leases stale from this own dead chains.
# Accuracy only, untimed, no benchlock, no clock claim.
G=$HOME/.coworker/wt/bxf-of3/artifacts/bxf-of3/grade
bash $G/fill.sh "$1" s11-fbase3 "fbase3:fast" "$2" 2
