#!/bin/bash
# Pull a base/test bench.py pair off the Equinix Galaxy .33 and grade it on qb1.
#
# WHY THIS EXISTS: grading needs DockQ, which lives only in qb1's venv
# (/home/ttuser/tt-bio-dev/env), while .33 is where the folds are cheap to produce. There is no pull
# helper for .33 and no direct route to it: scripts/glx33.sh is the only sanctioned path, and it runs a
# command there and streams stdout back. So we tar the run directories to stdout and catch them here.
#
# The two arms often sit in different places (one in a galaxy-fill chip queue, one in a tree's own
# artifacts) and on different chips, so each leg is named by its absolute path on .33. Both legs must
# come from the SAME tree: the same lever names arm differently on two trees (law 1219b).
# A leg directory either holds bench.jsonl itself or has exactly one arm subdirectory that does; the
# arm name is read out of the file, not guessed from the path.
#
# RUN THIS ON pc (where ~/.coworker/scripts/glx33.sh lives), not on qb1 and not on .33.
#
#   pull_glx33_grade.sh <label> <remote-base-leg-dir> <remote-test-leg-dir> <normal|fast>
#
# e.g. pull_glx33_grade.sh fl3add_s11 \
#        /home/ttuser/bxf/galaxy-fill/out/c5/mol1_fl3add_s11_base \
#        /home/ttuser/bxf/bxf-mol1-l3land/artifacts/bxf-mol1/fl3add_s11_test_c14 fast
#
# Only .cif, bench.jsonl and .log are moved: the .pt coordinate dumps are several times the size and
# the grader does not read them (a 408 MB run directory ships as 113 MB).
set -euo pipefail

LABEL=${1:?label for this grade pair}
BASE_DIR=${2:?absolute path of the base leg directory on .33}
TEST_DIR=${3:?absolute path of the test leg directory on .33}
MODE=${4:?normal|fast}

GLX=${GLX33:-$HOME/.coworker/scripts/glx33.sh}
QB1=${QB1:-ttuser@tt-quietbox}
QB1_WT=${QB1_WT:-/home/ttuser/.coworker/wt/bxf-mol1}
DEST_REL=artifacts/bxf-mol1/fromglx33/$LABEL
STAGE=$(mktemp -d /tmp/mol1_xfer.XXXXXX)
trap 'rm -rf "$STAGE"' EXIT

probe() {  # <leg dir> -> "<arm dir>|<arm name>|<reps>"
    "$GLX" -s <<PROBE | tr -d '\r' | tail -1
d=$1
b=\$d/bench.jsonl
[ -f "\$b" ] || b=\$(find "\$d" -mindepth 2 -maxdepth 2 -name bench.jsonl | head -1)
[ -n "\$b" ] || exit 1
a=\$(sed -n 1p "\$b" | python3 -c 'import json,sys; print(json.loads(sys.stdin.read()).get("arm","?"))')
echo "\$(dirname "\$b")|\$a|\$(wc -l < "\$b")"
PROBE
}

for role in base test; do
    [ "$role" = base ] && dir=$BASE_DIR || dir=$TEST_DIR
    IFS='|' read -r armdir arm reps <<<"$(probe "$dir")"
    [ -n "${arm:-}" ] || { echo "$role: no bench.jsonl under $dir" >&2; exit 1; }
    echo "[$role] $dir -> arm '$arm', $reps reps"
    printf '%s\n%s\n' "$arm" "${armdir#"$dir"}" > "$STAGE/$role.arm"
    "$GLX" "cd $(dirname "$dir") && find $(basename "$dir") \\( -name '*.cif' -o -name bench.jsonl -o -name '*.log' \\) | tar czf - -T -" \
        > "$STAGE/$role.tgz"
    scp -q "$STAGE/$role.tgz" "$QB1:/tmp/$LABEL-$role.tgz"
    ssh "$QB1" "mkdir -p $QB1_WT/$DEST_REL/$role && cd $QB1_WT/$DEST_REL/$role && tar xzf /tmp/$LABEL-$role.tgz && rm -f /tmp/$LABEL-$role.tgz"
done

{ read -r BASE_ARM; read -r BASE_SUB; } < "$STAGE/base.arm"
{ read -r TEST_ARM; read -r TEST_SUB; } < "$STAGE/test.arm"
BASE_REL="$DEST_REL/base/$(basename "$BASE_DIR")${BASE_SUB:-}"
TEST_REL="$DEST_REL/test/$(basename "$TEST_DIR")${TEST_SUB:-}"

echo "grading ($MODE) on qb1, detached; report lands in $DEST_REL/grade.md"
ssh "$QB1" "cd $QB1_WT && (setsid nohup timeout 7200 /home/ttuser/tt-bio-dev/env/bin/python perf/spd/grade.py \
    $BASE_REL $TEST_REL --base $BASE_ARM --test $TEST_ARM --mode $MODE \
    --data /home/ttuser/spd-data --out $DEST_REL/grade.md > $DEST_REL/grade.log 2>&1 &); sleep 2; echo launched"

echo "done: ssh $QB1 'tail -40 $QB1_WT/$DEST_REL/grade.md'"
