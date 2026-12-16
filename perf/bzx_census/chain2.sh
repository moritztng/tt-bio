#!/bin/bash
# rerun the chain once the first pass exits: steps with a .done marker are skipped, so this redoes the census arms
while kill -0 2373994 2>/dev/null; do sleep 30; done
exec /home/ttuser/.coworker/wt/bzx-census/perf/bzx_census/chain.sh
