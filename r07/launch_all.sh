#!/bin/bash
# wait for given PIDs to exit, then run all kinds, 2 at a time (<= 34 solver processes)
for p in "$@"; do while kill -0 $p 2>/dev/null; do sleep 20; done; done
seq 0 68 | xargs -P 2 -I KK $REPO/r07/run_kind.sh KK
echo "ALL KINDS DONE $(date)" >> $OUT/timing.txt
