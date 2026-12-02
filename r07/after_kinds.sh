#!/bin/bash
# After all first-order kinds: optical depth, local 3LA, and every second-order variant (<= ~34 processes).
until grep -q "ALL KINDS DONE" $OUT/timing.txt; do sleep 60; done
$REPO/r07/run_optdepth.sh
PYTHONPATH=$REPO/src PMHD_ATOL_SCALED=0 PMHD_OUTDIR=$OUT/base PMHD_NPROC=12 OMP_NUM_THREADS=1 \
  $PY $REPO/r07/local3la.py 10 9 > $OUT/logs/local3la.log 2>&1 &
VISIB=1
export VISIB
printf "%s\n" base frozen frozen_src base_src base_dop0 base_dopold | xargs -P 5 -I VV $REPO/r07/run_stage5.sh VV 9
VISIB=0
export VISIB
printf "%s\n" base frozen frozen_src base_src | xargs -P 4 -I VV $REPO/r07/run_stage5.sh VV 9 44
wait
echo "AFTER DONE $(date)" >> $OUT/timing.txt
