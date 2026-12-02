#!/bin/bash
# R07 sign test: second-order stages at bind 10 (2506 pG), epsind 9 (eps = -0.10) for three variants:
#   base        production code
#   frozen      PMHD_FREEZE_AB=1 first-order TLA transfer functions; second-order source unchanged
#   frozen_src  same first-order outputs as `frozen`, and PMHD_FREEZE_AB_SRC=1 in the second-order source too
# Usage: run_stage5.sh VARIANT [EPSIND]   (env: PY, REPO, OUT)
set -e
V=$1; EPS=${2:-9}; BIND=10
export PYTHONPATH=$REPO/src PMHD_ATOL_SCALED=0 OMP_NUM_THREADS=4
PH=$REPO/src/pmhd/physics; L=$OUT/logs
case $V in
  base) D=$OUT/base ;;
  frozen) D=$OUT/frozen ;;
  frozen_src) D=$OUT/frozen_src; mkdir -p $D; [ -e $D/ang_avg ] || ln -s $OUT/frozen/ang_avg $D/ang_avg; export PMHD_FREEZE_AB_SRC=1 ;;
  base_src) D=$OUT/base_src; mkdir -p $D; [ -e $D/ang_avg ] || ln -s $OUT/base/ang_avg $D/ang_avg; export PMHD_FREEZE_AB_SRC=1 ;;
esac
export PMHD_OUTDIR=$D
$PY $PH/cont_source.py --bind $BIND --epsind $EPS > $L/cont_${V}_$EPS.log 2>&1
$PY $PH/cross_corr_and_source_fncs.py $BIND $EPS > $L/cc_${V}_$EPS.log 2>&1
$PY $PH/xe2.py --bind $BIND --epsind $EPS > $L/xe2_${V}_$EPS.log 2>&1
echo "stage5 $V eps$EPS done $(date)" >> $OUT/timing.txt
