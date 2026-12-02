#!/bin/bash
# R07 sign test: second-order stages at bind 10 (2506 pG) for one epsind (default 9, eps = -0.10).
# Variants (first-order outputs / second-order source):
#   base        production / production
#   frozen      PMHD_FREEZE_AB=1 first-order TLA / production source
#   frozen_src  PMHD_FREEZE_AB=1 first-order TLA / PMHD_FREEZE_AB_SRC=1
#   base_src    production first order / PMHD_FREEZE_AB_SRC=1
# KMIN (optional): PMHD_KMIN_KIND, integrate only k >= karr[KMIN] (44 = Fig 07's local-3LA range).
# Usage: run_stage5.sh VARIANT [EPSIND] [KMIN]   (env: PY, REPO, OUT)
set -e
V=$1; EPS=${2:-9}; KMIN=$3; BIND=10
export PYTHONPATH=$REPO/src PMHD_ATOL_SCALED=0 OMP_NUM_THREADS=4
PH=$REPO/src/pmhd/physics; L=$OUT/logs
case $V in
  base|base_src) SRC=$OUT/base ;;
  frozen|frozen_src) SRC=$OUT/frozen ;;
  *) echo "unknown variant $V"; exit 1 ;;
esac
case $V in *_src) export PMHD_FREEZE_AB_SRC=1 ;; esac
TAG=$V${KMIN:+_k$KMIN}
D=$OUT/$TAG
if [ "$D" != "$SRC" ]; then mkdir -p $D; [ -e $D/ang_avg ] || ln -s $SRC/ang_avg $D/ang_avg; fi
[ -n "$KMIN" ] && export PMHD_KMIN_KIND=$KMIN
export PMHD_OUTDIR=$D
t0=$(date +%s)
$PY $PH/cont_source.py --bind $BIND --epsind $EPS > $L/cont_${TAG}_$EPS.log 2>&1
t1=$(date +%s)
$PY $PH/cross_corr_and_source_fncs.py $BIND $EPS > $L/cc_${TAG}_$EPS.log 2>&1
t2=$(date +%s)
$PY $PH/xe2.py --bind $BIND --epsind $EPS > $L/xe2_${TAG}_$EPS.log 2>&1
t3=$(date +%s)
echo "stage5 $TAG eps$EPS cont $((t1-t0))s cc $((t2-t1))s xe2 $((t3-t2))s done $(date)" >> $OUT/timing.txt
