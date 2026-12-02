#!/bin/bash
# Second-order stages (+ optional visibility) at bind 10 (2506 pG) for one epsind (default 9, eps = -0.10).
# Variants: first-order outputs from $SRC, second-order switches:
#   base         production                      | frozen      PMHD_FREEZE_AB=1 first order
#   frozen_src   frozen + PMHD_FREEZE_AB_SRC=1   | base_src    PMHD_FREEZE_AB_SRC=1 only
#   base_dop0    PMHD_DOPPLER_TERMS=0            | base_dopold PMHD_DOP_SIGN_OLD=1 (pre-2026-10-07 Doppler sign)
# KMIN (optional): PMHD_KMIN_KIND, integrate only k >= karr[KMIN] (44 = Fig 07's local-3LA range).
# VISIB=1: also visib_integ (needs base/cross_corr/dtaurms_* from r07/run_optdepth.sh).
# Usage: run_stage5.sh VARIANT [EPSIND] [KMIN]   (env: PY, REPO, OUT, VISIB)
set -e
V=$1; EPS=${2:-9}; KMIN=$3; BIND=10
export PYTHONPATH=$REPO/src PMHD_ATOL_SCALED=0 OMP_NUM_THREADS=4
PH=$REPO/src/pmhd/physics; L=$OUT/logs
case $V in
  base|base_src|base_dop0|base_dopold) SRC=$OUT/base ;;
  frozen|frozen_src) SRC=$OUT/frozen ;;
  *) echo "unknown variant $V"; exit 1 ;;
esac
case $V in *_src) export PMHD_FREEZE_AB_SRC=1 ;; esac
case $V in base_dop0) export PMHD_DOPPLER_TERMS=0 ;; base_dopold) export PMHD_DOP_SIGN_OLD=1 ;; esac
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
if [ "$VISIB" = 1 ]; then
  for f in dtaurms dtaudtaudotcross; do [ "$D" = "$OUT/base" ] || ln -sf $OUT/base/cross_corr/${f}_B_2506pG.npy $D/cross_corr/${f}_B_2506pG.npy; done
  $PY $PH/visib_integ.py --bind $BIND --epsind $EPS > $L/visib_${TAG}_$EPS.log 2>&1
fi
t4=$(date +%s)
echo "stage5 $TAG eps$EPS cont $((t1-t0))s cc $((t2-t1))s xe2 $((t3-t2))s visib $((t4-t3))s done $(date)" >> $OUT/timing.txt
