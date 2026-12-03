#!/bin/bash
# Full-pipeline variant at bind 10 (2506 pG), eps index 9, switches taken from the environment (PMHD_PESC_FIX,
# PMHD_FREEZE_*, ...): TLA first order (TCR, Saha from base), angle averages, optical depth, second order, visibility -> $OUT/$NAME.
# Usage: run_variant.sh NAME NPAR   (env: PY, REPO, OUT + switches)
set -e
NAME=$1; NPAR=${2:-3}; BIND=10; EPS=9
export PYTHONPATH=$REPO/src PMHD_ATOL_SCALED=0 OMP_NUM_THREADS=1 PMHD_NPROC=6
PH=$REPO/src/pmhd/physics; D=$OUT/$NAME; L=$D/logs; B=B_2506pG
mkdir -p $D/Tfs/$B $D/ang_avg $L
for kk in $(seq 0 68); do for f in TCRalf TCRmag FSRsahaalf FSRsahamag; do ln -sf $OUT/base/Tfs/$B/${f}_k$kk.npy $D/Tfs/$B/${f}_k$kk.npy; done; done
[ -e $D/ang_avg/saha ] || ln -s $OUT/base/ang_avg/saha $D/ang_avg/saha
export PMHD_OUTDIR=$D
seq 0 68 | xargs -P $NPAR -I KK sh -c "[ -f $D/Tfs/$B/FSRTLAmag_kKK.npy ] || $PY $PH/FSR_TLA_Tfs.py $BIND KK > $L/tla_KK.log 2>&1; $PY $PH/angle_avging_TLA.py --bind $BIND --kind KK > $L/aat_KK.log 2>&1; $PY $PH/angle_avging_opt_depth.py --bind $BIND --kind KK > $L/aod_KK.log 2>&1"
echo "first order done $(date)" >> $D/timing.txt
$PY $PH/opt_depth.py --bind $BIND > $L/optdepth.log 2>&1
OMP_NUM_THREADS=4 $PY $PH/cont_source.py --bind $BIND --epsind $EPS > $L/cont.log 2>&1
OMP_NUM_THREADS=4 $PY $PH/cross_corr_and_source_fncs.py $BIND $EPS > $L/cc.log 2>&1
$PY $PH/xe2.py --bind $BIND --epsind $EPS > $L/xe2.log 2>&1
$PY $PH/visib_integ.py --bind $BIND --epsind $EPS > $L/visib.log 2>&1
echo "VARIANT DONE $(date)" >> $D/timing.txt
