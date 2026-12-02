#!/bin/bash
# R07 sign test: first-order stages for one wavenumber index at bind 10 (2506 pG), baseline and PMHD_FREEZE_AB=1.
# Usage: run_kind.sh KIND   (env: PY, REPO, OUT)
set -e
KIND=$1; BIND=10
export PYTHONPATH=$REPO/src PMHD_NPROC=17 PMHD_ATOL_SCALED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PH=$REPO/src/pmhd/physics
L=$OUT/logs; mkdir -p $L
B=B_2506pG
t0=$(date +%s)
if [ ! -f $OUT/base/Tfs/$B/FSRsahamag_k$KIND.npy ]; then
  PMHD_OUTDIR=$OUT/base $PY $PH/TCR_Tfs.py $BIND $KIND > $L/tcr_$KIND.log 2>&1
  PMHD_OUTDIR=$OUT/base $PY $PH/FSR_saha_Tfs.py $BIND $KIND > $L/saha_$KIND.log 2>&1
fi
t1=$(date +%s)
mkdir -p $OUT/frozen/Tfs/$B
for f in TCRalf TCRmag FSRsahaalf FSRsahamag; do ln -sf $OUT/base/Tfs/$B/${f}_k$KIND.npy $OUT/frozen/Tfs/$B/${f}_k$KIND.npy; done
[ -f $OUT/base/Tfs/$B/FSRTLAmag_k$KIND.npy ] || PMHD_OUTDIR=$OUT/base $PY $PH/FSR_TLA_Tfs.py $BIND $KIND > $L/tla_base_$KIND.log 2>&1 &
p1=$!
[ -f $OUT/frozen/Tfs/$B/FSRTLAmag_k$KIND.npy ] || PMHD_FREEZE_AB=1 PMHD_OUTDIR=$OUT/frozen $PY $PH/FSR_TLA_Tfs.py $BIND $KIND > $L/tla_frozen_$KIND.log 2>&1 &
p2=$!
wait $p1; wait $p2
t2=$(date +%s)
PMHD_OUTDIR=$OUT/base $PY $PH/angle_avging_saha.py --bind $BIND --kind $KIND > $L/aas_$KIND.log 2>&1
PMHD_OUTDIR=$OUT/base $PY $PH/angle_avging_TLA.py --bind $BIND --kind $KIND > $L/aat_base_$KIND.log 2>&1
PMHD_OUTDIR=$OUT/frozen $PY $PH/angle_avging_TLA.py --bind $BIND --kind $KIND > $L/aat_frozen_$KIND.log 2>&1
t3=$(date +%s)
echo "kind $KIND tcr+saha $((t1-t0))s tla(base||frozen) $((t2-t1))s angavg $((t3-t2))s done $(date)" >> $OUT/timing.txt
