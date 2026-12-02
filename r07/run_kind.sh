#!/bin/bash
# R07 sign test: first-order stages for one wavenumber index at bind 10 (2506 pG), baseline and PMHD_FREEZE_AB=1.
# Each stage is skipped if its output exists. 17 processes at a time (PMHD_NPROC).
# Usage: run_kind.sh KIND   (env: PY, REPO, OUT)
set -e
KIND=$1; BIND=10
export PYTHONPATH=$REPO/src PMHD_NPROC=17 PMHD_ATOL_SCALED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PH=$REPO/src/pmhd/physics
L=$OUT/logs; mkdir -p $L
B=B_2506pG; TB=$OUT/base/Tfs/$B; TF=$OUT/frozen/Tfs/$B
t0=$(date +%s)
[ -f $TB/TCRmag_k$KIND.npy ] || PMHD_OUTDIR=$OUT/base $PY $PH/TCR_Tfs.py $BIND $KIND > $L/tcr_$KIND.log 2>&1
t1=$(date +%s)
[ -f $TB/FSRsahamag_k$KIND.npy ] || PMHD_OUTDIR=$OUT/base $PY $PH/FSR_saha_Tfs.py $BIND $KIND > $L/saha_$KIND.log 2>&1
t2=$(date +%s)
mkdir -p $TF
for f in TCRalf TCRmag FSRsahaalf FSRsahamag; do ln -sf $TB/${f}_k$KIND.npy $TF/${f}_k$KIND.npy; done
[ -f $TB/FSRTLAmag_k$KIND.npy ] || PMHD_OUTDIR=$OUT/base $PY $PH/FSR_TLA_Tfs.py $BIND $KIND > $L/tla_base_$KIND.log 2>&1
t3=$(date +%s)
[ -f $TF/FSRTLAmag_k$KIND.npy ] || PMHD_FREEZE_AB=1 PMHD_OUTDIR=$OUT/frozen $PY $PH/FSR_TLA_Tfs.py $BIND $KIND > $L/tla_frozen_$KIND.log 2>&1
t4=$(date +%s)
PMHD_OUTDIR=$OUT/base $PY $PH/angle_avging_saha.py --bind $BIND --kind $KIND > $L/aas_$KIND.log 2>&1
PMHD_OUTDIR=$OUT/base $PY $PH/angle_avging_TLA.py --bind $BIND --kind $KIND > $L/aat_base_$KIND.log 2>&1
PMHD_OUTDIR=$OUT/frozen $PY $PH/angle_avging_TLA.py --bind $BIND --kind $KIND > $L/aat_frozen_$KIND.log 2>&1
t5=$(date +%s)
echo "kind $KIND tcr $((t1-t0))s saha $((t2-t1))s tla_base $((t3-t2))s tla_frozen $((t4-t3))s angavg $((t5-t4))s done $(date)" >> $OUT/timing.txt
