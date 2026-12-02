#!/bin/bash
# Photon-path optical-depth products for the baseline at bind 10 (first-order only; shared by all variants).
set -e
export PYTHONPATH=$REPO/src PMHD_ATOL_SCALED=0 OMP_NUM_THREADS=1 PMHD_OUTDIR=$OUT/base
PH=$REPO/src/pmhd/physics; L=$OUT/logs
seq 0 68 | xargs -P 8 -I KK sh -c "$PY $PH/angle_avging_opt_depth.py --bind 10 --kind KK > $L/aod_KK.log 2>&1"
$PY $PH/opt_depth.py --bind 10 > $L/optdepth.log 2>&1
echo "optdepth done $(date)" >> $OUT/timing.txt
