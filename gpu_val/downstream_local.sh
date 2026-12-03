#!/bin/bash
# CPU downstream (unchanged production scripts) on first-order outputs in OUTDIR: angle averages, optical depth,
# second order, visibility.  Usage: downstream_local.sh OUTDIR BIND EPSIND NPROC
D=$1; B=$2; E=$3; NP=${4:-24}
PY=/home/tejaswi/anaconda3/envs/cogwheel-newlal-fixed/bin/python
export PYTHONPATH=/home/tejaswi/Work/pmf-gpu/linear-gpu-port/src PMHD_OUTDIR=$D PMHD_ATOL_SCALED=0 OMP_NUM_THREADS=1
PH=/home/tejaswi/Work/pmf-gpu/linear-gpu-port/src/pmhd/physics
mkdir -p $D/logs; date
seq 0 68 | xargs -P $NP -I KK sh -c "$PY $PH/angle_avging_saha.py --bind $B --kind KK > $D/logs/aas_KK.log 2>&1; $PY $PH/angle_avging_TLA.py --bind $B --kind KK > $D/logs/aat_KK.log 2>&1; $PY $PH/angle_avging_opt_depth.py --bind $B --kind KK > $D/logs/aod_KK.log 2>&1"
date
$PY $PH/opt_depth.py --bind $B > $D/logs/optdepth.log 2>&1
OMP_NUM_THREADS=4 $PY $PH/cont_source.py --bind $B --epsind $E > $D/logs/cont.log 2>&1
OMP_NUM_THREADS=4 $PY $PH/cross_corr_and_source_fncs.py $B $E > $D/logs/cc.log 2>&1
$PY $PH/xe2.py --bind $B --epsind $E > $D/logs/xe2.log 2>&1
$PY $PH/visib_integ.py --bind $B --epsind $E > $D/logs/visib.log 2>&1
date; echo DOWNSTREAM DONE
