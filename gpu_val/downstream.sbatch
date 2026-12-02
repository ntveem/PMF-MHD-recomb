#!/bin/bash
# CPU downstream (unchanged production scripts) on GPU first-order outputs: angle averages, optical depth,
# second order and visibility at one bind and epsind.  Usage: sbatch downstream.sbatch OUTDIR BIND EPSIND
#SBATCH -p main -c 32 --time=02:00:00 -J pmf-downstream -o /home/teja/Work/pmf-gpu/logs/down_%j.out
source /home/teja/venvs/jax-rocm-env.sh
D=$1; B=$2; E=$3
export PYTHONPATH=/home/teja/Work/pmf-gpu/linear-gpu/src PMHD_OUTDIR=$D PMHD_ATOL_SCALED=0 OMP_NUM_THREADS=1 JAX_PLATFORMS=cpu
PH=/home/teja/Work/pmf-gpu/linear-gpu/src/pmhd/physics
mkdir -p $D/logs
date
seq 0 68 | xargs -P 32 -I KK sh -c "python $PH/angle_avging_saha.py --bind $B --kind KK > $D/logs/aas_KK.log 2>&1; python $PH/angle_avging_TLA.py --bind $B --kind KK > $D/logs/aat_KK.log 2>&1; python $PH/angle_avging_opt_depth.py --bind $B --kind KK > $D/logs/aod_KK.log 2>&1"
date
python $PH/opt_depth.py --bind $B > $D/logs/optdepth.log 2>&1
OMP_NUM_THREADS=8 python $PH/cont_source.py --bind $B --epsind $E > $D/logs/cont.log 2>&1
OMP_NUM_THREADS=8 python $PH/cross_corr_and_source_fncs.py $B $E > $D/logs/cc.log 2>&1
python $PH/xe2.py --bind $B --epsind $E > $D/logs/xe2.log 2>&1
python $PH/visib_integ.py --bind $B --epsind $E > $D/logs/visib.log 2>&1
date; ls $D/xe2 $D/visib
