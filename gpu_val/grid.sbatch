#!/bin/bash
# Batched first-order grid run with amd-smi sampling.  Usage: sbatch grid.sbatch OUTDIR BUDGET_GB BINDSPEC
#SBATCH -p main --gres=gpu:1 -c 2 --time=03:00:00 -J pmf-gpu-grid -o /home/teja/Work/pmf-gpu/logs/grid_%j.out
source /home/teja/venvs/jax-rocm-env.sh
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH=/home/teja/Work/pmf-gpu/linear-gpu/src
cd /home/teja/Work/pmf-gpu
mkdir -p $1
( while true; do echo "$(date +%s) $(amd-smi metric -u -m --csv 2>&1 | tr "\n" " ")"; sleep 10; done ) > $1/amd_smi.log 2>&1 &
SMI=$!
python -m pmhd.gpu.stages grid data/gpu/tables_base.npz $1 $2 $3
kill $SMI
awk '{print $0}' $1/amd_smi.log | tail -3
