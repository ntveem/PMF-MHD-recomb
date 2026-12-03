#!/bin/bash
# One field, all 69 k.  Usage: sbatch bind.sbatch TABLES OUTDIR BIND
#SBATCH -p main --gres=gpu:1 -c 2 --time=00:40:00 -J pmf-gpu-bind -o /home/teja/Work/pmf-gpu/logs/bind_%j.out
source /home/teja/venvs/jax-rocm-env.sh
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH=/home/teja/Work/pmf-gpu/linear-gpu/src
cd /home/teja/Work/pmf-gpu && python -m pmhd.gpu.stages $1 $2 $3
