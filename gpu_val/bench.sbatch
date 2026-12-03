#!/bin/bash
#SBATCH -p main --gres=gpu:1 -c 2 --time=00:30:00 -J pmf-gpu-bench -o /home/teja/Work/pmf-gpu/logs/bench_%j.out
source /home/teja/venvs/jax-rocm-env.sh
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH=/home/teja/Work/pmf-gpu/linear-gpu/src
cd /home/teja/Work/pmf-gpu
python linear-gpu/gpu_val/bench.py data/gpu/tables_base.npz

