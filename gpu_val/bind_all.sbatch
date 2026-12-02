#!/bin/bash
#SBATCH -p main --gres=gpu:1 -c 4 --time=01:30:00 -J pmf-gpu-smoke -o /home/teja/Work/pmf-gpu/logs/b10_%j.out
source /home/teja/venvs/jax-rocm-env.sh
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH=/home/teja/Work/pmf-gpu/linear-gpu/src
cd /home/teja/Work/pmf-gpu
python -m pmhd.gpu.stages data/gpu/tables_base.npz data/gpu_b10 10

