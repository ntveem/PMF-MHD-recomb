#!/bin/bash
#SBATCH -p main --gres=gpu:1 -c 4 --time=00:30:00 -J pmf-gpu-smoke -o /home/teja/Work/pmf-gpu/logs/smoke_%j.out
source /home/teja/venvs/jax-rocm-env.sh
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH=/home/teja/Work/pmf-gpu/linear-gpu/src
cd /home/teja/Work/pmf-gpu
python -m pmhd.gpu.stages data/gpu/tables_base.npz data/gpu_smoke 10 0 1 30
python linear-gpu/gpu_val/compare.py data/gpu_smoke/Tfs/B_2506pG data/r07cpu/Tfs/B_2506pG 0 1 30
