#!/bin/bash
#SBATCH --job-name=crossscreen
#SBATCH --account=ebrains-0000018
#SBATCH --partition=gpus
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=24:00:00
#SBATCH --output=dannLRF_%j.log

export OMP_NUM_THREADS=10
export TF_NUM_INTRAOP_THREADS=10
export TF_NUM_INTEROP_THREADS=1

export TF_FORCE_GPU_ALLOW_GROWTH=true
export XLA_PYTHON_CLIENT_PREALLOCATE=false
bash run_dannLRF_cross_screening.sh 1
