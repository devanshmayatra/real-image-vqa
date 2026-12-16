#!/bin/bash
#SBATCH --job-name=vqa-smoke
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=a100:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:05:00

set -euo pipefail

module load pytorch/2.0.1
cd "$SLURM_SUBMIT_DIR"
srun python -u scripts/smoke_test.py