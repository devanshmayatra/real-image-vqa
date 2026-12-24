#!/bin/bash
#SBATCH --job-name=coco-caption
#SBATCH --account=data602-class
#SBATCH --partition=gpu-a100
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=slurm-%j.out

set -euo pipefail

module load pytorch/2.0.1
cd "$SLURM_SUBMIT_DIR"

common_args=(
    --coco-root data/coco
    --batch-size 16
    --workers 2
    --disable-cudnn
    "$@"
)

srun python -u -m scripts.coco.train "${common_args[@]}" --smoke

srun python -u -m scripts.coco.train "${common_args[@]}" \
    --epochs 5 \
    --run-dir "runs/coco-caption-${SLURM_JOB_ID}"