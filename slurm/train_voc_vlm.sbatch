#!/bin/bash
#SBATCH --job-name=direct-voc-vlm
#SBATCH --account=data602-class
#SBATCH --partition=gpu-a100
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=slurm-%j.out

set -euo pipefail

module load pytorch/2.0.1
cd "$SLURM_SUBMIT_DIR"

voc_root="${1:?Pass the VOC2007 directory as the first argument}"
manifest="splits/voc2007_spatial_qa_v1.json"
run_dir="runs/direct-voc-vlm-${SLURM_JOB_ID}"

test -d "$voc_root/JPEGImages"
test -f "$manifest"

srun python -u -m scripts.train_voc_vlm \
    --voc-root "$voc_root" \
    --manifest "$manifest" \
    --run-dir "$run_dir" \
    --epochs 40 \
    --eval-every 5 \
    --batch-size 8 \
    --workers 2