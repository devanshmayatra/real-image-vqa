#!/bin/bash
#SBATCH --job-name=voc-vlm-localized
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
center_manifest="splits/voc2007_spatial_centers_v1.json"
run_dir="runs/direct-voc-vlm-localized-${SLURM_JOB_ID}"

test -d "$voc_root/JPEGImages"
test -f "$manifest"
test -f "$center_manifest"

common_args=(
    --voc-root "$voc_root"
    --manifest "$manifest"
    --center-manifest "$center_manifest"
    --mirror-train
    --nonzero-weight 1.96
    --batch-size 8
    --workers 2
    --disable-cudnn
)

srun python -u -m scripts.train_voc_vlm "${common_args[@]}" --smoke

srun python -u -m scripts.train_voc_vlm "${common_args[@]}" \
    --run-dir "$run_dir" \
    --epochs 40 \
    --eval-every 5