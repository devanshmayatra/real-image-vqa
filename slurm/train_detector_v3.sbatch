#!/bin/bash
#SBATCH --job-name=voc-detector-v3
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=08:00:00

set -euo pipefail

module load pytorch/2.0.1
cd "$SLURM_SUBMIT_DIR"

voc_root="${1:?Pass the path to the extracted VOC2007 directory}"

srun python -u -m scripts.train_detector_v3 \
  --voc-root "$voc_root" \
  --run-dir "runs/voc-detector-v3-${SLURM_JOB_ID}" \
  --epochs 20 \
  --batch-size 4 \
  --workers 2 \
  --min-size 640 \
  --max-size 1280