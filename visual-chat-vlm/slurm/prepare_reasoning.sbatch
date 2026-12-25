#!/bin/bash
#SBATCH --job-name=vlm-reason
#SBATCH --partition=standard
#SBATCH --account=data602-class
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=logs/prepare-reasoning-%j.out

set -eo pipefail

source "$HOME/vlm_env.sh"

cd "$VLM_PROJECT"

export TOKENIZERS_PARALLELISM=true
export RAYON_NUM_THREADS=4
export OMP_NUM_THREADS=4

echo "========================================"
echo "Preparing visual reasoning supervision"
echo "========================================"

python -u -m datasets.prepare_coco_reasoning

echo "========================================"
echo "Reasoning dataset preparation complete"
echo "========================================"

wc -l data/manifests/reasoning_*.jsonl
