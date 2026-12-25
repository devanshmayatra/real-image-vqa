#!/bin/bash
#SBATCH --job-name=vlm-mm-sft
#SBATCH --partition=standard
#SBATCH --account=data602-class
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=logs/prepare-mm-sft-%j.out

set -eo pipefail

source "$HOME/vlm_env.sh"

cd "$VLM_PROJECT"

export OMP_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=true
export RAYON_NUM_THREADS=4

echo "========================================"
echo "Preparing multimodal conversations"
echo "========================================"

python -u -m datasets.prepare_multimodal_sft \
    --coco-root data/coco \
    --manifest-dir data/manifests \
    --split-dir splits \
    --tokenizer-dir artifacts/tokenizer \
    --max-length 1024

echo "========================================"
echo "Multimodal preparation complete"
echo "========================================"

wc -l data/manifests/multimodal_sft_*.jsonl
