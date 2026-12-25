#!/bin/bash
#SBATCH --job-name=vlm-text-sft
#SBATCH --partition=standard
#SBATCH --account=data602-class
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/prepare-text-sft-%j.out

set -eo pipefail

source "$HOME/vlm_env.sh"

cd "$VLM_PROJECT"

export TOKENIZERS_PARALLELISM=true
export RAYON_NUM_THREADS=8
export OMP_NUM_THREADS=4

test -s data/raw/smoltalk/manifest.json

python -u -m datasets.prepare_text_sft \
    --input-dir data/raw/smoltalk \
    --output-dir data/manifests \
    --tokenizer-dir artifacts/tokenizer \
    --train-size 100000 \
    --dev-size 2000 \
    --max-length 1024 \
    --seed 42

wc -l data/manifests/text_sft_*.jsonl
