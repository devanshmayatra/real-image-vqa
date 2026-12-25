#!/bin/bash
#SBATCH --job-name=vlm-tokenizer
#SBATCH --partition=standard
#SBATCH --account=data602-class
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=logs/tokenizer-%j.out

set -eo pipefail

source "$HOME/vlm_env.sh"

cd "$VLM_PROJECT"

export TOKENIZERS_PARALLELISM=true
export RAYON_NUM_THREADS=16
export OMP_NUM_THREADS=4

echo "========================================"
echo "Training Visual Chat VLM tokenizer"
echo "========================================"

echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "Started: $(date)"

mkdir -p artifacts/tokenizer

python -u -m tokenizer.train \
    --data-dir "$VLM_PROJECT/staging/tokenizer_source" \
    --output-dir "$VLM_PROJECT/artifacts/tokenizer" \
    --vocab-size 32768 \
    --max-bytes 500000000 \
    --threads 16 \
    --seed 42

echo "========================================"
echo "Tokenizer training completed"
echo "========================================"

ls -lh artifacts/tokenizer/

echo "Finished: $(date)"
