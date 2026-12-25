#!/bin/bash
#SBATCH --job-name=vlm-metadata
#SBATCH --partition=standard
#SBATCH --account=data602-class
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/metadata-%j.out

set -eo pipefail

source "$HOME/vlm_env.sh"

cd "$VLM_PROJECT"

export OMP_NUM_THREADS=4

echo "========================================"
echo "Preparing VLM dataset metadata"
echo "========================================"

mkdir -p splits
mkdir -p data/manifests

echo "Building benchmark holdout"

python -u -m datasets.build_holdout \
    --coco-instances \
    data/coco/annotations/instances_train2017.json \
    --vqa-val-questions \
    data/vqav2/v2_OpenEnded_mscoco_val2014_questions.json \
    --output-dir splits \
    --dev-images 2000 \
    --seed 42

echo "Preparing VQAv2 training manifest"

python -u -m datasets.prepare_vqa \
    --source vqav2 \
    --questions \
    data/vqav2/v2_OpenEnded_mscoco_train2014_questions.json \
    --annotations \
    data/vqav2/v2_mscoco_train2014_annotations.json \
    --include-ids splits/coco_train_ids.json \
    --exclude-ids splits/vqav2_holdout_ids.json \
    --output data/manifests/vqav2_train.jsonl

echo "Preparing VQAv2 development manifest"

python -u -m datasets.prepare_vqa \
    --source vqav2 \
    --questions \
    data/vqav2/v2_OpenEnded_mscoco_train2014_questions.json \
    --annotations \
    data/vqav2/v2_mscoco_train2014_annotations.json \
    --include-ids splits/coco_dev_ids.json \
    --exclude-ids splits/vqav2_holdout_ids.json \
    --output data/manifests/vqav2_dev.jsonl

echo "Preparing reserved VQAv2 benchmark"

python -u -m datasets.prepare_vqa \
    --source vqav2 \
    --questions \
    data/vqav2/v2_OpenEnded_mscoco_val2014_questions.json \
    --annotations \
    data/vqav2/v2_mscoco_val2014_annotations.json \
    --output data/manifests/vqav2_benchmark.jsonl

echo "Preparing training preference pairs"

python -u -m datasets.prepare_preferences \
    --input data/manifests/vqav2_train.jsonl \
    --output data/manifests/preferences_train.jsonl \
    --max-pairs 50000 \
    --seed 42

echo "Preparing validation preference pairs"

python -u -m datasets.prepare_preferences \
    --input data/manifests/vqav2_dev.jsonl \
    --output data/manifests/preferences_dev.jsonl \
    --max-pairs 4000 \
    --seed 43

echo "========================================"
echo "Dataset preparation complete"
echo "========================================"

wc -l data/manifests/*.jsonl

ls -lh splits/
ls -lh data/manifests/
