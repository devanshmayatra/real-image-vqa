#!/bin/bash
#SBATCH --job-name=vlm-benchmark
#SBATCH --partition=gpu
#SBATCH --account=data602-class
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:h100:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=192G
#SBATCH --output=logs/benchmark-%j.out
#SBATCH --error=logs/benchmark-%j.err

set -eo pipefail

source "$HOME/vlm_env.sh"

cd "$VLM_PROJECT"

umask 077

BRIDGE="${1:?Missing transfer directory}"
OUTPUT_DIR="${2:?Missing benchmark output directory}"

export BRIDGE
export OUTPUT_DIR

export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
export NCCL_DEBUG=WARN
export PYTHONUNBUFFERED=1

LOCAL=$(mktemp -d \
    "/tmp/vlm-benchmark-${USER}-${SLURM_JOB_ID}-XXXXXX")

export LOCAL
export TMPDIR="$LOCAL"

mkdir -p "$LOCAL/images"
mkdir -p "$LOCAL/pretrained"
mkdir -p "$OUTPUT_DIR"

finish() {
    status=$?

    if [ "$status" -ne 0 ]; then
        echo "$status" > "$BRIDGE/worker.failed"
    fi

    exit "$status"
}

trap finish EXIT

echo "=================================================="
echo "VISUAL CHAT VLM"
echo "VQAv2 benchmark evaluation"
echo "=================================================="

echo "Job: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "Started: $(date)"

nvidia-smi

touch "$BRIDGE/worker.ready"

python -u <<'PY'
import hashlib
import json
import os
import shutil
import time
import zipfile

from pathlib import Path

import torch

project = Path(os.environ["VLM_PROJECT"])
local = Path(os.environ["LOCAL"])
bridge = Path(os.environ["BRIDGE"])

coco = project / "data" / "coco"
destination = local / "images"

if torch.cuda.device_count() != 4:
    raise RuntimeError("Expected four GPUs.")

if not torch.cuda.is_bf16_supported():
    raise RuntimeError("BF16 unavailable.")

if shutil.disk_usage(local).free < 25_000_000_000:
    raise RuntimeError(
        "Insufficient node-local storage."
    )


def load_ids(path):
    data = json.loads(path.read_text())

    if isinstance(data, dict):
        data = data["image_ids"]

    return {int(value) for value in data}


splits = project / "splits"

holdout = load_ids(
    splits / "vqav2_holdout_ids.json"
)

train = load_ids(
    splits / "coco_train_ids.json"
)

dev = load_ids(
    splits / "coco_dev_ids.json"
)

if holdout & (train | dev):
    raise RuntimeError(
        "Benchmark contamination detected."
    )

if len(holdout) != 40504:
    raise RuntimeError(
        "Unexpected benchmark image count."
    )

print(f"Required images: {len(holdout):,}")

extracted = set()

for archive_name in (
    "train2017.zip",
    "val2017.zip",
):
    archive = coco / archive_name

    print(f"Reading {archive}")

    with zipfile.ZipFile(archive) as source:
        for member in source.infolist():
            filename = Path(member.filename)

            if filename.suffix.lower() != ".jpg":
                continue

            if not filename.stem.isdigit():
                continue

            image_id = int(filename.stem)

            if image_id not in holdout:
                continue

            if image_id in extracted:
                continue

            target = (
                destination
                / f"{image_id:012d}.jpg"
            )

            with source.open(member) as src:
                with target.open("wb") as dst:
                    shutil.copyfileobj(src, dst)

            if target.stat().st_size != member.file_size:
                raise RuntimeError(
                    f"Image extraction failed: {image_id}"
                )

            extracted.add(image_id)

            if len(extracted) % 5000 == 0:
                print(
                    f"Extracted {len(extracted):,}"
                    f"/{len(holdout):,}"
                )

missing = holdout - extracted

if missing:
    raise RuntimeError(
        f"Missing benchmark images: {len(missing)}"
    )

print("All benchmark images extracted.")

manifest_path = (
    bridge / "pretrained" / "manifest.json"
)

deadline = time.monotonic() + 3600

while not manifest_path.exists():
    if (bridge / "relay.failed").exists():
        raise RuntimeError(
            "Checkpoint staging failed."
        )

    if time.monotonic() > deadline:
        raise TimeoutError(
            "Waiting for benchmark weights."
        )

    time.sleep(5)

manifest = json.loads(
    manifest_path.read_text()
)

metadata = manifest["vlm.pt"]

source = bridge / "pretrained" / "vlm.pt"
target = local / "pretrained" / "vlm.pt"

shutil.copyfile(source, target)

if target.stat().st_size != metadata["bytes"]:
    raise RuntimeError(
        "Benchmark checkpoint size mismatch."
    )

digest = hashlib.sha256()

with target.open("rb") as file:
    for chunk in iter(
        lambda: file.read(8 * 1024 * 1024),
        b"",
    ):
        digest.update(chunk)

if digest.hexdigest() != metadata["sha256"]:
    raise RuntimeError(
        "Benchmark checkpoint checksum mismatch."
    )

(bridge / "pretrained.received").touch()

print("Benchmark checkpoint verified.")
PY

echo "=================================================="
echo "Starting distributed VQAv2 evaluation"
echo "=================================================="

python -u -m torch.distributed.run \
    --standalone \
    --nnodes=1 \
    --nproc-per-node=4 \
    --module evaluation.run_benchmark \
    --model-size 1b \
    --checkpoint "$LOCAL/pretrained/vlm.pt" \
    --image-dir "$LOCAL/images" \
    --manifest data/manifests/vqav2_benchmark.jsonl \
    --tokenizer-dir artifacts/tokenizer \
    --output-dir "$OUTPUT_DIR" \
    --batch-size 16 \
    --workers 4 \
    --max-new-tokens 32 \
    --disable-cudnn

test -s "$OUTPUT_DIR/benchmark.json"

test -s "$OUTPUT_DIR/vqav2_predictions.json"

touch "$BRIDGE/worker.complete"

echo "=================================================="
echo "Benchmark evaluation completed"
echo "Finished: $(date)"
echo "=================================================="

ls -lh "$OUTPUT_DIR"
