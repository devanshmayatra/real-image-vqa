#!/bin/bash
#SBATCH --job-name=vlm-vision
#SBATCH --partition=gpu
#SBATCH --account=data602-class
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:h100:4
#SBATCH --cpus-per-task=40
#SBATCH --mem=192G
#SBATCH --output=logs/vision-%j.out
#SBATCH --error=logs/vision-%j.err

set -eo pipefail

source "$HOME/vlm_env.sh"

cd "$VLM_PROJECT"

umask 077

BRIDGE="${1:?Missing checkpoint transfer directory}"
MAX_HOURS="${2:?Missing training time budget}"

export BRIDGE
export MAX_HOURS

export OMP_NUM_THREADS=3
export MKL_NUM_THREADS=3
export OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
export NCCL_DEBUG=WARN
export PYTHONUNBUFFERED=1

export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:256

LOCAL=$(mktemp -d \
    "/tmp/vlm-vision-${USER}-${SLURM_JOB_ID}-XXXXXX")

export LOCAL
export TMPDIR="$LOCAL"

RUN_DIR="$LOCAL/vision_run"
COCO_LOCAL="$LOCAL/coco"

export RUN_DIR
export COCO_LOCAL

mkdir -p "$RUN_DIR"
mkdir -p "$COCO_LOCAL/train2017"
mkdir -p "$COCO_LOCAL/annotations"

finish() {
    status=$?

    if [ "$status" -ne 0 ]; then
        echo "$status" > "$BRIDGE/worker.failed"
    fi

    if [ -n "${MONITOR_PID:-}" ]; then
        kill "$MONITOR_PID" 2>/dev/null || true
    fi

    exit "$status"
}

trap finish EXIT

echo "=================================================="
echo "VISUAL CHAT VLM"
echo "Stage: Vision pretraining"
echo "=================================================="

echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "Started: $(date)"
echo "Local directory: $LOCAL"

nvidia-smi

python -u <<'PY'
import os
import shutil

import torch

print("PyTorch:", torch.__version__)
print("CUDA:", torch.version.cuda)
print("Visible GPUs:", torch.cuda.device_count())

if torch.cuda.device_count() != 4:
    raise RuntimeError("Expected four GPUs.")

for index in range(4):
    properties = torch.cuda.get_device_properties(index)

    print(
        f"GPU {index}: {properties.name} | "
        f"{properties.total_memory / 2**30:.2f} GiB"
    )

    if "H100" not in properties.name:
        raise RuntimeError("Expected H100 GPUs.")

if not torch.cuda.is_bf16_supported():
    raise RuntimeError("BF16 unavailable.")

available = shutil.disk_usage(
    os.environ["LOCAL"]
).free

print(f"Available storage: {available / 1e9:.2f} GB")

if available < 35_000_000_000:
    raise RuntimeError(
        "Insufficient local storage."
    )

print("Hardware allocation verified.")
PY

echo "=================================================="
echo "Preparing COCO training data"
echo "=================================================="

python -u <<'PY'
import json
import os
import shutil
import zipfile

from pathlib import Path

project = Path(os.environ["VLM_PROJECT"])
destination = Path(os.environ["COCO_LOCAL"])

source = project / "data" / "coco"

archive = source / "train2017.zip"

annotation = (
    source
    / "annotations"
    / "instances_train2017.json"
)

splits = project / "splits"


def load_ids(path):
    data = json.loads(path.read_text())

    if isinstance(data, dict):
        data = data["image_ids"]

    return {int(value) for value in data}


train_ids = load_ids(
    splits / "coco_train_ids.json"
)

dev_ids = load_ids(
    splits / "coco_dev_ids.json"
)

holdout_ids = load_ids(
    splits / "vqav2_holdout_ids.json"
)

print(f"Training IDs: {len(train_ids):,}")
print(f"Development IDs: {len(dev_ids):,}")
print(f"Benchmark IDs: {len(holdout_ids):,}")

if not train_ids or not dev_ids:
    raise RuntimeError("Empty dataset split.")

if train_ids & dev_ids:
    raise RuntimeError(
        "Training and development overlap."
    )

if train_ids & holdout_ids:
    raise RuntimeError(
        "Training and benchmark overlap."
    )

if dev_ids & holdout_ids:
    raise RuntimeError(
        "Development and benchmark overlap."
    )

if not archive.is_file():
    raise FileNotFoundError(archive)

if not annotation.is_file():
    raise FileNotFoundError(annotation)

print("Benchmark holdout verified.")

shutil.copyfile(
    annotation,
    destination
    / "annotations"
    / "instances_train2017.json",
)

required_ids = train_ids | dev_ids

image_root = destination / "train2017"

extracted = set()

with zipfile.ZipFile(archive) as dataset:
    for member in dataset.infolist():
        filename = Path(member.filename)

        if filename.suffix.lower() != ".jpg":
            continue

        if not filename.stem.isdigit():
            continue

        image_id = int(filename.stem)

        if image_id not in required_ids:
            continue

        if image_id in extracted:
            raise RuntimeError(
                f"Duplicate image ID: {image_id}"
            )

        output = image_root / filename.name

        with dataset.open(member) as src:
            with output.open("wb") as dst:
                shutil.copyfileobj(src, dst)

        if output.stat().st_size != member.file_size:
            raise RuntimeError(
                f"Image size mismatch: {filename.name}"
            )

        extracted.add(image_id)

        if len(extracted) % 5000 == 0:
            print(
                f"Extracted {len(extracted):,}"
                f"/{len(required_ids):,}"
            )

missing = required_ids - extracted

if missing:
    raise RuntimeError(
        f"Missing {len(missing)} COCO images. "
        f"Examples: {sorted(missing)[:10]}"
    )

print(f"Extracted images: {len(extracted):,}")
print("COCO extraction completed.")
PY

du -sh "$COCO_LOCAL"

touch "$BRIDGE/worker.ready"

echo "=================================================="
echo "Starting GPU monitoring"
echo "=================================================="

nvidia-smi \
    --query-gpu=timestamp,index,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw \
    --format=csv \
    -l 60 \
    > "logs/vision-gpu-${SLURM_JOB_ID}.csv" &

MONITOR_PID=$!

if [ -z "${SLURM_JOB_END_TIME:-}" ]; then
    echo "Missing Slurm job deadline."
    exit 1
fi

DEADLINE=$((SLURM_JOB_END_TIME - 1200))

if [ "$DEADLINE" -le "$(date +%s)" ]; then
    echo "Insufficient remaining training time."
    exit 1
fi

echo "=================================================="
echo "Starting distributed vision pretraining"
echo "=================================================="

echo "Model configuration: 1B"
echo "Vision encoder parameters: 114,037,248"
echo "Resolution: 224x224"
echo "Batch size per GPU: 64"
echo "Global batch size: 512"
echo "Epochs: 30"
echo "Precision: BF16"

touch "$BRIDGE/training.started"

python -u slurm/checkpoint_relay.py worker \
    "$BRIDGE" \
    "$RUN_DIR" \
    python -u -m torch.distributed.run \
    --standalone \
    --nnodes=1 \
    --nproc-per-node=4 \
    --module training.train_vision \
    --model-size 1b \
    --coco-root "$COCO_LOCAL" \
    --run-dir "$RUN_DIR" \
    --exclude-ids splits/vqav2_holdout_ids.json \
    --train-ids splits/coco_train_ids.json \
    --val-ids splits/coco_dev_ids.json \
    --epochs 30 \
    --batch-size 64 \
    --accumulation-steps 2 \
    --workers 6 \
    --lr 0.0003 \
    --image-size 224 \
    --max-hours "$MAX_HOURS" \
    --deadline-unix "$DEADLINE" \
    --checkpoint-minutes 30 \
    --log-every 20 \
    --disable-cudnn

echo "=================================================="
echo "Vision training process exited successfully"
echo "=================================================="

if [ -f "$RUN_DIR/status.json" ]; then
    cat "$RUN_DIR/status.json"
fi

ls -lh "$RUN_DIR"

touch "$BRIDGE/worker.complete"

echo "Finished: $(date)"
