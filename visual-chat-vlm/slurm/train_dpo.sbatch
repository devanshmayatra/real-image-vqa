#!/bin/bash
#SBATCH --job-name=vlm-dpo
#SBATCH --partition=gpu
#SBATCH --account=data602-class
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:h100:4
#SBATCH --cpus-per-task=40
#SBATCH --mem=192G
#SBATCH --output=logs/dpo-%j.out
#SBATCH --error=logs/dpo-%j.err

set -eo pipefail

source "$HOME/vlm_env.sh"

cd "$VLM_PROJECT"

umask 077

BRIDGE="${1:?Missing checkpoint transfer directory}"
MAX_HOURS="${2:?Missing training time budget}"

export BRIDGE
export MAX_HOURS


STAGE="dpo"
export STAGE

TRAIN_MANIFEST="$VLM_PROJECT/data/manifests/preferences_train.jsonl"
VAL_MANIFEST="$VLM_PROJECT/data/manifests/preferences_dev.jsonl"

export TRAIN_MANIFEST
export VAL_MANIFEST

test -s "$TRAIN_MANIFEST"
test -s "$VAL_MANIFEST"

echo "Preference dataset sizes"

wc -l "$TRAIN_MANIFEST" "$VAL_MANIFEST"



export OMP_NUM_THREADS=3
export MKL_NUM_THREADS=3
export OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
export NCCL_DEBUG=WARN
export PYTHONUNBUFFERED=1

export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:256

LOCAL=$(mktemp -d \
    "/tmp/vlm-dpo-${USER}-${SLURM_JOB_ID}-XXXXXX")

export LOCAL
export TMPDIR="$LOCAL"

RUN_DIR="$LOCAL/dpo_run"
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
echo "Stage: Direct Preference Optimization"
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

if available < 85_000_000_000:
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

echo "Copying COCO caption annotations"

cp "$VLM_PROJECT/data/coco/annotations/captions_train2017.json" \
   "$COCO_LOCAL/annotations/captions_train2017.json"

test -s "$COCO_LOCAL/annotations/captions_train2017.json"

du -sh "$COCO_LOCAL"


touch "$BRIDGE/worker.ready"

echo "=================================================="
echo "Starting GPU monitoring"
echo "=================================================="

nvidia-smi \
    --query-gpu=timestamp,index,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw \
    --format=csv \
    -l 60 \
    > "logs/dpo-gpu-${SLURM_JOB_ID}.csv" &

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
echo "Starting distributed preference optimization"
echo "=================================================="

echo "Stage: $STAGE"
echo "Model configuration: 1B"
echo "World size: 4"
echo "Precision: BF16"

mkdir -p "$LOCAL/pretrained"

echo "Waiting for pretrained components"

python -u <<'PY'
import hashlib
import json
import os
import shutil
import time

from pathlib import Path

bridge = Path(os.environ["BRIDGE"])
local = Path(os.environ["LOCAL"])
stage = os.environ["STAGE"]

source = bridge / "pretrained"

destination = local / "pretrained"

manifest_path = source / "manifest.json"

deadline = time.monotonic() + 3600

while not manifest_path.exists():
    if (bridge / "relay.failed").exists():
        raise RuntimeError(
            "Pretrained checkpoint transfer failed."
        )

    if time.monotonic() > deadline:
        raise TimeoutError(
            "Waiting for pretrained checkpoints."
        )

    time.sleep(5)

manifest = json.loads(
    manifest_path.read_text()
)

required = (
    ["language.pt", "vision.pt"]
    if stage == "alignment"
    else ["vlm.pt"]
)

for name in required:
    metadata = manifest[name]

    src = source / name
    dst = destination / name

    if not src.is_file():
        raise FileNotFoundError(src)

    if src.stat().st_size != metadata["bytes"]:
        raise RuntimeError(
            f"Invalid checkpoint size: {name}"
        )

    shutil.copyfile(src, dst)

    digest = hashlib.sha256()

    with dst.open("rb") as file:
        for chunk in iter(
            lambda: file.read(8 * 1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    if digest.hexdigest() != metadata["sha256"]:
        raise RuntimeError(
            f"Checkpoint checksum mismatch: {name}"
        )

    print(
        f"Verified {name}: "
        f"{dst.stat().st_size / 1e9:.3f} GB"
    )

(bridge / "pretrained.received").touch()

print("Pretrained component transfer complete.")
PY


echo "=================================================="
echo "Direct Preference Optimization"
echo "=================================================="

echo "Model: Visual Chat VLM 1B"
echo "World size: 4"
echo "Precision: BF16"
echo "Learning rate: 1e-6"
echo "Beta: 0.1"
echo "Global batch: 128"
echo "Epochs: 1"

test -s "$LOCAL/pretrained/vlm.pt"

echo "Validating preference manifests"

python -u <<'PY'
import json
import os

from pathlib import Path

image_root = (
    Path(os.environ["COCO_LOCAL"])
    / "train2017"
)


def load_ids(path):
    data = json.loads(
        Path(path).read_text()
    )

    if isinstance(data, dict):
        data = data["image_ids"]

    return {int(x) for x in data}


train_ids = load_ids(
    "splits/coco_train_ids.json"
)

dev_ids = load_ids(
    "splits/coco_dev_ids.json"
)

holdout = load_ids(
    "splits/vqav2_holdout_ids.json"
)

for split, path, allowed in (
    (
        "train",
        Path(os.environ["TRAIN_MANIFEST"]),
        train_ids,
    ),
    (
        "dev",
        Path(os.environ["VAL_MANIFEST"]),
        dev_ids,
    ),
):
    count = 0

    with path.open(encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue

            record = json.loads(line)

            filename = Path(record["image"])

            if filename.name != str(filename):
                raise ValueError(
                    f"Unexpected image path: {filename}"
                )

            image_id = int(filename.stem)

            if image_id in holdout:
                raise RuntimeError(
                    "Benchmark contamination."
                )

            if image_id not in allowed:
                raise RuntimeError(
                    f"Invalid {split} image ID: {image_id}"
                )

            image_path = image_root / filename

            if not image_path.is_file():
                raise FileNotFoundError(image_path)

            count += 1

    if not count:
        raise RuntimeError(
            f"Empty {split} preference dataset."
        )

    print(
        f"Verified {split} preference images: {count:,}"
    )

print("Preference image validation complete.")
PY

if [ "$DEADLINE" -le "$(date +%s)" ]; then
    echo "Insufficient remaining training time."
    exit 1
fi

echo "Launching distributed DPO trainer"

touch "$BRIDGE/training.started"

python -u slurm/checkpoint_relay.py worker \
    "$BRIDGE" \
    "$RUN_DIR" \
    python -u -m torch.distributed.run \
    --standalone \
    --nnodes=1 \
    --nproc-per-node=4 \
    --module training.train_dpo \
    --model-size 1b \
    --checkpoint "$LOCAL/pretrained/vlm.pt" \
    --tokenizer-dir "$VLM_PROJECT/artifacts/tokenizer" \
    --train-manifest "$TRAIN_MANIFEST" \
    --val-manifest "$VAL_MANIFEST" \
    --train-images "$COCO_LOCAL/train2017" \
    --val-images "$COCO_LOCAL/train2017" \
    --run-dir "$RUN_DIR" \
    --epochs 1 \
    --batch-size 2 \
    --accumulation-steps 16 \
    --lr 0.000001 \
    --beta 0.1 \
    --sft-weight 0.0 \
    --workers 4 \
    --checkpoint-minutes 30 \
    --log-every 10 \
    --max-hours "$MAX_HOURS" \
    --deadline-unix "$DEADLINE" \
    --disable-cudnn

echo "=================================================="
echo "Preference training process finished"
echo "=================================================="

if [ -f "$RUN_DIR/status.json" ]; then
    cat "$RUN_DIR/status.json"
fi

ls -lh "$RUN_DIR"

touch "$BRIDGE/worker.complete"

echo "Finished: $(date)"
