#!/bin/bash
#SBATCH --job-name=vlm-language
#SBATCH --partition=gpu
#SBATCH --account=data602-class
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:h100:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=192G
#SBATCH --output=logs/language-%j.out
#SBATCH --error=logs/language-%j.err
#SBATCH --signal=B:USR1@900

set -eo pipefail

source "$HOME/vlm_env.sh"

cd "$VLM_PROJECT"

umask 077

BRIDGE="${1:?Missing transfer directory}"
RUN_DIR="${2:?Missing persistent run directory}"
MAX_HOURS="${3:?Missing training time budget}"

export BRIDGE
export RUN_DIR
export MAX_HOURS

export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
export NCCL_DEBUG=WARN
export PYTHONUNBUFFERED=1

export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:256

LOCAL=$(mktemp -d \
    "/tmp/vlm-language-${USER}-${SLURM_JOB_ID}-XXXXXX")

export LOCAL
export TMPDIR="$LOCAL"

RUN_DIR="$LOCAL/language_run"
export RUN_DIR

mkdir -p "$LOCAL/tokenized"
mkdir -p "$RUN_DIR"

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

trap 'echo "Slurm time warning received at $(date)"' USR1

echo "=================================================="
echo "VISUAL CHAT VLM"
echo "Stage: Language pretraining"
echo "=================================================="

echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "Start time: $(date)"
echo "Training budget: $MAX_HOURS hours"
echo "Run directory: $RUN_DIR"
echo "Local directory: $LOCAL"

echo "=================================================="
echo "GPU allocation"
echo "=================================================="

nvidia-smi

python -u <<'PY'
import torch
import shutil
import os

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

free = shutil.disk_usage(os.environ["LOCAL"]).free

print(f"Local storage available: {free / 1e9:.2f} GB")

if free < 85_000_000_000:
    raise RuntimeError(
        "Insufficient local token storage."
    )

print("Hardware allocation verified.")
PY

echo "=================================================="
echo "Receiving tokenized dataset"
echo "=================================================="

touch "$BRIDGE/worker.ready"

python -u -m datasets.staging receive \
    --buffer "$BRIDGE/incoming" \
    --local "$LOCAL/tokenized" \
    --timeout 7200

test -s "$LOCAL/tokenized/manifest.json"

echo "Dataset received."

du -sh "$LOCAL/tokenized"

touch "$BRIDGE/dataset.received"

echo "=================================================="
echo "Validating tokenized corpus"
echo "=================================================="

python -u <<'PY'
import json
import os
import hashlib

from pathlib import Path

root = Path(os.environ["LOCAL"]) / "tokenized"

manifest = json.loads(
    (root / "manifest.json").read_text()
)

tokenizer_path = Path(
    "artifacts/tokenizer/tokenizer.json"
)

tokenizer_hash = hashlib.sha256(
    tokenizer_path.read_bytes()
).hexdigest()

if manifest["tokenizer_sha256"] != tokenizer_hash:
    raise RuntimeError(
        "Dataset and tokenizer hashes differ."
    )

if manifest["vocab_size"] != 32768:
    raise RuntimeError("Unexpected vocabulary size.")

train_tokens = manifest["train"]["total_tokens"]
val_tokens = manifest["val"]["total_tokens"]

print(f"Training tokens: {train_tokens:,}")
print(f"Validation tokens: {val_tokens:,}")

if train_tokens < 17_618_135_040:
    raise RuntimeError("Incomplete training corpus.")

if val_tokens < 5_000_000:
    raise RuntimeError("Incomplete validation corpus.")

for split in ("train", "val"):
    for shard in manifest[split]["shards"]:
        path = root / shard["file"]

        if not path.is_file():
            raise FileNotFoundError(path)

        if path.stat().st_size != shard["bytes"]:
            raise RuntimeError(
                f"Invalid shard size: {path}"
            )

print("Corpus validation completed.")
PY

echo "=================================================="
echo "Starting GPU monitoring"
echo "=================================================="

nvidia-smi \
    --query-gpu=timestamp,index,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw \
    --format=csv \
    -l 60 \
    > "logs/language-gpu-${SLURM_JOB_ID}.csv" &

MONITOR_PID=$!

if [ -z "${SLURM_JOB_END_TIME:-}" ]; then
    echo "Missing Slurm job deadline."
    exit 1
fi

DEADLINE=$((SLURM_JOB_END_TIME - 1200))

if [ "$DEADLINE" -le "$(date +%s)" ]; then
    echo "Insufficient remaining allocation time."
    exit 1
fi

echo "=================================================="
echo "Starting distributed language pretraining"
echo "=================================================="

echo "Model: 1B configuration"
echo "Language parameters: 880,906,752"
echo "Precision: BF16"
echo "World size: 4"
echo "Sequence length: 2048"
echo "Microbatch: 4"
echo "Global batch tokens: 524288"
echo "Gradient accumulation: 16"
echo "Target tokens: 17618135040"

touch "$BRIDGE/training.started"

python -u slurm/checkpoint_relay.py worker "$BRIDGE" "$RUN_DIR" \
    python -u -m torch.distributed.run \
    --standalone \
    --nnodes=1 \
    --nproc-per-node=4 \
    --module training.train_language \
    --model-size 1b \
    --data-dir "$LOCAL/tokenized" \
    --run-dir "$RUN_DIR" \
    --target-tokens 17618135040 \
    --seq-len 2048 \
    --batch-size 4 \
    --global-batch-tokens 524288 \
    --workers 4 \
    --lr 0.0003 \
    --weight-decay 0.1 \
    --warmup-ratio 0.03 \
    --min-lr-ratio 0.1 \
    --max-grad-norm 1.0 \
    --eval-every 500 \
    --eval-batches 32 \
    --log-every 10 \
    --checkpoint-minutes 30 \
    --max-hours "$MAX_HOURS" \
    --deadline-unix "$DEADLINE" \
    --seed 42 \
    --disable-cudnn

echo "=================================================="
echo "Training process exited successfully"
echo "=================================================="

if [ -f "$RUN_DIR/status.json" ]; then
    cat "$RUN_DIR/status.json"
fi

ls -lh "$RUN_DIR"

touch "$BRIDGE/worker.complete"

echo "Finished: $(date)"
