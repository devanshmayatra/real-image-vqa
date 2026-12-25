#!/bin/bash
#SBATCH --job-name=vlm-tokenize
#SBATCH --partition=standard
#SBATCH --account=data602-class
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=18:00:00
#SBATCH --output=logs/tokenize-language-%j.out

set -eo pipefail

source "$HOME/vlm_env.sh"

cd "$VLM_PROJECT"

umask 077

BRIDGE="${1:?Missing transfer directory}"

LOCAL=$(mktemp -d "/tmp/vlm-${USER}-${SLURM_JOB_ID}-XXXXXX")

export BRIDGE LOCAL
export TMPDIR="$LOCAL"
export TOKENIZERS_PARALLELISM=true
export RAYON_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

finish() {
    status=$?

    if [ "$status" -ne 0 ]; then
        echo "$status" > "$BRIDGE/worker.failed"
    fi

    exit "$status"
}

trap finish EXIT

mkdir -p "$LOCAL/raw"
mkdir -p "$LOCAL/tokenized"

echo "========================================"
echo "Visual Chat VLM | Language preparation"
echo "========================================"
echo "Job: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "CPU cores: $SLURM_CPUS_PER_TASK"
echo "Local storage: $LOCAL"
echo "Started: $(date)"

df -h "$LOCAL"

python -u <<'PY'
import hashlib
import json
import os
import shutil
import time
from pathlib import Path

bridge = Path(os.environ["BRIDGE"])
local = Path(os.environ["LOCAL"])

records = json.loads(
    (bridge / "sources.json").read_text()
)

required = (
    sum(row["bytes"] for row in records)
    + 45_000_000_000
)

available = shutil.disk_usage(local).free

print(f"Required storage: {required / 1e9:.2f} GB")
print(f"Available storage: {available / 1e9:.2f} GB")

if available < required:
    raise RuntimeError("Insufficient node-local storage")

(bridge / "worker.ready").touch()

for index, record in enumerate(records):
    incoming = bridge / "incoming.parquet"

    deadline = time.monotonic() + 1800

    while not incoming.exists():
        if (bridge / "sender.failed").exists():
            raise RuntimeError("Login transfer failed")

        if time.monotonic() > deadline:
            raise TimeoutError("Waiting for Parquet file")

        time.sleep(2)

    destination = local / "raw" / record["name"]

    digest = hashlib.sha256()
    size = 0

    with incoming.open("rb") as source:
        with destination.open("wb") as output:
            while True:
                chunk = source.read(8 * 1024 * 1024)

                if not chunk:
                    break

                output.write(chunk)
                digest.update(chunk)
                size += len(chunk)

    if size != record["bytes"]:
        raise RuntimeError(
            f"Size mismatch: {destination.name}"
        )

    if digest.hexdigest() != record["sha256"]:
        raise RuntimeError(
            f"Checksum mismatch: {destination.name}"
        )

    incoming.unlink()

    print(
        f"[{index + 1}/{len(records)}] "
        f"Verified {destination.name}"
    )

print("All source files received and verified.")

(bridge / "raw.complete").touch()
PY

echo "========================================"
echo "Starting parallel BPE tokenization"
echo "========================================"

python -u -m datasets.prepare_text \
    --data-dir "$LOCAL/raw" \
    --tokenizer-dir "$VLM_PROJECT/artifacts/tokenizer" \
    --output-dir "$LOCAL/tokenized" \
    --target-tokens 17618135040 \
    --val-tokens 5000000 \
    --shard-size 100000000 \
    --batch-size 2048 \
    --threads 16 \
    --seed 42

echo "Tokenization completed."

du -sh "$LOCAL/tokenized"

test -s "$LOCAL/tokenized/manifest.json"

touch "$BRIDGE/tokenization.complete"

echo "========================================"
echo "Transferring tokenized shards to archive"
echo "========================================"

python -u -m datasets.staging send \
    --archive "$LOCAL/tokenized" \
    --buffer "$BRIDGE/outgoing" \
    --timeout 7200

touch "$BRIDGE/worker.complete"

echo "========================================"
echo "Language corpus preparation completed"
echo "Finished: $(date)"
echo "========================================"
