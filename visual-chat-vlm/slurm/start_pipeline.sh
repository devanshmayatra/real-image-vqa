#!/bin/bash

set -eo pipefail

source "$HOME/vlm_env.sh"

cd "$VLM_PROJECT"

umask 077

mkdir -p logs reports staging

DEADLINE="${1:?Specify project deadline}"
AFS_UNTIL="${2:?Specify credential expiration}"

echo "=================================================="
echo "VISUAL CHAT VLM"
echo "AUTONOMOUS TRAINING PIPELINE"
echo "=================================================="

echo "Project: $VLM_PROJECT"
echo "Project deadline: $DEADLINE"
echo "Credential deadline: $AFS_UNTIL"
echo "Started: $(date)"

echo "Validating Python files..."

python -m compileall -q \
    configs \
    datasets \
    models \
    tokenizer \
    training \
    evaluation \
    slurm

echo "Validating Slurm workers..."

for file in slurm/*.sbatch
do
    bash -n "$file"
done

echo "Checking persistent archive access..."

python - <<'PY'
import os
import tempfile

from pathlib import Path

root = Path(os.environ["VLM_ARCHIVE_ROOT"])

with tempfile.NamedTemporaryFile(
    dir=root,
    prefix="pipeline_access_",
) as file:
    file.write(b"Archive access verified")
    file.flush()
    os.fsync(file.fileno())

print("Persistent archive accessible.")
PY

echo "Starting master coordinator..."

python -u slurm/master_pipeline.py \
    --submit \
    --deadline "$DEADLINE" \
    --afs-until "$AFS_UNTIL"

echo "Checking pipeline completion..."

if python - <<'PY'
import json

from pathlib import Path
from configs.pipeline import STAGES

path = Path("logs/pipeline_state.json")

if not path.exists():
    raise SystemExit(1)

state = json.loads(path.read_text())

completed = set(state["completed"])

expected = {stage.name for stage in STAGES}

raise SystemExit(
    0 if expected <= completed else 1
)
PY
then
    echo "All stages completed."
    echo "Final model ready for export."
    echo "Run export on an allocated CPU node using staged weights."

    touch logs/pipeline.complete
else
    echo "Pipeline paused."
    echo "Check budget, training state and credentials."
fi

echo "Finished: $(date)"
