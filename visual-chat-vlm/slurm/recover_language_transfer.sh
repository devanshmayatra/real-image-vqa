#!/bin/bash

set -eo pipefail

source "$HOME/vlm_env.sh"

cd "$VLM_PROJECT"

BRIDGE=$(cat logs/language_bridge.path)

ARCHIVE="$VLM_ARCHIVE_ROOT/tokenized/fineweb_17b_v1"

ORIGINAL_PID=3251547

exec 9>"$BRIDGE/recovery.lock"

flock -n 9 || {
    echo "Recovery monitor already running."
    exit 1
}

echo "========================================"
echo "Language transfer recovery monitor"
echo "========================================"

echo "Bridge: $BRIDGE"
echo "Archive: $ARCHIVE"
echo "Original coordinator: $ORIGINAL_PID"

echo "Waiting for tokenization..."

while [ ! -f "$BRIDGE/tokenization.complete" ]
do
    if [ -f "$BRIDGE/worker.failed" ]; then
        echo "CPU worker failed."
        exit 1
    fi

    sleep 15
done

echo "Tokenization completed."

while kill -0 "$ORIGINAL_PID" 2>/dev/null
do
    if [ -f "$ARCHIVE/manifest.json" ] &&
       [ -f "$BRIDGE/outgoing/sender.complete" ]; then
        break
    fi

    sleep 10
done

if [ -f "$ARCHIVE/manifest.json" ] &&
   [ -f "$BRIDGE/outgoing/sender.complete" ]; then

    echo "Original transfer completed."

else

    echo "Original coordinator exited."
    echo "Checking for active receiver..."

    if pgrep -u "$USER" -af 'datasets.staging receive' |
       grep -Fq "$BRIDGE/outgoing"; then
        echo "An existing receiver is still active."
        echo "Leaving it untouched."
        exit 1
    fi

    echo "Starting recovery receiver."

    python -u -m datasets.staging receive \
        --buffer "$BRIDGE/outgoing" \
        --local "$ARCHIVE" \
        --timeout 7200

fi

echo "Validating archived corpus..."

python -u slurm/launch_language.py

echo "========================================"
echo "ARCHIVE VALIDATION COMPLETE"
echo "========================================"
