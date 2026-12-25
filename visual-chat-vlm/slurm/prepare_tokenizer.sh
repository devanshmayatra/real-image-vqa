#!/bin/bash

set -eo pipefail

source "$HOME/vlm_env.sh"

cd "$VLM_PROJECT"

export SOURCE_DIR="$VLM_ARCHIVE_ROOT/raw/fineweb"
export TARGET_DIR="$VLM_PROJECT/staging/tokenizer_source"

mkdir -p "$TARGET_DIR"

python -u - <<'PY'
import os
import json
import time
import shutil
import hashlib

from pathlib import Path

source = Path(os.environ["SOURCE_DIR"])
target = Path(os.environ["TARGET_DIR"])

manifest_path = source / "download_manifest.json"

required_files = 4


def checksum(path):
    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(
            lambda: file.read(8 * 1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


while True:
    if manifest_path.exists():
        manifest = json.loads(
            manifest_path.read_text()
        )

        files = manifest["files"]

        print(
            f"Completed Parquet files: "
            f"{len(files)}/{required_files}",
            flush=True,
        )

        if len(files) >= required_files:
            break

    time.sleep(30)


selected = list(files.items())[:required_files]

for relative_path, metadata in selected:
    src = source / relative_path
    dst = target / Path(relative_path).name

    if dst.exists():
        if checksum(dst) == metadata["sha256"]:
            print(f"Already staged: {dst.name}")
            continue

    temporary = dst.with_suffix(".parquet.tmp")

    print(f"Staging {src.name}", flush=True)

    shutil.copyfile(src, temporary)

    if checksum(temporary) != metadata["sha256"]:
        raise RuntimeError(
            f"Checksum mismatch: {src.name}"
        )

    temporary.replace(dst)

    print(f"Verified {dst.name}", flush=True)

print("Tokenizer source data ready.")
PY

sbatch slurm/train_tokenizer.sbatch
