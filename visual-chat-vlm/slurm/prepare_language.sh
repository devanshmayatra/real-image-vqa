#!/bin/bash

set -eo pipefail

source "$HOME/vlm_env.sh"

cd "$VLM_PROJECT"

umask 077

mkdir -p staging logs

python -u <<'PY'
import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

project = Path(os.environ["VLM_PROJECT"])
archive = Path(os.environ["VLM_ARCHIVE_ROOT"])

raw = archive / "raw" / "fineweb"
manifest_path = raw / "download_manifest.json"

destination = archive / "tokenized" / "fineweb_17b_v1"

expected_files = 50

if (destination / "manifest.json").exists():
    raise RuntimeError(
        "A completed tokenized archive already exists."
    )

if destination.exists() and any(destination.iterdir()):
    raise RuntimeError(
        "Partial archive exists. Inspect before restarting."
    )

print("=" * 60)
print("Waiting for FineWeb-Edu download")
print("=" * 60)

deadline = time.monotonic() + 12 * 3600
previous = -1

while True:
    if time.monotonic() > deadline:
        raise TimeoutError("FineWeb download timed out")

    if not manifest_path.exists():
        time.sleep(30)
        continue

    try:
        manifest = json.loads(manifest_path.read_text())
    except json.JSONDecodeError:
        time.sleep(10)
        continue

    files = manifest["files"]

    if len(files) != previous:
        print(f"Downloaded files: {len(files)}/{expected_files}")
        previous = len(files)

    if len(files) >= expected_files:
        break

    time.sleep(30)

if len(files) != expected_files:
    raise RuntimeError("Unexpected source file count")

if manifest["repository"] != "HuggingFaceFW/fineweb-edu":
    raise RuntimeError("Unexpected dataset repository")

if manifest["subset"] != "sample/100BT":
    raise RuntimeError("Unexpected dataset subset")

records = []
sources = []

for filename, metadata in files.items():
    source = raw / filename

    if not source.is_file():
        source = raw / Path(filename).name

    if not source.is_file():
        matches = list(raw.rglob(Path(filename).name))

        if len(matches) != 1:
            raise FileNotFoundError(filename)

        source = matches[0]

    if source.stat().st_size != metadata["bytes"]:
        raise RuntimeError(f"Incomplete file: {filename}")

    records.append({
        "name": source.name,
        "bytes": metadata["bytes"],
        "sha256": metadata["sha256"],
    })

    sources.append(source)

if len({row["name"] for row in records}) != len(records):
    raise RuntimeError("Duplicate Parquet basenames")

total_bytes = sum(row["bytes"] for row in records)

print(f"Source size: {total_bytes / 1e9:.2f} GB")
print(f"Source files: {len(records)}")

bridge = Path(
    tempfile.mkdtemp(
        prefix="language-",
        dir=project / "staging",
    )
)

(bridge / "outgoing").mkdir()

(bridge / "sources.json").write_text(
    json.dumps(records, indent=2)
)

destination.mkdir(parents=True, exist_ok=True)

job_id = subprocess.check_output(
    [
        "sbatch",
        "--parsable",
        "slurm/tokenize_language.sbatch",
        str(bridge),
    ],
    text=True,
).strip().split(";")[0]

print(f"Submitted CPU job: {job_id}")
print(f"Transfer directory: {bridge}")
print(f"Archive destination: {destination}")

(project / "logs/language_job.id").write_text(
    job_id + "\n"
)

(project / "logs/language_bridge.path").write_text(
    str(bridge) + "\n"
)


def wait_for(path, timeout):
    deadline = time.monotonic() + timeout

    while not path.exists():
        if (bridge / "worker.failed").exists():
            raise RuntimeError(
                f"CPU job failed. Check job {job_id}"
            )

        if time.monotonic() > deadline:
            raise TimeoutError(f"Waiting for {path.name}")

        time.sleep(5)


try:
    print("Waiting for CPU allocation...")

    wait_for(bridge / "worker.ready", 24 * 3600)

    print("CPU worker ready.")

    incoming = bridge / "incoming.parquet"
    temporary = bridge / "incoming.partial"

    for index, source in enumerate(sources):
        deadline = time.monotonic() + 1800

        while incoming.exists():
            if (bridge / "worker.failed").exists():
                raise RuntimeError("Worker failed")

            if time.monotonic() > deadline:
                raise TimeoutError("Raw transfer timed out")

            time.sleep(2)

        print(
            f"[{index + 1}/{len(sources)}] "
            f"Transferring {source.name}"
        )

        shutil.copyfile(source, temporary)

        if temporary.stat().st_size != records[index]["bytes"]:
            raise RuntimeError(
                f"Transfer size mismatch: {source.name}"
            )

        temporary.replace(incoming)

    wait_for(bridge / "raw.complete", 1800)

    print("All raw files transferred.")
    print("Waiting for tokenization to finish...")

    wait_for(
        bridge / "tokenization.complete",
        18 * 3600,
    )

    print("Receiving tokenized shards...")

    subprocess.run(
        [
            "python",
            "-u",
            "-m",
            "datasets.staging",
            "receive",
            "--buffer",
            str(bridge / "outgoing"),
            "--local",
            str(destination),
            "--timeout",
            "7200",
        ],
        check=True,
    )

    wait_for(bridge / "worker.complete", 600)

    output_manifest = json.loads(
        (destination / "manifest.json").read_text()
    )

    print("=" * 60)
    print("LANGUAGE DATA PREPARATION COMPLETE")
    print("=" * 60)
    print(f"Archive: {destination}")

    print(json.dumps({
        key: value
        for key, value in output_manifest.items()
        if not isinstance(value, (list, dict))
    }, indent=2))

except Exception:
    (bridge / "sender.failed").touch()
    raise
PY
