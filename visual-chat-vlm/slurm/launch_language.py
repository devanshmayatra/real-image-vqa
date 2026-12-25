import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time

from pathlib import Path


PROJECT = Path(os.environ["VLM_PROJECT"])

ARCHIVE = Path(os.environ["VLM_ARCHIVE_ROOT"])

CORPUS = (
    ARCHIVE
    / "tokenized"
    / "fineweb_17b_v1"
)

TOKENIZER = (
    PROJECT
    / "artifacts"
    / "tokenizer"
    / "tokenizer.json"
)

TRAIN_TOKENS = 17_618_135_040
VAL_TOKENS = 5_000_000

GPU_COUNT = 4
SU_PER_GPU_HOUR = 144
GPU_COST_PER_HOUR = GPU_COUNT * SU_PER_GPU_HOUR


def wait_for_corpus(timeout_hours=24):
    manifest_path = CORPUS / "manifest.json"

    deadline = time.monotonic() + timeout_hours * 3600

    print("Waiting for archived language corpus...")

    while not manifest_path.is_file():
        if time.monotonic() > deadline:
            raise TimeoutError(
                "Corpus preparation timed out."
            )

        time.sleep(30)

    print("Corpus manifest found.")

    return json.loads(
        manifest_path.read_text()
    )


def validate_corpus(manifest):
    print("=" * 60)
    print("Validating language corpus")
    print("=" * 60)

    if manifest["vocab_size"] != 32768:
        raise RuntimeError(
            "Unexpected tokenizer vocabulary size."
        )

    tokenizer_hash = hashlib.sha256(
        TOKENIZER.read_bytes()
    ).hexdigest()

    if manifest["tokenizer_sha256"] != tokenizer_hash:
        raise RuntimeError(
            "Tokenizer SHA-256 mismatch."
        )

    print("Tokenizer checksum verified.")

    expected = {
        "train": TRAIN_TOKENS,
        "val": VAL_TOKENS,
    }

    total_bytes = 0
    filenames = set()

    for split, required in expected.items():
        metadata = manifest[split]

        tokens = metadata["total_tokens"]
        shards = metadata["shards"]

        print(
            f"{split}: {tokens:,} tokens | "
            f"{len(shards)} shards"
        )

        if tokens < required:
            raise RuntimeError(
                f"Insufficient {split} tokens."
            )

        shard_tokens = 0

        for shard in shards:
            filename = shard["file"]

            if Path(filename).name != filename:
                raise ValueError(
                    f"Invalid shard path: {filename}"
                )

            if filename in filenames:
                raise ValueError(
                    f"Duplicate shard: {filename}"
                )

            filenames.add(filename)

            path = CORPUS / filename

            if not path.is_file():
                raise FileNotFoundError(path)

            if path.stat().st_size != shard["bytes"]:
                raise RuntimeError(
                    f"File size mismatch: {filename}"
                )

            if shard["bytes"] != shard["tokens"] * 2:
                raise RuntimeError(
                    f"Invalid uint16 size: {filename}"
                )

            if len(shard["sha256"]) != 64:
                raise RuntimeError(
                    f"Invalid checksum: {filename}"
                )

            shard_tokens += shard["tokens"]
            total_bytes += shard["bytes"]

        if shard_tokens != tokens:
            raise RuntimeError(
                f"Shard token total mismatch: {split}"
            )

    print(f"Total shards: {len(filenames)}")
    print(f"Corpus size: {total_bytes / 1e9:.3f} GB")
    print("Corpus metadata and sizes verified.")


def job_state(job_id):
    result = subprocess.run(
        [
            "squeue",
            "-h",
            "-j",
            job_id,
            "-o",
            "%T",
        ],
        capture_output=True,
        text=True,
    )

    if result.returncode == 0 and result.stdout.strip():
        return result.stdout.strip()

    result = subprocess.run(
        [
            "sacct",
            "-X",
            "-n",
            "-P",
            "-j",
            job_id,
            "--format=State",
        ],
        capture_output=True,
        text=True,
    )

    lines = result.stdout.strip().splitlines()

    if lines:
        return lines[0].split("|")[0].split()[0]

    return "UNKNOWN"


def wait_for_worker(bridge, job_id, timeout_hours):
    deadline = (
        time.monotonic() + timeout_hours * 3600
    )

    previous = None

    while not (bridge / "worker.ready").exists():
        if time.monotonic() > deadline:
            raise TimeoutError(
                "GPU allocation wait timed out."
            )

        if (bridge / "worker.failed").exists():
            raise RuntimeError(
                "GPU worker initialization failed."
            )

        state = job_state(job_id)

        if state != previous:
            print(f"Job {job_id}: {state}")
            previous = state

        if state in {
            "FAILED",
            "CANCELLED",
            "TIMEOUT",
            "OUT_OF_MEMORY",
            "NODE_FAIL",
            "COMPLETED",
        }:
            raise RuntimeError(
                f"Worker stopped before staging: {state}"
            )

        time.sleep(20)

    print("GPU worker ready.")


def transfer_corpus(bridge):
    print("=" * 60)
    print("Transferring corpus to GPU node")
    print("=" * 60)

    subprocess.run(
        [
            sys.executable,
            "-u",
            "-m",
            "datasets.staging",
            "send",
            "--archive",
            str(CORPUS),
            "--buffer",
            str(bridge / "incoming"),
            "--timeout",
            "7200",
        ],
        check=True,
    )

    print("Corpus transfer finished.")


def monitor_job(job_id, bridge, run_dir):
    previous = None

    while True:
        state = job_state(job_id)

        if state != previous:
            print(
                time.strftime("%Y-%m-%d %H:%M:%S"),
                f"Job {job_id}: {state}",
            )

            previous = state

        if state == "COMPLETED":
            index_path = run_dir / "current.json"

            if not index_path.exists():
                raise RuntimeError(
                    "Missing checkpoint archive index."
                )

            index = json.loads(index_path.read_text())

            if "status.json" not in index:
                raise RuntimeError(
                    "Missing archived training status."
                )

            slot, expected_hash = index["status.json"]

            status_path = (
                run_dir / str(slot) / "status.json"
            )

            if hashlib.sha256(
                status_path.read_bytes()
            ).hexdigest() != expected_hash:
                raise RuntimeError(
                    "Archived status checksum mismatch."
                )

            if not status_path.exists():
                raise RuntimeError(
                    "Job completed without status.json."
                )

            status = json.loads(
                status_path.read_text()
            )

            print(json.dumps(status, indent=2))
            return status

        if state in {
            "FAILED",
            "CANCELLED",
            "TIMEOUT",
            "OUT_OF_MEMORY",
            "NODE_FAIL",
        }:
            raise RuntimeError(
                f"Training job ended with {state}"
            )

        time.sleep(60)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--submit",
        action="store_true",
    )

    parser.add_argument(
        "--hours",
        type=int,
    )

    parser.add_argument(
        "--budget-su",
        type=int,
    )

    parser.add_argument(
        "--run-dir",
        type=Path,
    )

    parser.add_argument(
        "--queue-timeout-hours",
        type=float,
        default=24,
    )

    args = parser.parse_args()

    os.chdir(PROJECT)

    print("=" * 60)
    print("Visual Chat VLM")
    print("Language pretraining coordinator")
    print("=" * 60)

    manifest = wait_for_corpus()

    validate_corpus(manifest)

    if not args.submit:
        print("Validation complete.")
        print("GPU submission disabled.")
        return

    if args.hours is None or args.hours < 1:
        parser.error("Specify --hours.")

    if args.budget_su is None or args.budget_su <= 0:
        parser.error(
            "Specify an authorized --budget-su."
        )

    if args.run_dir is None:
        parser.error(
            "Specify a persistent --run-dir."
        )

    estimated_gpu_cost = (
        args.hours * GPU_COST_PER_HOUR
    )

    print(f"Allocated hours: {args.hours}")
    print(f"GPU charge estimate: {estimated_gpu_cost:,} SU")

    if estimated_gpu_cost > args.budget_su:
        raise RuntimeError(
            "Requested GPU time exceeds GPU budget."
        )

    run_dir = args.run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)

    staging = PROJECT / "staging"
    staging.mkdir(exist_ok=True)

    bridge = Path(
        tempfile.mkdtemp(
            prefix="language-gpu-",
            dir=staging,
        )
    )

    (bridge / "incoming").mkdir()

    training_hours = args.hours - 0.35

    job_id = subprocess.check_output(
        [
            "sbatch",
            "--parsable",
            f"--time={args.hours * 60}",
            "slurm/train_language.sbatch",
            str(bridge),
            str(run_dir),
            str(training_hours),
        ],
        text=True,
    ).strip().split(";")[0]

    print(f"Submitted GPU job: {job_id}")
    print(f"Transfer directory: {bridge}")

    metadata = {
        "job_id": job_id,
        "bridge": str(bridge),
        "run_dir": str(run_dir),
        "hours": args.hours,
        "estimated_gpu_su": estimated_gpu_cost,
    }

    metadata_path = (
        PROJECT / "logs" / f"language-job-{job_id}.json"
    )

    metadata_path.write_text(
        json.dumps(metadata, indent=2)
    )

    try:
        wait_for_worker(
            bridge,
            job_id,
            args.queue_timeout_hours,
        )

        transfer_corpus(bridge)

    except Exception:
        print(
            "Staging failed. Cancelling this GPU job "
            "to avoid idle allocation."
        )

        subprocess.run(
            ["scancel", job_id],
            check=False,
        )

        raise

    print("Starting persistent checkpoint relay.")

    try:
        subprocess.run(
            [
                sys.executable,
                "-u",
                "slurm/checkpoint_relay.py",
                "host",
                str(bridge),
                str(run_dir),
            ],
            check=True,
        )

    except Exception:
        print("Checkpoint relay failed.")
        (bridge / "relay.failed").touch()
        raise

    monitor_job(job_id, bridge, run_dir)


if __name__ == "__main__":
    main()
