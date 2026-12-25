import argparse
import fcntl
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time

from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from configs.pipeline import (
    PIPELINE,
    STAGES,
    validate_plan,
)

from launch_language import (
    wait_for_corpus,
    validate_corpus,
    wait_for_worker,
    transfer_corpus,
    job_state,
)

from stage_weights import (
    stage_weights,
    cleanup_staged_weights,
)

PROJECT = Path(os.environ["VLM_PROJECT"])

ARCHIVE = Path(os.environ["VLM_ARCHIVE_ROOT"])

CHECKPOINTS = ARCHIVE / "checkpoints" / "vlm_1b_v1"

MANIFESTS = PROJECT / "data" / "manifests"

REPORTS = PROJECT / "reports" / "vlm_1b_v1"

STATE_PATH = PROJECT / "logs" / "pipeline_state.json"

TIMEZONE = ZoneInfo("America/New_York")


def log(message):
    timestamp = datetime.now(TIMEZONE).strftime(
        "%Y-%m-%d %H:%M:%S"
    )

    print(f"[{timestamp}] {message}", flush=True)


def save_state(state):
    temporary = STATE_PATH.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(state, indent=2)
    )

    temporary.replace(STATE_PATH)


def load_state():
    if STATE_PATH.exists():
        return json.loads(STATE_PATH.read_text())

    return {
        "completed": [],
        "jobs": [],
        "active_job": None,
        "attempts": {},
    }


def shared_balance():
    output = subprocess.check_output(
        ["sbalance", "-all"],
        text=True,
    )

    for section in output.split("Account:"):
        if not section.strip().startswith(PIPELINE.account):
            continue

        match = re.search(
            r"Unused:\s*([\d,.]+)\s*kSU",
            section,
        )

        if match:
            return float(
                match.group(1).replace(",", "")
            ) * 1000

    raise RuntimeError(
        "Could not verify shared account balance."
    )


def spent_su(state):
    return sum(
        job["charged_su"]
        for job in state["jobs"]
    )


def elapsed_seconds(job_id):
    for _ in range(12):
        result = subprocess.run(
            [
                "sacct",
                "-X",
                "-n",
                "-P",
                "-j",
                str(job_id),
                "--format=State,ElapsedRaw",
            ],
            capture_output=True,
            text=True,
        )

        for line in result.stdout.splitlines():
            fields = line.strip().split("|")

            if len(fields) < 2:
                continue

            if fields[0] in {
                "RUNNING",
                "PENDING",
                "COMPLETING",
                "CONFIGURING",
            }:
                continue

            if fields[1].isdigit():
                return int(fields[1])

        time.sleep(5)

    return None


def archive_status(stage):
    root = CHECKPOINTS / stage.name
    index_path = root / "current.json"

    if not index_path.is_file():
        return None

    index = json.loads(
        index_path.read_text()
    )

    if "status.json" not in index:
        return None

    slot, expected_hash = index["status.json"]

    if slot not in (0, 1):
        raise RuntimeError("Invalid checkpoint slot.")

    status_path = root / str(slot) / "status.json"

    from stage_weights import checksum

    if checksum(status_path) != expected_hash:
        raise RuntimeError(
            "Training status checksum mismatch."
        )

    status = json.loads(
        status_path.read_text()
    )

    result = status.get("status")

    if result not in {"paused", "complete"}:
        raise RuntimeError(
            f"Unknown training status: {status}"
        )

    if result == "paused" and "last.pt" not in index:
        raise RuntimeError(
            "Paused training has no recovery checkpoint."
        )

    if result == "complete" and "final.pt" not in index:
        raise RuntimeError(
            "Completed stage has no final weights."
        )

    return result


def required_components(stage):
    if stage.name == "alignment":
        return {
            "language.pt": CHECKPOINTS / "language",
            "vision.pt": CHECKPOINTS / "vision",
        }

    if stage.previous_stage:
        return {
            "vlm.pt": CHECKPOINTS / stage.previous_stage
        }

    return {}


def check_inputs(stage):
    worker = PROJECT / "slurm" / stage.worker

    if not worker.is_file():
        raise FileNotFoundError(worker)

    subprocess.run(
        ["bash", "-n", str(worker)],
        check=True,
    )

    required = []

    if stage.train_manifest:
        required.append(
            MANIFESTS / stage.train_manifest
        )

    if stage.val_manifest:
        required.append(
            MANIFESTS / stage.val_manifest
        )

    if stage.name == "dpo":
        required.extend([
            MANIFESTS / "preferences_train.jsonl",
            MANIFESTS / "preferences_dev.jsonl",
        ])

    if stage.name == "benchmark":
        required.extend([
            PROJECT / "data/coco/val2017.zip",
            MANIFESTS / "vqav2_benchmark.jsonl",
        ])

    if stage.name not in {"language", "text_sft"}:
        required.append(
            PROJECT / "data/coco/train2017.zip"
        )

    for path in required:
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(path)


def make_arguments(stage, bridge, hours):
    max_hours = str(
        round(hours - 0.35, 4)
    )

    if stage.name == "language":
        return [
            str(bridge),
            str(CHECKPOINTS / stage.name),
            max_hours,
        ]

    if stage.name in {"vision", "dpo"}:
        return [
            str(bridge),
            max_hours,
        ]

    if stage.name == "benchmark":
        return [
            str(bridge),
            str(REPORTS / "benchmark"),
        ]

    if stage.worker == "train_alignment.sbatch":
        return [
            str(bridge),
            max_hours,
            stage.task,
        ]

    if stage.worker == "train_instruction.sbatch":
        return [
            str(bridge),
            max_hours,
            stage.task,
            str(MANIFESTS / stage.train_manifest),
            str(MANIFESTS / stage.val_manifest),
        ]

    raise ValueError(
        f"Unsupported stage: {stage.name}"
    )


def wait_until_finished(job_id):
    previous = None
    unknown = 0

    while True:
        state = job_state(job_id)

        if state != previous:
            log(f"Job {job_id}: {state}")
            previous = state

        if state == "COMPLETED":
            return state

        if state.startswith((
            "FAILED",
            "CANCELLED",
            "TIMEOUT",
            "OUT_OF_MEMORY",
            "NODE_FAIL",
            "PREEMPTED",
            "DEADLINE",
            "BOOT_FAIL",
        )):
            return state

        if state == "UNKNOWN":
            unknown += 1

            if unknown >= 20:
                raise RuntimeError(
                    "Unable to determine job state."
                )
        else:
            unknown = 0

        time.sleep(PIPELINE.poll_seconds)


def wait_for_weights(bridge):
    deadline = time.monotonic() + 3600

    while not (
        bridge / "pretrained.received"
    ).exists():
        if (bridge / "worker.failed").exists():
            raise RuntimeError(
                "GPU worker failed during weight staging."
            )

        if time.monotonic() > deadline:
            raise TimeoutError(
                "Weight transfer timed out."
            )

        time.sleep(5)


def submit_stage(stage, hours, deadline, state):
    bridge = Path(
        tempfile.mkdtemp(
            prefix=f"{stage.name}-",
            dir=PROJECT / "staging",
        )
    )

    (bridge / "incoming").mkdir()

    args = make_arguments(
        stage,
        bridge,
        hours,
    )

    deadline_string = datetime.fromtimestamp(
        deadline,
        TIMEZONE,
    ).strftime("%Y-%m-%dT%H:%M:%S")

    command = [
        "sbatch",
        "--parsable",
        "--no-requeue",
        f"--time={int(hours * 60)}",
        f"--deadline={deadline_string}",
        str(PROJECT / "slurm" / stage.worker),
        *args,
    ]

    job_id = subprocess.check_output(
        command,
        text=True,
    ).strip().split(";")[0]

    reservation = math.ceil(
        hours * PIPELINE.hourly_cost
    )

    entry = {
        "stage": stage.name,
        "job_id": job_id,
        "hours": hours,
        "bridge": str(bridge),
        "charged_su": reservation,
        "state": "SUBMITTED",
    }

    state["jobs"].append(entry)
    state["active_job"] = job_id

    save_state(state)

    log(
        f"Submitted {stage.name} | "
        f"Job {job_id} | "
        f"{hours:.2f} hours | "
        f"Reserved {reservation:,} SU"
    )

    try:
        wait_for_worker(
            bridge,
            job_id,
            max(0.1, (deadline-time.time()) / 3600),
        )

        if stage.name == "language":
            transfer_corpus(bridge)

        components = required_components(stage)

        if components:
            stage_weights(
                bridge,
                components,
            )

            wait_for_weights(bridge)

            cleanup_staged_weights(bridge)

        if stage.name != "benchmark":
            subprocess.run(
                [
                    sys.executable,
                    "-u",
                    "slurm/checkpoint_relay.py",
                    "host",
                    str(bridge),
                    str(CHECKPOINTS / stage.name),
                ],
                check=True,
            )

        result = wait_until_finished(job_id)

    except BaseException:
        (bridge / "relay.failed").touch()

        entry["state"] = "COORDINATOR_ERROR"

        save_state(state)

        log(
            f"Coordinator interrupted. "
            f"Inspect job {job_id} before restarting."
        )

        raise

    elapsed = elapsed_seconds(job_id)

    if elapsed is not None:
        entry["elapsed_seconds"] = elapsed

        entry["charged_su"] = math.ceil(
            elapsed / 3600 * PIPELINE.hourly_cost
        )

    entry["state"] = result
    state["active_job"] = None

    save_state(state)

    log(
        f"Job {job_id} finished | "
        f"GPU charges: {entry['charged_su']:,} SU"
    )

    return result


def parse_deadline(value):
    return datetime.strptime(
        value,
        "%Y-%m-%dT%H:%M",
    ).replace(
        tzinfo=TIMEZONE
    ).timestamp()


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--submit",
        action="store_true",
    )

    parser.add_argument(
        "--deadline",
        type=str,
    )

    parser.add_argument(
        "--afs-until",
        type=str,
    )

    args = parser.parse_args()

    os.chdir(PROJECT)

    (PROJECT / "logs").mkdir(exist_ok=True)
    (PROJECT / "staging").mkdir(exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    lock = open(
        PROJECT / "logs/pipeline.lock",
        "a",
    )

    try:
        fcntl.flock(
            lock,
            fcntl.LOCK_EX | fcntl.LOCK_NB,
        )
    except BlockingIOError:
        raise RuntimeError(
            "Another pipeline coordinator is running."
        )

    validate_plan()

    state = load_state()

    log("Visual Chat VLM pipeline")
    log(f"Budget: {PIPELINE.budget_su:,} SU")
    log(f"Account balance: {shared_balance():,.0f} SU")
    log(f"Pipeline charges: {spent_su(state):,} SU")

    if state["active_job"] is not None:
        raise RuntimeError(
            "An existing job needs reconciliation: "
            f"{state['active_job']}"
        )

    for stage in STAGES:
        check_inputs(stage)

        log(
            f"Validated inputs for {stage.name}"
        )

    if not args.submit:
        log("Dry run completed. No jobs submitted.")
        return

    if not args.deadline or not args.afs_until:
        parser.error(
            "--deadline and --afs-until are required."
        )

    project_deadline = parse_deadline(
        args.deadline
    )

    credential_deadline = parse_deadline(
        args.afs_until
    )

    # Leave 45 minutes for archive operations.
    safe_deadline = min(
        project_deadline,
        credential_deadline,
    ) - 2700

    CHECKPOINTS.mkdir(
        parents=True,
        exist_ok=True,
    )

    if "language" not in state["completed"]:
        manifest = wait_for_corpus()

        validate_corpus(manifest)

    for index, stage in enumerate(STAGES):
        if stage.name in state["completed"]:
            log(f"Skipping completed stage: {stage.name}")
            continue

        while True:
            remaining = (
                PIPELINE.budget_su - spent_su(state)
            )

            downstream_cost = sum(
                later.hours * PIPELINE.hourly_cost
                for later in STAGES[index + 1:]
            )

            shared = shared_balance()

            available_su = min(
                remaining - downstream_cost,
                shared - PIPELINE.minimum_shared_balance_su,
            )

            window_hours = (
                safe_deadline - time.time()
            ) / 3600

            stage_jobs = [
                job for job in state["jobs"]
                if job["stage"] == stage.name
            ]

            used_hours = sum(
                job["charged_su"]
                for job in stage_jobs
            ) / PIPELINE.hourly_cost

            planned_hours = max(
                stage.hours - used_hours,
                PIPELINE.resume_hours
                if stage_jobs else stage.hours,
            )

            hours = min(
                planned_hours,
                available_su / PIPELINE.hourly_cost,
                window_hours - 0.5,
            )

            hours = math.floor(hours * 60) / 60

            if hours < 1:
                log(
                    "Insufficient budget or credential "
                    "window for another allocation."
                )

                save_state(state)
                return

            log("=" * 60)
            log(f"Stage: {stage.name}")
            log(f"Available pipeline SU: {remaining:,}")
            log(f"Reserved downstream SU: {downstream_cost:,}")
            log(f"Allocation: {hours:.2f} hours")

            result = submit_stage(
                stage,
                hours,
                safe_deadline,
                state,
            )

            if result != "COMPLETED":
                raise RuntimeError(
                    f"{stage.name} failed: {result}. "
                    "Review the Slurm error log."
                )

            if stage.name == "benchmark":
                report = (
                    REPORTS
                    / "benchmark"
                    / "benchmark.json"
                )

                if not report.is_file():
                    raise RuntimeError(
                        "Missing benchmark report."
                    )

                data = json.loads(
                    report.read_text()
                )

                if data["questions"] != 214354:
                    raise RuntimeError(
                        "Incomplete benchmark."
                    )

                status = "complete"

            else:
                status = archive_status(stage)

            if status == "complete":
                state["completed"].append(
                    stage.name
                )

                save_state(state)

                log(
                    f"STAGE COMPLETE: {stage.name}"
                )

                break

            if status == "paused":
                attempts = (
                    state["attempts"].get(
                        stage.name, 0
                    ) + 1
                )

                state["attempts"][stage.name] = attempts

                save_state(state)

                if attempts > PIPELINE.maximum_retries:
                    raise RuntimeError(
                        "Stage resume limit reached."
                    )

                log(
                    f"{stage.name} paused. "
                    "Scheduling recovery if resources permit."
                )

                continue

            raise RuntimeError(
                f"Unrecognized status: {status}"
            )

    log("=" * 60)
    log("ALL TRAINING STAGES COMPLETE")
    log(f"Total GPU charges: {spent_su(state):,} SU")
    log("=" * 60)


if __name__ == "__main__":
    main()
