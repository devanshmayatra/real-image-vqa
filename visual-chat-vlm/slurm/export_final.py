import argparse
import hashlib
import json
import os
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import torch

from safetensors.torch import save_file

from stage_weights import resolve_checkpoint


PROJECT = Path(os.environ["VLM_PROJECT"])

ARCHIVE = Path(os.environ["VLM_ARCHIVE_ROOT"])

CHECKPOINTS = (
    ARCHIVE
    / "checkpoints"
    / "vlm_1b_v1"
)

REPORTS = (
    PROJECT
    / "reports"
    / "vlm_1b_v1"
)


def checksum(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(
            lambda: file.read(8 * 1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def write_json(path, data):
    temporary = path.with_name(
        path.name + ".tmp"
    )

    temporary.write_text(
        json.dumps(
            data,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--stage",
        default="dpo",
    )

    parser.add_argument(
        "--name",
        default="visual-chat-vlm-1b",
    )

    args = parser.parse_args()

    if Path(args.name).name != args.name:
        raise ValueError("Invalid export name.")

    stage_root = CHECKPOINTS / args.stage

    index = json.loads(
        (stage_root / "current.json").read_text()
    )

    slot, expected = index["status.json"]

    status_path = (
        stage_root / str(slot) / "status.json"
    )

    if checksum(status_path) != expected:
        raise RuntimeError(
            "Training status checksum mismatch."
        )

    status = json.loads(
        status_path.read_text()
    )

    if status.get("status") != "complete":
        raise RuntimeError(
            "Selected training stage is incomplete."
        )

    source, source_hash = resolve_checkpoint(
        stage_root
    )

    print("=" * 60)
    print("VISUAL CHAT VLM EXPORT")
    print("=" * 60)

    print(f"Checkpoint: {source}")

    checkpoint = torch.load(
        source,
        map_location="cpu",
        weights_only=True,
    )

    state_dict = checkpoint["model_state_dict"]

    config = checkpoint["model_config"]

    from models.vlm import VisualChatVLM
    from training.train_instruction import (
        get_model_config,
    )

    model_config = get_model_config("1b")

    if config != model_config.to_dict():
        raise RuntimeError(
            "Export architecture mismatch."
        )

    # Validate all parameter keys and shapes.
    model = VisualChatVLM(model_config)

    model.load_state_dict(
        state_dict,
        strict=True,
    )

    parameters = sum(
        p.numel()
        for p in model.parameters()
    )

    print(f"Model parameters: {parameters:,}")

    del model

    destination = ARCHIVE / "models" / args.name

    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if destination.exists():
        raise FileExistsError(
            f"Export already exists: {destination}"
        )

    output = Path(
        tempfile.mkdtemp(
            prefix=f".{args.name}-",
            dir=destination.parent,
        )
    )

    print("Preparing BF16 weights...")

    tensors = {}

    for name, tensor in state_dict.items():
        if not torch.is_tensor(tensor):
            raise TypeError(
                f"Unexpected state entry: {name}"
            )

        tensor = tensor.detach().cpu()

        if tensor.is_floating_point():
            if not torch.isfinite(tensor).all():
                raise RuntimeError(
                    f"Non-finite parameter: {name}"
                )

            tensor = tensor.to(
                dtype=torch.bfloat16
            )

        # Independent storage for tied parameter names.
        tensors[name] = tensor.contiguous().clone()

    weights_path = output / "model.safetensors"

    save_file(
        tensors,
        str(weights_path),
        metadata={
            "format": "pt",
            "architecture": "VisualChatVLM",
            "precision": "bfloat16",
        },
    )

    del tensors
    del state_dict
    del checkpoint

    write_json(
        output / "config.json",
        config,
    )

    tokenizer_root = (
        PROJECT / "artifacts" / "tokenizer"
    )

    for name in (
        "tokenizer.json",
        "tokenizer_config.json",
    ):
        shutil.copyfile(
            tokenizer_root / name,
            output / name,
        )

    generation_config = {
        "max_new_tokens": 256,
        "temperature": 0.7,
        "top_p": 0.95,
        "top_k": 50,
        "repetition_penalty": 1.1,
        "pad_token_id": 0,
        "bos_token_id": 1,
        "eos_token_id": 2,
    }

    write_json(
        output / "generation_config.json",
        generation_config,
    )

    for directory in (
        "models",
        "configs",
        "tokenizer",
    ):
        shutil.copytree(
            PROJECT / directory,
            output / directory,
            ignore=shutil.ignore_patterns(
                "__pycache__",
                "*.pyc",
            ),
        )

    shutil.copyfile(
        PROJECT / "requirements.txt",
        output / "requirements.txt",
    )

    benchmark = (
        REPORTS
        / "benchmark"
        / "benchmark.json"
    )

    if benchmark.is_file():
        report = json.loads(
            benchmark.read_text()
        )

        report.pop("checkpoint", None)

        write_json(
            output / "benchmark.json",
            report,
        )

    history_path = (
        PROJECT / "logs" / "pipeline_state.json"
    )

    if history_path.is_file():
        history = json.loads(
            history_path.read_text()
        )

        # Exclude machine-specific transfer paths.
        history_summary = {
            "completed": history.get("completed", []),
            "jobs": [
                {
                    key: value
                    for key, value in job.items()
                    if key in {
                        "stage",
                        "hours",
                        "elapsed_seconds",
                        "charged_su",
                        "state",
                    }
                }
                for job in history.get("jobs", [])
            ],
        }

        write_json(
            output / "training_history.json",
            history_summary,
        )

    print("Computing export checksums...")

    manifest = {
        "name": args.name,
        "architecture": "VisualChatVLM",
        "parameters": parameters,
        "precision": "bfloat16",
        "stage": args.stage,
        "source_checkpoint": source.name,
        "source_sha256": source_hash,
        "created_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "files": {},
    }

    for path in sorted(output.rglob("*")):
        if path.is_file():
            manifest["files"][
                str(path.relative_to(output))
            ] = {
                "bytes": path.stat().st_size,
                "sha256": checksum(path),
            }

    write_json(
        output / "manifest.json",
        manifest,
    )

    output.rename(destination)

    print("=" * 60)
    print("MODEL EXPORT COMPLETE")
    print("=" * 60)

    print(f"Directory: {destination}")

    print(
        f"Weights: "
        f"{(destination / 'model.safetensors').stat().st_size / 1e9:.3f} GB"
    )


if __name__ == "__main__":
    main()
