import os
import random
import shutil

from pathlib import Path

import numpy as np

import torch
import torch.distributed as dist

from training.distributed import (
    unwrap_model,
    is_main_process,
)


def capture_rng_state():
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }

    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state()

    return state


def restore_rng_state(state):
    random.setstate(state["python"])

    np.random.set_state(state["numpy"])

    torch.set_rng_state(state["torch"])

    if (
        torch.cuda.is_available()
        and "cuda" in state
    ):
        torch.cuda.set_rng_state(state["cuda"])


def collect_rng_states():
    local_state = capture_rng_state()

    if not dist.is_initialized():
        return [local_state]

    states = [
        None
        for _ in range(dist.get_world_size())
    ]

    dist.all_gather_object(
        states,
        local_state,
    )

    return states


def atomic_save(payload, path):
    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = path.with_suffix(
        path.suffix + ".tmp"
    )

    try:
        with open(temporary, "wb") as file:
            torch.save(payload, file)

            file.flush()
            os.fsync(file.fileno())

        temporary.replace(path)

    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def estimate_tensor_bytes(value):
    if torch.is_tensor(value):
        return (
            value.numel()
            * value.element_size()
        )

    if isinstance(value, dict):
        return sum(
            estimate_tensor_bytes(item)
            for item in value.values()
        )

    if isinstance(value, (tuple, list)):
        return sum(
            estimate_tensor_bytes(item)
            for item in value
        )

    return 0


def save_training_checkpoint(
    path,
    model,
    optimizer,
    scheduler,
    training_state,
    model_config,
    stage,
):
    rng_states = collect_rng_states()

    error = [None]

    if is_main_process():
        try:
            path = Path(path)

            path.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            payload = {
                "format_version": 1,
                "stage": stage,
                "model_config": model_config.to_dict(),
                "model_state_dict": (
                    unwrap_model(model).state_dict()
                ),
                "optimizer_state_dict": (
                    optimizer.state_dict()
                ),
                "scheduler_state_dict": (
                    scheduler.state_dict()
                ),
                "training_state": training_state,
                "rng_states": rng_states,
                "world_size": len(rng_states),
            }

            required = int(
                estimate_tensor_bytes(payload)
                * 1.05
            )

            available = shutil.disk_usage(
                path.parent
            ).free

            if available < required:
                raise RuntimeError(
                    "Insufficient filesystem space "
                    "for checkpoint."
                )

            atomic_save(payload, path)

            size = path.stat().st_size / 1e9

            print(
                f"Saved {path} | {size:.2f} GB",
                flush=True,
            )

        except Exception as exc:
            error[0] = repr(exc)

    if dist.is_initialized():
        dist.broadcast_object_list(
            error,
            src=0,
        )

    if error[0] is not None:
        raise RuntimeError(
            f"Checkpoint save failed: {error[0]}"
        )


def save_model_weights(
    path,
    model,
    model_config,
    training_state,
    stage,
):
    error = [None]

    if is_main_process():
        try:
            state = unwrap_model(model).state_dict()

            weights = {
                name: (
                    tensor.detach()
                    .to(device="cpu", dtype=torch.bfloat16)
                    if tensor.is_floating_point()
                    else tensor.detach().cpu()
                )
                for name, tensor in state.items()
            }

            payload = {
                "format_version": 1,
                "stage": stage,
                "model_config": model_config.to_dict(),
                "model_state_dict": weights,
                "training_state": training_state,
            }

            atomic_save(payload, path)

            print(
                f"Saved model weights: {path}",
                flush=True,
            )

        except Exception as exc:
            error[0] = repr(exc)

    if dist.is_initialized():
        dist.broadcast_object_list(
            error,
            src=0,
        )

    if error[0] is not None:
        raise RuntimeError(
            f"Weight export failed: {error[0]}"
        )


def load_training_checkpoint(
    path,
    model,
    optimizer,
    scheduler,
    expected_stage,
):
    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(path)

    # Only load trusted checkpoints generated by this project.
    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=False,
    )

    if checkpoint["stage"] != expected_stage:
        raise ValueError(
            "Checkpoint training stage mismatch."
        )

    world_size = (
        dist.get_world_size()
        if dist.is_initialized()
        else 1
    )

    rank = (
        dist.get_rank()
        if dist.is_initialized()
        else 0
    )

    if checkpoint["world_size"] != world_size:
        raise ValueError(
            "World size changed during resume."
        )

    unwrap_model(model).load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    optimizer.load_state_dict(
        checkpoint["optimizer_state_dict"]
    )

    scheduler.load_state_dict(
        checkpoint["scheduler_state_dict"]
    )

    restore_rng_state(
        checkpoint["rng_states"][rank]
    )

    state = checkpoint["training_state"]

    if is_main_process():
        print(
            f"Resumed from {path} | "
            f"step {state['global_step']:,}",
            flush=True,
        )

    return state