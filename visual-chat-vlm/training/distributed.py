import os
import random

from datetime import timedelta

import numpy as np

import torch
import torch.distributed as dist

from torch.nn.parallel import (
    DistributedDataParallel as DDP,
)


def setup_distributed(
    seed=42,
    disable_cudnn=False,
):
    required = (
        "RANK",
        "WORLD_SIZE",
        "LOCAL_RANK",
    )

    if not all(
        key in os.environ
        for key in required
    ):
        raise RuntimeError(
            "Launch training with torchrun."
        )

    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable."
        )

    if local_rank >= torch.cuda.device_count():
        raise RuntimeError(
            "Invalid local GPU rank."
        )

    torch.cuda.set_device(local_rank)

    device = torch.device(
        "cuda",
        local_rank,
    )

    if disable_cudnn:
        torch.backends.cudnn.enabled = False

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    torch.set_float32_matmul_precision("high")

    dist.init_process_group(
        backend="nccl",
        init_method="env://",
        timeout=timedelta(minutes=30),
    )

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)

    if not torch.cuda.is_bf16_supported():
        raise RuntimeError(
            "BF16 is unavailable on this GPU."
        )

    gpu_name = torch.cuda.get_device_name(
        local_rank
    )

    properties = torch.cuda.get_device_properties(
        local_rank
    )

    memory_gb = (
        properties.total_memory / 1024**3
    )

    print(
        f"Rank {rank}/{world_size} | "
        f"GPU {gpu_name} | "
        f"VRAM {memory_gb:.1f} GiB",
        flush=True,
    )

    return {
        "rank": rank,
        "local_rank": local_rank,
        "world_size": world_size,
        "device": device,
        "is_main": rank == 0,
    }


def set_rank_seed(seed, rank):
    actual_seed = seed + rank

    random.seed(actual_seed)
    np.random.seed(actual_seed)

    torch.manual_seed(actual_seed)
    torch.cuda.manual_seed(actual_seed)


def wrap_model(
    model,
    local_rank,
    find_unused_parameters=False,
):
    return DDP(
        model,
        device_ids=[local_rank],
        output_device=local_rank,
        broadcast_buffers=False,
        find_unused_parameters=(
            find_unused_parameters
        ),
        gradient_as_bucket_view=True,
    )


def unwrap_model(model):
    if isinstance(model, DDP):
        return model.module

    return model


def is_main_process():
    return (
        not dist.is_initialized()
        or dist.get_rank() == 0
    )


def synchronize():
    if dist.is_initialized():
        dist.barrier()


@torch.no_grad()
def distributed_sum(value):
    result = value.detach().clone()

    if dist.is_initialized():
        dist.all_reduce(
            result,
            op=dist.ReduceOp.SUM,
        )

    return result


@torch.no_grad()
def distributed_mean(value):
    result = distributed_sum(value)

    if dist.is_initialized():
        result /= dist.get_world_size()

    return result


@torch.no_grad()
def all_ranks_finite(value):
    status = torch.isfinite(
        value.detach()
    ).all().to(dtype=torch.int32)

    if dist.is_initialized():
        dist.all_reduce(
            status,
            op=dist.ReduceOp.MIN,
        )

    return bool(status.item())


@torch.no_grad()
def gpu_memory_stats(device):
    return {
        "allocated_gb": (
            torch.cuda.memory_allocated(device)
            / 1024**3
        ),
        "reserved_gb": (
            torch.cuda.memory_reserved(device)
            / 1024**3
        ),
        "peak_gb": (
            torch.cuda.max_memory_allocated(device)
            / 1024**3
        ),
    }


def cleanup_distributed():
    if dist.is_initialized():
        dist.destroy_process_group()