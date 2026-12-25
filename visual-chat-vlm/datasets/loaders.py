import torch.distributed as dist

from torch.utils.data import DataLoader
from datasets.sampler import (
    ResumableDistributedSampler,
)

from datasets.language import LanguageDataset


def build_language_loader(
    data_dir,
    split="train",
    seq_len=2048,
    batch_size=4,
    num_workers=4,
    seed=42,
):
    dataset = LanguageDataset(
        data_dir=data_dir,
        split=split,
        seq_len=seq_len,
    )

    distributed = (
        dist.is_available()
        and dist.is_initialized()
    )

    training = split == "train"

    sampler = None

    if distributed:
        sampler = ResumableDistributedSampler(
            dataset=dataset,
            rank=dist.get_rank(),
            world_size=dist.get_world_size(),
            shuffle=training,
            seed=seed,
        )

    options = {
        "dataset": dataset,
        "batch_size": batch_size,
        "shuffle": training and sampler is None,
        "sampler": sampler,
        "num_workers": num_workers,
        "pin_memory": True,
        "drop_last": training,
    }

    if num_workers > 0:
        options["persistent_workers"] = True
        options["prefetch_factor"] = 2

    loader = DataLoader(**options)

    return loader, sampler