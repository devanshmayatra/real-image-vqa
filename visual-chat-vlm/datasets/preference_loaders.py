from torch.utils.data import DataLoader

from datasets.preferences import (
    PreferenceDataset,
    PreferenceCollator,
)

from datasets.sampler import (
    ResumableDistributedSampler,
)

from datasets.vision_loaders import (
    DistributedEvaluationSampler,
)


def build_preference_loaders(
    train_manifest,
    val_manifest,
    train_image_dir,
    val_image_dir,
    tokenizer,
    config,
    rank,
    world_size,
):
    train_dataset = PreferenceDataset(
        manifest=train_manifest,
        image_dir=train_image_dir,
        tokenizer=tokenizer,
        config=config,
    )

    val_dataset = PreferenceDataset(
        manifest=val_manifest,
        image_dir=val_image_dir,
        tokenizer=tokenizer,
        config=config,
    )

    train_ids = {
        (
            item.get("source", ""),
            str(item["image_id"]),
        )
        for item in train_dataset.records
        if "image_id" in item
    }

    val_ids = {
        (
            item.get("source", ""),
            str(item["image_id"]),
        )
        for item in val_dataset.records
        if "image_id" in item
    }

    overlap = train_ids & val_ids

    if overlap:
        raise RuntimeError(
            f"Found {len(overlap)} overlapping "
            "preference images."
        )

    train_sampler = ResumableDistributedSampler(
        dataset=train_dataset,
        rank=rank,
        world_size=world_size,
        seed=config.seed,
        shuffle=True,
    )

    val_sampler = DistributedEvaluationSampler(
        dataset=val_dataset,
        rank=rank,
        world_size=world_size,
    )

    collator = PreferenceCollator(
        tokenizer.pad_id
    )

    options = {
        "batch_size": config.batch_size,
        "num_workers": config.num_workers,
        "pin_memory": True,
        "collate_fn": collator,
    }

    if config.num_workers > 0:
        options["persistent_workers"] = True
        options["prefetch_factor"] = 2

    train_loader = DataLoader(
        train_dataset,
        sampler=train_sampler,
        drop_last=True,
        **options,
    )

    val_loader = DataLoader(
        val_dataset,
        sampler=val_sampler,
        drop_last=False,
        **options,
    )

    if not len(train_loader):
        raise RuntimeError(
            "Preference training dataset is too small."
        )

    return (
        train_loader,
        val_loader,
        train_sampler,
    )