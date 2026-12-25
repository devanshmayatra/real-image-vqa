from pathlib import Path

from torch.utils.data import DataLoader

from datasets.alignment import (
    AlignmentDataset,
    AlignmentCollator,
)

from datasets.sampler import (
    ResumableDistributedSampler,
)

from datasets.vision_loaders import (
    DistributedEvaluationSampler,
    load_image_ids,
)


def build_alignment_loaders(
    coco_root,
    tokenizer,
    config,
    rank,
    world_size,
    excluded_ids_path=None,
    train_ids_path=None,
    val_ids_path=None,
    validation_source="val2017",
):
    coco_root = Path(coco_root)

    excluded_ids = load_image_ids(
        excluded_ids_path
    )

    train_ids = load_image_ids(
        train_ids_path
    )

    val_ids = load_image_ids(
        val_ids_path
    )

    if validation_source not in {
        "train2017",
        "val2017",
    }:
        raise ValueError(
            "Invalid validation source."
        )

    if (
        validation_source == "train2017"
        and val_ids is None
    ):
        raise ValueError(
            "Development image IDs required "
            "when using train2017 for validation."
        )

    training_exclusions = set(
        excluded_ids or []
    )

    if val_ids:
        training_exclusions.update(val_ids)

    train_dataset = AlignmentDataset(
        image_dir=(
            coco_root / "train2017"
        ),

        caption_file=(
            coco_root
            / "annotations"
            / "captions_train2017.json"
        ),

        tokenizer=tokenizer,
        config=config,
        training=True,
        excluded_ids=training_exclusions,
        included_ids=train_ids,
    )

    val_dataset = AlignmentDataset(
        image_dir=(
            coco_root / validation_source
        ),

        caption_file=(
            coco_root
            / "annotations"
            / f"captions_{validation_source}.json"
        ),

        tokenizer=tokenizer,
        config=config,
        training=False,
        excluded_ids=excluded_ids,
        included_ids=val_ids,
    )

    train_image_ids = {
        item["image_id"]
        for item in train_dataset.records
    }

    val_image_ids = {
        item["image_id"]
        for item in val_dataset.records
    }

    if train_image_ids & val_image_ids:
        raise RuntimeError(
            "Training and validation overlap."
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

    collator = AlignmentCollator(
        pad_id=tokenizer.pad_id
    )

    common = {
        "batch_size": config.batch_size,
        "num_workers": config.num_workers,
        "pin_memory": True,
        "collate_fn": collator,
    }

    # Workers are recreated each epoch so they
    # receive the updated caption selection.
    if config.num_workers > 0:
        common["prefetch_factor"] = 2
        common["persistent_workers"] = False

    train_loader = DataLoader(
        train_dataset,
        sampler=train_sampler,
        drop_last=True,
        **common,
    )

    val_loader = DataLoader(
        val_dataset,
        sampler=val_sampler,
        drop_last=False,
        **common,
    )

    if len(train_loader) == 0:
        raise RuntimeError(
            "Empty alignment training loader."
        )

    return (
        train_loader,
        val_loader,
        train_sampler,
    )