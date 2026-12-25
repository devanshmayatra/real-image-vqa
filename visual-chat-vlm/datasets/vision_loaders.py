import json

from pathlib import Path

from torch.utils.data import (
    DataLoader,
    Sampler,
)

from datasets.vision import COCOVisionDataset

from datasets.sampler import (
    ResumableDistributedSampler,
)


class DistributedEvaluationSampler(Sampler):
    def __init__(
        self,
        dataset,
        rank,
        world_size,
    ):
        self.dataset = dataset
        self.rank = rank
        self.world_size = world_size

    def __iter__(self):
        return iter(
            range(
                self.rank,
                len(self.dataset),
                self.world_size,
            )
        )

    def __len__(self):
        return len(
            range(
                self.rank,
                len(self.dataset),
                self.world_size,
            )
        )


def load_image_ids(path):
    if path is None:
        return None

    path = Path(path)

    data = json.loads(
        path.read_text(encoding="utf-8")
    )

    if isinstance(data, dict):
        if "image_ids" not in data:
            raise ValueError(
                f"Missing image_ids in {path}"
            )

        data = data["image_ids"]

    return {
        int(image_id)
        for image_id in data
    }


def build_vision_loaders(
    coco_root,
    config,
    rank,
    world_size,
    excluded_ids_path=None,
    train_ids_path=None,
    val_ids_path=None,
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
    
    validation_source = (
        "train2017"
        if val_ids is not None
        else "val2017"
    )

    training_exclusions = set(
        excluded_ids or []
    )

    if val_ids is not None:
        training_exclusions.update(val_ids)

    train_dataset = COCOVisionDataset(
        image_dir=coco_root / "train2017",

        annotation_file=(
            coco_root
            / "annotations"
            / "instances_train2017.json"
        ),

        config=config,
        training=True,
        excluded_ids=training_exclusions,
        included_ids=train_ids,
    )

    val_dataset = COCOVisionDataset(
        image_dir=(
            coco_root / validation_source
        ),

        annotation_file=(
            coco_root
            / "annotations"
            / f"instances_{validation_source}.json"
        ),

        config=config,

        training=False,

        excluded_ids=excluded_ids,

        included_ids=val_ids,
    )

    if (
        train_dataset.class_names
        != val_dataset.class_names
    ):
        raise RuntimeError(
            "Class ordering mismatch."
        )

    train_image_ids = {
        record["image_id"]
        for record in train_dataset.records
    }

    val_image_ids = {
        record["image_id"]
        for record in val_dataset.records
    }

    if train_image_ids & val_image_ids:
        raise RuntimeError(
            "Training and validation images overlap."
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

    common = {
        "batch_size": config.batch_size,
        "num_workers": config.num_workers,
        "pin_memory": True,
    }

    if config.num_workers > 0:
        common["persistent_workers"] = True
        common["prefetch_factor"] = 2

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

    if not len(train_loader):
        raise RuntimeError(
            "Training dataset is too small."
        )

    return (
        train_loader,
        val_loader,
        train_sampler,
        train_dataset.class_names,
    )