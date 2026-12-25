from torch.utils.data import DataLoader

from datasets.vqa import (
    VQADataset,
    VQACollator,
)

from datasets.sft import (
    SFTDataset,
    SFTCollator,
)

from datasets.sampler import (
    ResumableDistributedSampler,
)

from datasets.vision_loaders import (
    DistributedEvaluationSampler,
)


def build_instruction_loaders(
    task,
    train_manifest,
    val_manifest,
    tokenizer,
    config,
    rank,
    world_size,
    train_image_dir=None,
    val_image_dir=None,
):
    if task == "vqa":
        train_dataset = VQADataset(
            manifest=train_manifest,
            image_dir=train_image_dir,
            tokenizer=tokenizer,
            config=config,
            training=True,
        )

        val_dataset = VQADataset(
            manifest=val_manifest,
            image_dir=val_image_dir,
            tokenizer=tokenizer,
            config=config,
            training=False,
        )

        collator = VQACollator(
            tokenizer.pad_id
        )

    elif task in {
        "sft",
        "text_sft",
        "reasoning",
    }:
        modality = (
            "text"
            if task == "text_sft"
            else "multimodal"
        )

        train_dataset = SFTDataset(
            manifest=train_manifest,
            image_dir=train_image_dir,
            tokenizer=tokenizer,
            config=config,
            modality=modality,
        )

        val_dataset = SFTDataset(
            manifest=val_manifest,
            image_dir=val_image_dir,
            tokenizer=tokenizer,
            config=config,
            modality=modality,
        )

        collator = SFTCollator(
            tokenizer.pad_id
        )

    else:
        raise ValueError(
            f"Unknown instruction task: {task}"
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

    options = {
        "batch_size": config.batch_size,
        "num_workers": config.num_workers,
        "pin_memory": True,
        "collate_fn": collator,
    }

    if config.num_workers > 0:
        options["prefetch_factor"] = 2

        options["persistent_workers"] = False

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
            "Empty instruction training loader."
        )

    return (
        train_loader,
        val_loader,
        train_sampler,
    )