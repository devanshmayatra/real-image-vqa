import torch
import torch.nn.functional as F

import torch.distributed as dist

from torch.distributed.nn.functional import (
    all_gather,
)


def caption_loss_per_example(
    logits,
    targets,
):
    batch_size, seq_len, vocab_size = (
        logits.shape
    )

    losses = F.cross_entropy(
        logits.float().reshape(
            -1,
            vocab_size,
        ),
        targets.reshape(-1),
        ignore_index=-100,
        reduction="none",
    )

    losses = losses.reshape(
        batch_size,
        seq_len,
    )

    valid = targets.ne(-100)

    counts = valid.sum(dim=1)

    if (counts == 0).any():
        raise ValueError(
            "Caption without supervised tokens."
        )

    return (
        losses.sum(dim=1)
        / counts
    )


def gather_features(features):
    if not dist.is_initialized():
        return features

    return torch.cat(
        all_gather(features.contiguous()),
        dim=0,
    )


def gather_ids(ids):
    if not dist.is_initialized():
        return ids

    gathered = [
        torch.empty_like(ids)
        for _ in range(dist.get_world_size())
    ]

    dist.all_gather(
        gathered,
        ids.contiguous(),
    )

    return torch.cat(gathered)


def multi_positive_loss(
    logits,
    positive_mask,
):
    positive_logits = logits.masked_fill(
        ~positive_mask,
        float("-inf"),
    )

    numerator = torch.logsumexp(
        positive_logits,
        dim=-1,
    )

    denominator = torch.logsumexp(
        logits,
        dim=-1,
    )

    return (
        denominator - numerator
    ).mean()


def image_text_contrastive_loss(
    image_features,
    text_features,
    image_ids,
    temperature=0.07,
):
    if temperature <= 0:
        raise ValueError(
            "Temperature must be positive."
        )

    image_features = F.normalize(
        image_features.float(),
        dim=-1,
    )

    text_features = F.normalize(
        text_features.float(),
        dim=-1,
    )

    global_images = gather_features(
        image_features
    )

    global_text = gather_features(
        text_features
    )

    global_ids = gather_ids(image_ids)

    positives = (
        image_ids[:, None]
        == global_ids[None, :]
    )

    image_logits = (
        image_features @ global_text.T
    ) / temperature

    text_logits = (
        text_features @ global_images.T
    ) / temperature

    image_loss = multi_positive_loss(
        image_logits,
        positives,
    )

    text_loss = multi_positive_loss(
        text_logits,
        positives,
    )

    return (
        image_loss + text_loss
    ) / 2


def image_text_matching_loss(
    matched_losses,
    mismatched_losses,
    margin=0.1,
):
    return F.relu(
        margin
        + matched_losses
        - mismatched_losses
    ).mean()


def combined_alignment_loss(
    output,
    batch,
    config,
):
    matched_losses = caption_loss_per_example(
        output["matched_logits"],
        batch["targets"],
    )

    mismatched_losses = (
        caption_loss_per_example(
            output["mismatched_logits"],
            batch["targets"],
        )
    )

    caption_loss = matched_losses.mean()

    contrastive_loss = (
        image_text_contrastive_loss(
            image_features=output[
                "image_features"
            ],
            text_features=output[
                "text_features"
            ],
            image_ids=batch["image_ids"],
            temperature=config.temperature,
        )
    )

    matching_loss = image_text_matching_loss(
        matched_losses,
        mismatched_losses,
        margin=config.matching_margin,
    )

    total_loss = (
        config.caption_weight
        * caption_loss

        + config.contrastive_weight
        * contrastive_loss

        + config.matching_weight
        * matching_loss
    )

    image_gain = (
        mismatched_losses - matched_losses
    ).mean()

    matching_accuracy = (
        matched_losses < mismatched_losses
    ).float().mean()

    return {
        "loss": total_loss,

        "caption": caption_loss.detach(),

        "contrastive": contrastive_loss.detach(),

        "matching": matching_loss.detach(),

        "image_gain": image_gain.detach(),

        "matching_accuracy": (
            matching_accuracy.detach()
        ),
    }