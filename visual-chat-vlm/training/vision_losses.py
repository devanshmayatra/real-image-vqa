import torch

import torch.nn.functional as F
import torch.distributed as dist

from torch.distributed.nn.functional import (
    all_gather,
)


def classification_loss(
    logits,
    targets,
    pos_weight=None,
):
    return F.binary_cross_entropy_with_logits(
        logits.float(),
        targets.float(),
        pos_weight=pos_weight,
    )


def gather_embeddings(features):
    if (
        not dist.is_available()
        or not dist.is_initialized()
    ):
        return features

    gathered = all_gather(
        features.contiguous()
    )

    return torch.cat(
        gathered,
        dim=0,
    )


def distributed_simclr_loss(
    projection_a,
    projection_b,
    temperature=0.2,
):
    if temperature <= 0:
        raise ValueError(
            "Temperature must be positive."
        )

    batch_size = projection_a.size(0)

    rank = (
        dist.get_rank()
        if dist.is_initialized()
        else 0
    )

    projection_a = F.normalize(
        projection_a.float(),
        dim=-1,
    )

    projection_b = F.normalize(
        projection_b.float(),
        dim=-1,
    )

    global_a = gather_embeddings(
        projection_a
    )

    global_b = gather_embeddings(
        projection_b
    )

    global_batch = global_a.size(0)

    local_features = torch.cat(
        (projection_a, projection_b),
        dim=0,
    )

    global_features = torch.cat(
        (global_a, global_b),
        dim=0,
    )

    with torch.autocast(
        device_type=projection_a.device.type,
        enabled=False,
    ):
        logits = (
            local_features.float()
            @ global_features.float().T
        ) / temperature

    indices = torch.arange(
        batch_size,
        device=logits.device,
    )

    global_indices = (
        rank * batch_size + indices
    )

    self_indices = torch.cat(
        (
            global_indices,
            global_indices + global_batch,
        )
    )

    positive_indices = torch.cat(
        (
            global_indices + global_batch,
            global_indices,
        )
    )

    rows = torch.arange(
        2 * batch_size,
        device=logits.device,
    )

    self_mask = torch.zeros_like(
        logits,
        dtype=torch.bool,
    )

    self_mask[rows, self_indices] = True

    logits = logits.masked_fill(
        self_mask,
        float("-inf"),
    )

    return F.cross_entropy(
        logits,
        positive_indices,
    )


def masked_reconstruction_loss(
    predictions,
    targets,
    patch_mask,
):
    predictions = predictions.float()
    targets = targets.float()

    mean = targets.mean(
        dim=-1,
        keepdim=True,
    )

    variance = targets.var(
        dim=-1,
        keepdim=True,
        unbiased=False,
    )

    normalized_targets = (
        targets - mean
    ) / torch.sqrt(
        variance + 1e-6
    )

    loss = (
        predictions - normalized_targets
    ).square()

    loss = loss.mean(dim=-1)

    mask = patch_mask.float()

    return (
        (loss * mask).sum()
        / mask.sum().clamp_min(1.0)
    )


def center_focal_loss(
    logits,
    targets,
    alpha=2.0,
    beta=4.0,
):
    logits = logits.float()
    targets = targets.float()

    positives = targets.eq(1.0)
    negatives = targets.lt(1.0)

    probabilities = torch.sigmoid(logits)

    positive_loss = (
        F.logsigmoid(logits)
        * (1.0 - probabilities).pow(alpha)
        * positives.float()
    )

    negative_weights = (
        1.0 - targets
    ).pow(beta)

    negative_loss = (
        F.logsigmoid(-logits)
        * probabilities.pow(alpha)
        * negative_weights
        * negatives.float()
    )

    num_positives = positives.sum().float()

    return -(
        positive_loss.sum()
        + negative_loss.sum()
    ) / num_positives.clamp_min(1.0)


def combined_vision_loss(
    output,
    batch,
    config,
    pos_weight=None,
):
    cls_loss = classification_loss(
        output["class_logits"],
        batch["class_targets"],
        pos_weight=pos_weight,
    )

    contrastive_loss = distributed_simclr_loss(
        output["projection_a"],
        output["projection_b"],
        temperature=config.temperature,
    )

    reconstruction_loss = (
        masked_reconstruction_loss(
            output["reconstruction"],
            output["patch_targets"],
            output["patch_mask"],
        )
    )

    localization_loss = center_focal_loss(
        output["center_logits"],
        batch["center_targets"],
    )

    total_loss = (
        config.classification_weight
        * cls_loss

        + config.contrastive_weight
        * contrastive_loss

        + config.reconstruction_weight
        * reconstruction_loss

        + config.localization_weight
        * localization_loss
    )

    return {
        "loss": total_loss,
        "classification": cls_loss.detach(),
        "contrastive": contrastive_loss.detach(),
        "reconstruction": reconstruction_loss.detach(),
        "localization": localization_loss.detach(),
    }