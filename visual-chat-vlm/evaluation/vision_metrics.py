import torch
import torch.nn.functional as F
import torch.distributed as dist

from training.distributed import (
    unwrap_model,
    distributed_sum,
)


def average_precision(scores, targets):
    scores = scores.float()
    targets = targets.float()

    positives = targets.sum()

    if positives.item() == 0:
        return None

    order = torch.argsort(
        scores,
        descending=True,
    )

    sorted_scores = scores[order]
    sorted_targets = targets[order]

    true_positives = sorted_targets.cumsum(
        dim=0
    )

    positions = torch.arange(
        1,
        len(sorted_targets) + 1,
        device=scores.device,
        dtype=torch.float32,
    )

    # Evaluate at distinct score thresholds.
    ends = torch.ones(
        len(sorted_scores),
        dtype=torch.bool,
        device=scores.device,
    )

    ends[:-1] = (
        sorted_scores[:-1]
        != sorted_scores[1:]
    )

    tp = true_positives[ends]

    precision = tp / positions[ends]

    previous_tp = torch.cat([
        torch.zeros_like(tp[:1]),
        tp[:-1],
    ])

    recall_change = (
        tp - previous_tp
    ) / positives

    return (
        precision * recall_change
    ).sum().item()


def mean_average_precision(
    scores,
    targets,
    class_names,
):
    per_class = {}

    for index, name in enumerate(class_names):
        ap = average_precision(
            scores[:, index],
            targets[:, index],
        )

        if ap is not None:
            per_class[name] = ap

    if not per_class:
        raise RuntimeError(
            "No positive classes in validation."
        )

    mean_ap = (
        sum(per_class.values())
        / len(per_class)
    )

    return mean_ap, per_class


def center_hits(
    center_logits,
    center_targets,
):
    batch_size, classes, height, width = (
        center_logits.shape
    )

    scores = center_logits.float().reshape(
        batch_size,
        classes,
        height * width,
    )

    targets = center_targets.reshape(
        batch_size,
        classes,
        height * width,
    )

    predicted_indices = scores.argmax(
        dim=-1,
        keepdim=True,
    )

    active_classes = targets.eq(
        1.0
    ).any(dim=-1)

    selected = targets.gather(
        dim=-1,
        index=predicted_indices,
    ).squeeze(-1)

    correct = (
        selected.eq(1.0)
        & active_classes
    )

    return (
        correct.sum(),
        active_classes.sum(),
    )


@torch.inference_mode()
def evaluate_vision(
    model,
    loader,
    device,
    class_names,
):
    was_training = model.training

    model.eval()

    raw_model = unwrap_model(model)

    stored_scores = []
    stored_targets = []

    stats = torch.zeros(
        4,
        device=device,
        dtype=torch.float64,
    )

    for batch in loader:
        images = batch["images"].to(
            device,
            non_blocking=True,
        )

        class_targets = batch[
            "class_targets"
        ].to(
            device,
            non_blocking=True,
        )

        center_targets = batch[
            "center_targets"
        ].to(
            device,
            non_blocking=True,
        )

        with torch.autocast(
            device_type="cuda",
            dtype=torch.bfloat16,
        ):
            output = raw_model(images)

        logits = output["class_logits"].float()

        loss = F.binary_cross_entropy_with_logits(
            logits,
            class_targets.float(),
            reduction="sum",
        )

        hits, total = center_hits(
            output["center_logits"],
            center_targets,
        )

        stats[0] += loss.double()
        stats[1] += class_targets.numel()
        stats[2] += hits.double()
        stats[3] += total.double()

        stored_scores.append(
            logits.cpu()
        )

        stored_targets.append(
            class_targets.cpu()
        )

    num_classes = len(class_names)

    scores = (
        torch.cat(stored_scores)
        if stored_scores
        else torch.empty(0, num_classes)
    )

    targets = (
        torch.cat(stored_targets)
        if stored_targets
        else torch.empty(0, num_classes)
    )

    if dist.is_initialized():
        gathered = [
            None
            for _ in range(dist.get_world_size())
        ]

        dist.all_gather_object(
            gathered,
            (scores, targets),
        )

        scores = torch.cat([
            item[0] for item in gathered
        ])

        targets = torch.cat([
            item[1] for item in gathered
        ])

    stats = distributed_sum(stats)

    if len(scores) == 0:
        raise RuntimeError(
            "Empty validation dataset."
        )

    if not torch.isfinite(scores).all():
        raise RuntimeError(
            "Non-finite validation predictions."
        )

    mean_ap, per_class = mean_average_precision(
        scores,
        targets,
        class_names,
    )

    frequency_scores = targets.mean(
        dim=0,
        keepdim=True,
    ).expand_as(targets)

    baseline, _ = mean_average_precision(
        frequency_scores,
        targets,
        class_names,
    )

    metrics = {
        "classification_loss": (
            stats[0] / stats[1].clamp_min(1)
        ).item(),

        "map": mean_ap,

        "frequency_baseline": baseline,

        "center_accuracy": (
            stats[2] / stats[3].clamp_min(1)
        ).item(),

        "center_hits": int(stats[2].item()),

        "center_total": int(stats[3].item()),

        "evaluated_classes": len(per_class),

        "images": len(scores),

        "per_class_ap": per_class,
    }

    model.train(was_training)

    return metrics