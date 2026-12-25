from contextlib import nullcontext

import torch

from training.distributed import (
    distributed_mean,
    all_ranks_finite,
)

from training.optimizer import clip_gradients

from training.vision_losses import (
    combined_vision_loss,
)


def train_vision_update(
    model,
    batches,
    optimizer,
    scheduler,
    device,
    config,
):
    model.train()

    optimizer.zero_grad(set_to_none=True)

    if not batches:
        raise ValueError(
            "Empty accumulation window."
        )

    metrics = torch.zeros(
        5,
        device=device,
        dtype=torch.float64,
    )

    accumulation_steps = len(batches)

    for index, batch in enumerate(batches):
        images = batch["images"].to(
            device,
            non_blocking=True,
        )

        second_view = batch[
            "contrastive_view"
        ].to(
            device,
            non_blocking=True,
        )

        targets = {
            "class_targets": batch[
                "class_targets"
            ].to(
                device,
                non_blocking=True,
            ),

            "center_targets": batch[
                "center_targets"
            ].to(
                device,
                non_blocking=True,
            ),
        }

        last_step = (
            index == accumulation_steps - 1
        )

        synchronization = (
            model.no_sync()
            if (
                hasattr(model, "no_sync")
                and not last_step
            )
            else nullcontext()
        )

        with synchronization:
            with torch.autocast(
                device_type="cuda",
                dtype=torch.bfloat16,
            ):
                output = model(
                    images,
                    contrastive_view=second_view,
                )

            losses = combined_vision_loss(
                output=output,
                batch=targets,
                config=config,
            )

            loss = (
                losses["loss"]
                / accumulation_steps
            )

            if not all_ranks_finite(loss):
                raise FloatingPointError(
                    "Non-finite vision loss."
                )

            loss.backward()

            metrics += torch.stack([
                losses["loss"].detach(),
                losses["classification"],
                losses["contrastive"],
                losses["reconstruction"],
                losses["localization"],
            ]).double()

            del output
            del losses
            del loss

    grad_norm = clip_gradients(
        model,
        max_grad_norm=config.max_grad_norm,
    )

    if not all_ranks_finite(grad_norm):
        optimizer.zero_grad(
            set_to_none=True
        )

        return {
            "success": False,
            "reason": "nonfinite_gradient",
        }

    lr = optimizer.param_groups[0]["lr"]

    optimizer.step()
    scheduler.step()

    optimizer.zero_grad(set_to_none=True)

    metrics = distributed_mean(
        metrics / accumulation_steps
    )

    return {
        "success": True,
        "loss": metrics[0].item(),
        "classification": metrics[1].item(),
        "contrastive": metrics[2].item(),
        "reconstruction": metrics[3].item(),
        "localization": metrics[4].item(),
        "grad_norm": grad_norm.item(),
        "lr": lr,
    }