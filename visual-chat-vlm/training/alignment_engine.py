from contextlib import nullcontext

import torch

from training.engine import move_batch

from training.distributed import (
    distributed_mean,
    all_ranks_finite,
)

from training.optimizer import clip_gradients

from training.alignment_losses import (
    combined_alignment_loss,
)


def train_alignment_update(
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
            "No alignment batches supplied."
        )

    accumulation_steps = len(batches)

    metrics = torch.zeros(
        6,
        device=device,
        dtype=torch.float64,
    )

    for index, cpu_batch in enumerate(batches):
        batch = move_batch(
            cpu_batch,
            device,
        )

        final_micro_step = (
            index == accumulation_steps - 1
        )

        synchronization = (
            model.no_sync()
            if (
                hasattr(model, "no_sync")
                and not final_micro_step
            )
            else nullcontext()
        )

        with synchronization:
            with torch.autocast(
                device_type="cuda",
                dtype=torch.bfloat16,
            ):
                output = model(
                    images=batch["images"],

                    input_ids=batch["input_ids"],

                    targets=batch["targets"],

                    attention_mask=batch[
                        "attention_mask"
                    ],

                    caption_ids=batch[
                        "caption_ids"
                    ],

                    caption_mask=batch[
                        "caption_mask"
                    ],

                    image_ids=batch["image_ids"],
                )

            losses = combined_alignment_loss(
                output=output,
                batch=batch,
                config=config,
            )

            loss = (
                losses["loss"]
                / accumulation_steps
            )

            if not all_ranks_finite(loss):
                raise FloatingPointError(
                    "Non-finite alignment loss."
                )

            loss.backward()

            metrics += torch.stack([
                losses["loss"].detach(),
                losses["caption"],
                losses["contrastive"],
                losses["matching"],
                losses["image_gain"],
                losses["matching_accuracy"],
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

    learning_rates = {
        group["group_name"]: group["lr"]
        for group in optimizer.param_groups
    }

    optimizer.step()

    scheduler.step()

    optimizer.zero_grad(set_to_none=True)

    metrics = distributed_mean(
        metrics / accumulation_steps
    )

    return {
        "success": True,

        "loss": metrics[0].item(),

        "caption_loss": metrics[1].item(),

        "contrastive_loss": metrics[2].item(),

        "matching_loss": metrics[3].item(),

        "image_gain": metrics[4].item(),

        "matching_accuracy": metrics[5].item(),

        "grad_norm": grad_norm.item(),

        "learning_rates": learning_rates,
    }