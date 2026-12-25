import math

import torch

from training.distributed import (
    distributed_sum,
    unwrap_model,
)

from training.engine import move_batch

from training.alignment_losses import (
    caption_loss_per_example,
)


@torch.inference_mode()
def evaluate_alignment(
    model,
    loader,
    device,
):
    was_training = model.training

    model.eval()

    raw_model = unwrap_model(model)

    vlm = raw_model.vlm

    stats = torch.zeros(
        7,
        device=device,
        dtype=torch.float64,
    )

    for batch in loader:
        batch = move_batch(
            batch,
            device,
        )

        images = batch["images"]
        targets = batch["targets"]

        batch_size = images.size(0)

        with torch.autocast(
            device_type="cuda",
            dtype=torch.bfloat16,
        ):
            image_tokens = vlm.encode_image(
                images
            )

            matched = vlm(
                input_ids=batch["input_ids"],
                image_tokens=image_tokens,
                attention_mask=batch[
                    "attention_mask"
                ],
            )

            text_only = vlm(
                input_ids=batch["input_ids"],
                attention_mask=batch[
                    "attention_mask"
                ],
            )

            if batch_size > 1:
                shuffled = vlm(
                    input_ids=batch["input_ids"],
                    image_tokens=image_tokens.roll(
                        1,
                        dims=0,
                    ),
                    attention_mask=batch[
                        "attention_mask"
                    ],
                )

        matched_losses = caption_loss_per_example(
            matched["logits"],
            targets,
        )

        text_losses = caption_loss_per_example(
            text_only["logits"],
            targets,
        )

        stats[0] += matched_losses.sum()
        stats[1] += text_losses.sum()
        stats[2] += batch_size

        if batch_size > 1:
            shuffled_losses = (
                caption_loss_per_example(
                    shuffled["logits"],
                    targets,
                )
            )

            stats[3] += shuffled_losses.sum()

            stats[4] += (
                matched_losses < shuffled_losses
            ).sum()

            stats[5] += batch_size

            stats[6] += matched_losses.sum()

    stats = distributed_sum(stats)

    if stats[2].item() == 0:
        raise RuntimeError(
            "No alignment validation examples."
        )

    if stats[5].item() == 0:
        raise RuntimeError(
            "No valid shuffled image pairs."
        )

    if not torch.isfinite(stats).all():
        raise RuntimeError(
            "Non-finite alignment metrics."
        )

    matched_loss = (
        stats[0] / stats[2]
    ).item()

    text_only_loss = (
        stats[1] / stats[2]
    ).item()

    shuffled_loss = (
        stats[3] / stats[5]
    ).item()

    paired_matched_loss = (
        stats[6] / stats[5]
    ).item()

    matching_accuracy = (
        stats[4] / stats[5]
    ).item()

    model.train(was_training)

    return {
        "matched_loss": matched_loss,

        "shuffled_loss": shuffled_loss,

        "text_only_loss": text_only_loss,

        "image_gain": (
            shuffled_loss
            - paired_matched_loss
        ),

        "visual_improvement": (
            text_only_loss
            - matched_loss
        ),

        "matching_accuracy": matching_accuracy,

        "caption_perplexity": math.exp(
            min(matched_loss, 30.0)
        ),

        "images": int(stats[2].item()),

        "paired_images": int(stats[5].item()),
    }