from contextlib import nullcontext

import torch

from training.distributed import (
    all_ranks_finite,
    distributed_sum,
)

from training.optimizer import clip_gradients


def move_batch(batch, device):
    return {
        key: (
            value.to(
                device,
                non_blocking=True,
            )
            if torch.is_tensor(value)
            else value
        )
        for key, value in batch.items()
    }


def forward_batch(model, batch):
    kwargs = {
        "input_ids": batch["input_ids"],
        "targets": batch["targets"],
    }

    if "images" in batch:
        kwargs["images"] = batch["images"]

    if "attention_mask" in batch:
        kwargs["attention_mask"] = (
            batch["attention_mask"]
        )

    return model(**kwargs)


def train_update(
    model,
    batches,
    optimizer,
    scheduler,
    device,
    max_grad_norm=1.0,
):
    model.train()

    optimizer.zero_grad(set_to_none=True)

    if not batches:
        raise ValueError(
            "No micro-batches supplied."
        )

    local_count = sum(
        int(batch["targets"].ne(-100).sum())
        for batch in batches
    )

    global_count_tensor = distributed_sum(
        torch.tensor(
            local_count,
            device=device,
            dtype=torch.long,
        )
    )

    global_count = int(
        global_count_tensor.item()
    )

    if global_count == 0:
        raise RuntimeError(
            "No supervised tokens in update."
        )

    world_size = (
        torch.distributed.get_world_size()
        if torch.distributed.is_initialized()
        else 1
    )

    local_loss_sum = torch.zeros(
        (),
        device=device,
        dtype=torch.float64,
    )

    for index, cpu_batch in enumerate(batches):
        batch = move_batch(
            cpu_batch,
            device,
        )

        supervised_tokens = int(
            cpu_batch["targets"].ne(-100).sum()
        )

        final_micro_step = (
            index == len(batches) - 1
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
                output = forward_batch(
                    model,
                    batch,
                )

                loss = output["loss"]

                if supervised_tokens == 0:
                    # Preserve the computation graph.
                    loss = output["logits"].float().sum() * 0

                normalized_loss = loss * (
                    supervised_tokens
                    * world_size
                    / global_count
                )

            finite = all_ranks_finite(
                normalized_loss
            )

            if not finite:
                # Complete outstanding DDP backward hooks
                # before discarding the update.
                safe_loss = (
                    torch.nan_to_num(
                        output["logits"].float(),
                        nan=0.0,
                        posinf=0.0,
                        neginf=0.0,
                    )
                    * 0.0
                ).sum()

                safe_loss.backward()

                optimizer.zero_grad(
                    set_to_none=True
                )

                return {
                    "success": False,
                    "reason": "nonfinite_loss",
                    "tokens": 0,
                }

            normalized_loss.backward()

            local_loss_sum += (
                loss.detach().double()
                * supervised_tokens
            )

            del output
            del loss
            del normalized_loss

    grad_norm = clip_gradients(
        model,
        max_grad_norm=max_grad_norm,
    )

    if not all_ranks_finite(grad_norm):
        optimizer.zero_grad(
            set_to_none=True
        )

        return {
            "success": False,
            "reason": "nonfinite_gradient",
            "tokens": 0,
        }

    learning_rate = optimizer.param_groups[0]["lr"]

    optimizer.step()
    scheduler.step()

    optimizer.zero_grad(set_to_none=True)

    global_loss_sum = distributed_sum(
        local_loss_sum
    )

    return {
        "success": True,
        "loss": (
            global_loss_sum.item()
            / global_count
        ),
        "grad_norm": grad_norm.item(),
        "lr": learning_rate,
        "tokens": global_count,
    }


@torch.inference_mode()
def evaluate_loss(
    model,
    loader,
    device,
    max_batches=None,
):
    was_training = model.training

    model.eval()

    loss_sum = torch.zeros(
        (),
        device=device,
        dtype=torch.float64,
    )

    token_count = torch.zeros(
        (),
        device=device,
        dtype=torch.long,
    )

    for index, batch in enumerate(loader):
        if (
            max_batches is not None
            and index >= max_batches
        ):
            break

        batch = move_batch(
            batch,
            device,
        )

        supervised = batch["targets"].ne(-100).sum()

        with torch.autocast(
            device_type="cuda",
            dtype=torch.bfloat16,
        ):
            output = forward_batch(
                model,
                batch,
            )

        if supervised.item() > 0:
            loss_sum += (
                output["loss"].double()
                * supervised
            )

            token_count += supervised

    loss_sum = distributed_sum(loss_sum)
    token_count = distributed_sum(token_count)

    model.train(was_training)

    if token_count.item() == 0:
        raise RuntimeError(
            "Empty validation dataset."
        )

    loss = loss_sum / token_count

    if not torch.isfinite(loss):
        raise RuntimeError(
            "Non-finite validation loss."
        )

    return loss.item()