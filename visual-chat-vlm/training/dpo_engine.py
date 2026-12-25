from contextlib import nullcontext

import torch

from training.engine import move_batch

from training.distributed import (
    all_ranks_finite,
    distributed_mean,
)

from training.optimizer import clip_gradients

from training.dpo_loss import dpo_loss


def train_dpo_update(
    policy,
    reference,
    batches,
    optimizer,
    scheduler,
    device,
    config,
):
    policy.train()
    reference.eval()

    optimizer.zero_grad(set_to_none=True)

    if not batches:
        raise ValueError(
            "Empty preference batch."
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

        final_step = (
            index == accumulation_steps - 1
        )

        synchronization = (
            policy.no_sync()
            if (
                hasattr(policy, "no_sync")
                and not final_step
            )
            else nullcontext()
        )

        with torch.no_grad():
            with torch.autocast(
                device_type="cuda",
                dtype=torch.bfloat16,
            ):
                reference_output = reference(
                    **batch
                )

        with synchronization:
            with torch.autocast(
                device_type="cuda",
                dtype=torch.bfloat16,
            ):
                policy_output = policy(
                    **batch
                )

            result = dpo_loss(
                policy_chosen=(
                    policy_output["chosen"]
                ),

                policy_rejected=(
                    policy_output["rejected"]
                ),

                reference_chosen=(
                    reference_output["chosen"]
                ),

                reference_rejected=(
                    reference_output["rejected"]
                ),

                beta=config.beta,
            )

            chosen_sft_loss = -(
                policy_output["chosen"]
                / policy_output[
                    "chosen_token_counts"
                ].float()
            ).mean()

            combined_loss = (
                result["loss"]
                + config.sft_weight
                * chosen_sft_loss
            )

            loss = (
                combined_loss
                / accumulation_steps
            )

            if not all_ranks_finite(loss):
                raise FloatingPointError(
                    "Non-finite preference loss."
                )

            loss.backward()

            metrics += torch.stack([
                result["loss"].detach(),
                result["chosen_reward"],
                result["rejected_reward"],
                result["reward_margin"],
                result["reward_accuracy"],
                chosen_sft_loss.detach(),
            ]).double()

            del policy_output
            del reference_output
            del result
            del loss
            del combined_loss

    grad_norm = clip_gradients(
        policy,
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

    optimizer.step()
    scheduler.step()

    optimizer.zero_grad(
        set_to_none=True
    )

    metrics = distributed_mean(
        metrics / accumulation_steps
    )

    return {
        "success": True,

        "dpo_loss": metrics[0].item(),

        "chosen_reward": metrics[1].item(),

        "rejected_reward": metrics[2].item(),

        "reward_margin": metrics[3].item(),

        "reward_accuracy": metrics[4].item(),

        "chosen_sft_loss": metrics[5].item(),

        "grad_norm": grad_norm.item(),
    }