import torch

from training.engine import move_batch

from training.distributed import (
    distributed_sum,
    unwrap_model,
)

from training.dpo_loss import dpo_loss


@torch.inference_mode()
def evaluate_preferences(
    policy,
    reference,
    loader,
    device,
    beta=0.1,
    max_batches=None,
):
    was_training = policy.training

    policy.eval()
    reference.eval()

    raw_policy = unwrap_model(policy)

    stats = torch.zeros(
        9,
        dtype=torch.float64,
        device=device,
    )

    for index, cpu_batch in enumerate(loader):
        if (
            max_batches is not None
            and index >= max_batches
        ):
            break

        batch = move_batch(
            cpu_batch,
            device,
        )

        with torch.autocast(
            device_type="cuda",
            dtype=torch.bfloat16,
        ):
            policy_output = raw_policy(
                **batch
            )

            reference_output = reference(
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

            beta=beta,
        )

        batch_size = batch["images"].size(0)

        policy_correct = (
            policy_output["chosen"]
            > policy_output["rejected"]
        ).sum()

        reference_correct = (
            reference_output["chosen"]
            > reference_output["rejected"]
        ).sum()

        chosen_nll = -(
            policy_output["chosen"]
            / policy_output[
                "chosen_token_counts"
            ].float()
        ).sum()

        stats[0] += result["loss"] * batch_size

        stats[1] += (
            result["reward_accuracy"]
            * batch_size
        )

        stats[2] += (
            result["reward_margin"]
            * batch_size
        )

        stats[3] += (
            result["chosen_reward"]
            * batch_size
        )

        stats[4] += (
            result["rejected_reward"]
            * batch_size
        )

        stats[5] += policy_correct
        stats[6] += reference_correct
        stats[7] += chosen_nll
        stats[8] += batch_size

    stats = distributed_sum(stats)

    if stats[8].item() == 0:
        raise RuntimeError(
            "Empty preference validation set."
        )

    if not torch.isfinite(stats).all():
        raise RuntimeError(
            "Non-finite preference metrics."
        )

    count = stats[8]

    metrics = {
        "dpo_loss": (
            stats[0] / count
        ).item(),

        "reward_accuracy": (
            stats[1] / count
        ).item(),

        "reward_margin": (
            stats[2] / count
        ).item(),

        "chosen_reward": (
            stats[3] / count
        ).item(),

        "rejected_reward": (
            stats[4] / count
        ).item(),

        "policy_accuracy": (
            stats[5] / count
        ).item(),

        "reference_accuracy": (
            stats[6] / count
        ).item(),

        "chosen_nll": (
            stats[7] / count
        ).item(),

        "preference_pairs": int(
            count.item()
        ),
    }

    metrics["accuracy_gain"] = (
        metrics["policy_accuracy"]
        - metrics["reference_accuracy"]
    )

    policy.train(was_training)

    return metrics