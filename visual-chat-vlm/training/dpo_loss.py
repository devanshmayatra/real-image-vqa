import torch
import torch.nn.functional as F


def sequence_log_probabilities(
    logits,
    targets,
):
    if logits.shape[:2] != targets.shape:
        raise ValueError(
            "Logits and targets do not align."
        )

    batch_size, seq_len, vocab_size = (
        logits.shape
    )

    token_losses = F.cross_entropy(
        logits.float().reshape(
            -1,
            vocab_size,
        ),

        targets.reshape(-1),

        reduction="none",

        ignore_index=-100,
    )

    token_losses = token_losses.reshape(
        batch_size,
        seq_len,
    )

    valid = targets.ne(-100)

    token_counts = valid.sum(dim=1)

    if (token_counts == 0).any():
        raise ValueError(
            "Response has no supervised tokens."
        )

    log_probs = -token_losses.sum(
        dim=1
    )

    return log_probs, token_counts


def dpo_loss(
    policy_chosen,
    policy_rejected,
    reference_chosen,
    reference_rejected,
    beta=0.1,
):
    if beta <= 0:
        raise ValueError(
            "DPO beta must be positive."
        )

    policy_ratio = (
        policy_chosen - policy_rejected
    )

    reference_ratio = (
        reference_chosen
        - reference_rejected
    )

    preference_logits = beta * (
        policy_ratio - reference_ratio
    )

    loss = -F.logsigmoid(
        preference_logits
    ).mean()

    chosen_rewards = beta * (
        policy_chosen.detach()
        - reference_chosen.detach()
    )

    rejected_rewards = beta * (
        policy_rejected.detach()
        - reference_rejected.detach()
    )

    reward_margin = (
        chosen_rewards - rejected_rewards
    )

    reward_accuracy = (
        chosen_rewards > rejected_rewards
    ).float().mean()

    return {
        "loss": loss,

        "chosen_reward": (
            chosen_rewards.mean()
        ),

        "rejected_reward": (
            rejected_rewards.mean()
        ),

        "reward_margin": (
            reward_margin.mean()
        ),

        "reward_accuracy": reward_accuracy,
    }