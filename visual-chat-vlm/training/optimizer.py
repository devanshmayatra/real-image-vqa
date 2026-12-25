import inspect

import torch
import torch.nn as nn


def parameter_groups(
    model,
    learning_rate,
    weight_decay,
    component_lrs=None,
):
    component_lrs = component_lrs or {}

    groups = {}
    seen = set()

    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue

        if id(parameter) in seen:
            continue

        seen.add(id(parameter))

        clean_name = name.removeprefix("module.")
        clean_name = clean_name.removeprefix("vlm.")

        component = clean_name.split(".")[0]

        lr = component_lrs.get(
            component,
            learning_rate,
        )

        no_decay = (
            parameter.ndim < 2
            or clean_name.endswith(".bias")
            or "position_embedding" in clean_name
            or "pos_embed" in clean_name
        )

        decay = 0.0 if no_decay else weight_decay

        key = (component, lr, decay)

        if key not in groups:
            groups[key] = {
                "params": [],
                "lr": lr,
                "initial_lr": lr,
                "weight_decay": decay,
                "group_name": (
                    f"{component}_"
                    f"{'no_decay' if no_decay else 'decay'}"
                ),
            }

        groups[key]["params"].append(parameter)

    if not groups:
        raise RuntimeError(
            "No trainable parameters found."
        )

    return list(groups.values())


def build_optimizer(
    model,
    learning_rate=3e-4,
    weight_decay=0.1,
    betas=(0.9, 0.95),
    eps=1e-8,
    component_lrs=None,
    use_fused=True,
):
    groups = parameter_groups(
        model=model,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        component_lrs=component_lrs,
    )

    supports_fused = (
        "fused"
        in inspect.signature(
            torch.optim.AdamW
        ).parameters
    )

    all_cuda = all(
        parameter.is_cuda
        for group in groups
        for parameter in group["params"]
    )

    fused = (
        use_fused
        and supports_fused
        and all_cuda
    )

    kwargs = {
        "lr": learning_rate,
        "betas": betas,
        "eps": eps,
    }

    if fused:
        kwargs["fused"] = True

    optimizer = torch.optim.AdamW(
        groups,
        **kwargs,
    )

    return optimizer


def print_optimizer_summary(optimizer):
    print("=" * 75)

    print(
        f"{'Parameter group':<30}"
        f"{'Parameters':>16}"
        f"{'LR':>14}"
        f"{'Decay':>12}"
    )

    print("-" * 75)

    for group in optimizer.param_groups:
        count = sum(
            parameter.numel()
            for parameter in group["params"]
        )

        print(
            f"{group['group_name']:<30}"
            f"{count:>16,}"
            f"{group['lr']:>14.2e}"
            f"{group['weight_decay']:>12.4f}"
        )

    print("=" * 75)

    print(
        f"Fused AdamW: "
        f"{optimizer.defaults.get('fused', False)}"
    )


def clip_gradients(
    model,
    max_grad_norm=1.0,
):
    parameters = [
        parameter
        for parameter in model.parameters()
        if (
            parameter.requires_grad
            and parameter.grad is not None
        )
    ]

    if not parameters:
        raise RuntimeError(
            "No gradients available for clipping."
        )

    grad_norm = nn.utils.clip_grad_norm_(
        parameters,
        max_norm=max_grad_norm,
        norm_type=2.0,
        error_if_nonfinite=False,
    )

    return grad_norm