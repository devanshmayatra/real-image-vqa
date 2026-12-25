import math


class WarmupCosineScheduler:
    def __init__(
        self,
        optimizer,
        total_steps,
        warmup_ratio=0.03,
        min_lr_ratio=0.1,
    ):
        if total_steps <= 0:
            raise ValueError(
                "total_steps must be positive."
            )

        if not 0 <= warmup_ratio < 1:
            raise ValueError(
                "Invalid warmup ratio."
            )

        if not 0 <= min_lr_ratio <= 1:
            raise ValueError(
                "Invalid minimum LR ratio."
            )

        self.optimizer = optimizer

        self.total_steps = total_steps

        self.warmup_steps = int(
            total_steps * warmup_ratio
        )

        self.min_lr_ratio = min_lr_ratio

        self.base_lrs = [
            group.get(
                "initial_lr",
                group["lr"],
            )
            for group in optimizer.param_groups
        ]

        self.step_count = 0

        self._apply_lr()

    def get_scale(self):
        step = min(
            self.step_count + 1,
            self.total_steps,
        )

        if (
            self.warmup_steps > 0
            and step <= self.warmup_steps
        ):
            return step / self.warmup_steps

        decay_steps = max(
            1,
            self.total_steps - self.warmup_steps,
        )

        progress = (
            step - self.warmup_steps
        ) / decay_steps

        progress = min(
            1.0,
            max(0.0, progress),
        )

        cosine = 0.5 * (
            1.0 + math.cos(math.pi * progress)
        )

        return (
            self.min_lr_ratio
            + (1.0 - self.min_lr_ratio)
            * cosine
        )

    def _apply_lr(self):
        scale = self.get_scale()

        for base_lr, group in zip(
            self.base_lrs,
            self.optimizer.param_groups,
        ):
            group["lr"] = base_lr * scale

    def step(self):
        self.step_count += 1
        self._apply_lr()

    def get_last_lr(self):
        return [
            group["lr"]
            for group in self.optimizer.param_groups
        ]

    def state_dict(self):
        return {
            "total_steps": self.total_steps,
            "warmup_steps": self.warmup_steps,
            "min_lr_ratio": self.min_lr_ratio,
            "base_lrs": self.base_lrs,
            "step_count": self.step_count,
        }

    def load_state_dict(self, state):
        if len(state["base_lrs"]) != len(
            self.optimizer.param_groups
        ):
            raise ValueError(
                "Optimizer parameter groups changed."
            )

        self.total_steps = state["total_steps"]
        self.warmup_steps = state["warmup_steps"]
        self.min_lr_ratio = state["min_lr_ratio"]
        self.base_lrs = state["base_lrs"]
        self.step_count = state["step_count"]

        self._apply_lr()