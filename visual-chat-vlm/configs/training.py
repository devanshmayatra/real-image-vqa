from dataclasses import dataclass, asdict
from typing import Optional


@dataclass(frozen=True)
class TrainingConfig:
    # Reproducibility
    seed: int = 42

    # Distributed training
    world_size: int = 4
    distributed_backend: str = "nccl"

    # Precision
    precision: str = "bf16"
    allow_tf32: bool = True

    # Optimizer
    optimizer: str = "adamw"
    beta1: float = 0.9
    beta2: float = 0.95
    epsilon: float = 1e-8
    weight_decay: float = 0.1

    # Stability
    max_grad_norm: float = 1.0
    max_consecutive_nonfinite: int = 3

    # Scheduler
    scheduler: str = "cosine"
    warmup_ratio: float = 0.03
    min_lr_ratio: float = 0.1

    # Language pretraining
    language_lr: float = 3e-4
    sequence_length: int = 2048
    global_batch_tokens: int = 524288
    micro_batch_size: int = 4

    # Vision pretraining
    vision_lr: float = 3e-4
    vision_batch_size: int = 64
    vision_weight_decay: float = 0.05

    # Alignment
    projector_lr: float = 1e-3
    alignment_lr: float = 2e-5
    vision_finetune_lr: float = 5e-6

    # Instruction tuning
    sft_lr: float = 1e-5
    sft_weight_decay: float = 0.01
    sft_epochs: int = 2

    # Reasoning
    reasoning_lr: float = 5e-6

    # Preference optimization
    dpo_lr: float = 1e-6
    dpo_beta: float = 0.1

    # Data loading
    num_workers: int = 4
    pin_memory: bool = True
    prefetch_factor: int = 2

    # Checkpointing
    checkpoint_interval_minutes: int = 30
    eval_interval_steps: int = 500
    log_interval_steps: int = 10
    auto_resume: bool = True

    # Resource limits
    gpu_su_per_hour: int = 144
    authorized_su_budget: Optional[int] = None

    # Reserve time for downstream stages
    downstream_reserve_hours: float = 20.0

    @property
    def gradient_accumulation_steps(self):
        tokens_per_micro_step = (
            self.micro_batch_size
            * self.sequence_length
            * self.world_size
        )

        if self.global_batch_tokens % tokens_per_micro_step:
            raise ValueError(
                "Global token batch must be divisible "
                "by the distributed micro-batch."
            )

        return (
            self.global_batch_tokens
            // tokens_per_micro_step
        )

    @property
    def hourly_gpu_cost(self):
        return self.world_size * self.gpu_su_per_hour

    @property
    def max_gpu_hours(self):
        if self.authorized_su_budget is None:
            return None

        return (
            self.authorized_su_budget
            / self.hourly_gpu_cost
        )

    def to_dict(self):
        return asdict(self)


TRAINING_CONFIG = TrainingConfig()