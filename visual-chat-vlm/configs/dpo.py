from dataclasses import dataclass


@dataclass(frozen=True)
class DPOConfig:
    image_size: int = 336

    max_text_length: int = 512
    max_response_length: int = 128

    # Optimization
    epochs: int = 1

    batch_size: int = 2
    accumulation_steps: int = 16

    learning_rate: float = 1e-6
    projector_lr: float = 3e-6

    weight_decay: float = 0.01

    warmup_ratio: float = 0.05
    min_lr_ratio: float = 0.1

    max_grad_norm: float = 1.0

    # Preference optimization
    beta: float = 0.1

    # Optional supervised regularization
    sft_weight: float = 0.0

    # Infrastructure
    num_workers: int = 4

    checkpoint_minutes: int = 30
    log_every: int = 10

    seed: int = 42


DPO_CONFIG = DPOConfig()