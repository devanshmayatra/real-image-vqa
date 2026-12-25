from dataclasses import dataclass


@dataclass(frozen=True)
class AlignmentConfig:
    # Dataset
    image_size: int = 224
    max_text_length: int = 192

    # Optimization
    batch_size: int = 16
    accumulation_steps: int = 4
    epochs: int = 5
    num_workers: int = 4

    learning_rate: float = 1e-3
    weight_decay: float = 0.05

    warmup_ratio: float = 0.05
    min_lr_ratio: float = 0.1
    max_grad_norm: float = 1.0

    # Alignment objectives
    caption_weight: float = 1.0
    contrastive_weight: float = 0.1
    matching_weight: float = 0.2

    temperature: float = 0.07
    matching_margin: float = 0.1

    # Diagnostics
    eval_every: int = 500
    log_every: int = 20

    seed: int = 42


ALIGNMENT_CONFIG = AlignmentConfig()