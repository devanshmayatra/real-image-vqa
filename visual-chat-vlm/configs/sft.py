from dataclasses import dataclass


@dataclass(frozen=True)
class SFTConfig:
    # Model inputs
    image_size: int = 336
    max_text_length: int = 1024

    # Training
    epochs: int = 2
    batch_size: int = 4
    accumulation_steps: int = 16
    num_workers: int = 4

    # Optimization
    language_lr: float = 1e-5
    projector_lr: float = 3e-5
    vision_lr: float = 1e-6

    weight_decay: float = 0.01
    warmup_ratio: float = 0.05
    min_lr_ratio: float = 0.1

    max_grad_norm: float = 1.0

    # Vision adaptation
    unfreeze_vision_layers: int = 4

    # Generation
    max_new_tokens: int = 128
    temperature: float = 0.0

    # Logging
    log_every: int = 10
    checkpoint_minutes: int = 30

    seed: int = 42


SFT_CONFIG = SFTConfig()