from dataclasses import dataclass


@dataclass(frozen=True)
class VQAConfig:
    # Input configuration
    image_size: int = 336
    max_text_length: int = 192
    max_answer_tokens: int = 32

    # Training
    epochs: int = 3
    batch_size: int = 8
    accumulation_steps: int = 8
    num_workers: int = 4

    # Differential learning rates
    vision_lr: float = 1e-6
    language_lr: float = 1e-5
    projector_lr: float = 3e-5

    # Optimization
    weight_decay: float = 0.01
    warmup_ratio: float = 0.05
    min_lr_ratio: float = 0.1
    max_grad_norm: float = 1.0

    # Fine-tuning strategy
    unfreeze_vision_layers: int = 4

    # Answer supervision
    answer_strategy: str = "sample"

    # Evaluation
    eval_every: int = 500
    max_eval_questions: int = 4096
    generation_batch_size: int = 8

    seed: int = 42


VQA_CONFIG = VQAConfig()