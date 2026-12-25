from dataclasses import dataclass


@dataclass(frozen=True)
class VisionTrainingConfig:
    # Dataset
    num_classes: int = 80
    image_size: int = 224
    patch_size: int = 16

    # Training
    epochs: int = 30
    batch_size: int = 64
    accumulation_steps: int = 2
    num_workers: int = 6

    # Optimization
    learning_rate: float = 3e-4
    weight_decay: float = 0.05
    warmup_ratio: float = 0.05
    min_lr_ratio: float = 0.05
    max_grad_norm: float = 1.0

    # Contrastive learning
    projection_hidden_dim: int = 1024
    projection_dim: int = 256
    temperature: float = 0.2

    # Masked image modeling
    mask_ratio: float = 0.60

    # Localization
    center_sigma: float = 1.0

    # Loss weights
    classification_weight: float = 1.0
    contrastive_weight: float = 0.20
    reconstruction_weight: float = 0.50
    localization_weight: float = 0.50

    # Augmentation
    horizontal_flip_probability: float = 0.5
    color_jitter_probability: float = 0.8
    grayscale_probability: float = 0.2

    # Reproducibility
    seed: int = 42

    @property
    def grid_size(self):
        return self.image_size // self.patch_size

    @property
    def num_patches(self):
        return self.grid_size ** 2

    @property
    def patch_pixels(self):
        return 3 * self.patch_size ** 2


VISION_CONFIG = VisionTrainingConfig()