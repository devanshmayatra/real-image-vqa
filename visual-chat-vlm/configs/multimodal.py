from dataclasses import dataclass


@dataclass(frozen=True)
class MultimodalStage:
    name: str

    epochs: int

    vision_lr: float
    language_lr: float
    projector_lr: float

    batch_size: int
    accumulation_steps: int

    image_size: int = 224

    weight_decay: float = 0.05

    warmup_ratio: float = 0.05

    min_lr_ratio: float = 0.1

    max_grad_norm: float = 1.0

    caption_weight: float = 1.0

    contrastive_weight: float = 0.1

    matching_weight: float = 0.2

    unfreeze_vision_layers: int = 4


MULTIMODAL_STAGES = {
    "alignment": MultimodalStage(
        name="alignment",
        epochs=5,
        vision_lr=0.0,
        language_lr=0.0,
        projector_lr=1e-3,
        batch_size=16,
        accumulation_steps=4,
    ),

    "frozen_vision": MultimodalStage(
        name="frozen_vision",
        epochs=3,
        vision_lr=0.0,
        language_lr=2e-5,
        projector_lr=1e-4,
        batch_size=8,
        accumulation_steps=8,
    ),

    "partial": MultimodalStage(
        name="partial",
        epochs=3,
        vision_lr=5e-6,
        language_lr=1e-5,
        projector_lr=5e-5,
        batch_size=8,
        accumulation_steps=8,
        unfreeze_vision_layers=4,
    ),

    "joint": MultimodalStage(
        name="joint",
        epochs=2,
        vision_lr=2e-6,
        language_lr=5e-6,
        projector_lr=2e-5,
        batch_size=4,
        accumulation_steps=16,
        image_size=336,
    ),
}


def get_multimodal_stage(name):
    if name not in MULTIMODAL_STAGES:
        raise ValueError(
            f"Unknown multimodal stage: {name}"
        )

    return MULTIMODAL_STAGES[name]