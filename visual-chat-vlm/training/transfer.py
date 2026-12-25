from pathlib import Path

import torch

from models.vlm import VisualChatVLM


def load_weights(path):
    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(path)

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True,
    )

    if "model_state_dict" not in checkpoint:
        raise ValueError(
            f"Invalid checkpoint: {path}"
        )

    return checkpoint


def load_pretrained_language(
    model,
    checkpoint_path,
):
    checkpoint = load_weights(
        checkpoint_path
    )

    if checkpoint["stage"] != "language":
        raise ValueError(
            "Expected language checkpoint."
        )

    if (
        checkpoint["model_config"]
        != model.config.to_dict()
    ):
        raise ValueError(
            "Language configuration mismatch."
        )

    model.language.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    return checkpoint["training_state"]


def load_pretrained_vision(
    model,
    checkpoint_path,
):
    checkpoint = load_weights(
        checkpoint_path
    )

    if checkpoint["stage"] != "vision_encoder":
        raise ValueError(
            "Expected vision encoder checkpoint."
        )

    if (
        checkpoint["model_config"]
        != model.config.to_dict()
    ):
        raise ValueError(
            "Vision configuration mismatch."
        )

    model.vision.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    return checkpoint["training_state"]


def assemble_pretrained_vlm(
    config,
    language_checkpoint,
    vision_checkpoint,
    device,
    stage="alignment",
    verbose=True,
):
    model = VisualChatVLM(config)

    language_state = load_pretrained_language(
        model,
        language_checkpoint,
    )

    vision_state = load_pretrained_vision(
        model,
        vision_checkpoint,
    )

    model.set_training_stage(stage)

    model = model.to(device)

    if verbose:
        print("=" * 65)

        print("Pretrained components loaded.")

        print(
            f"Language tokens: "
            f"{language_state['tokens_seen']:,}"
        )

        print(
            f"Vision images: "
            f"{vision_state['images_seen']:,}"
        )

        print(
            f"Vision mAP: "
            f"{vision_state['best_map']:.2%}"
        )

        print(f"Current stage: {stage}")

        model.print_parameters()

    return model