import torch


@torch.no_grad()
def load_pretrained_vision(model, checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    state = checkpoint["model_state_dict"]

    for name in ("patch_embed", "image_encoder"):
        prefix = f"{name}."
        module_state = {
            key[len(prefix):]: value
            for key, value in state.items()
            if key.startswith(prefix)
        }
        getattr(model, name).load_state_dict(module_state, strict=True)

    positions = state["image_positions"]
    if positions.shape != model.image_positions.shape:
        raise ValueError(
            f"Image position shape mismatch: {positions.shape} "
            f"vs {model.image_positions.shape}"
        )
    model.image_positions.copy_(positions)

    return checkpoint["epoch"]