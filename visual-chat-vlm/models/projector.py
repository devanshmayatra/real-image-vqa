import torch
import torch.nn as nn

from configs.model import ModelConfig


class MultimodalProjector(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()

        self.config = config

        self.fc1 = nn.Linear(
            config.vision_dim,
            config.dim,
            bias=False,
        )

        self.activation = nn.GELU()

        self.fc2 = nn.Linear(
            config.dim,
            config.dim,
            bias=False,
        )

        self.apply(self._init_weights)

        actual = sum(
            p.numel() for p in self.parameters()
        )

        if actual != config.projector_parameters:
            raise RuntimeError(
                f"Projector parameter mismatch. "
                f"Expected {config.projector_parameters:,}, "
                f"received {actual:,}"
            )

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(
                module.weight,
                mean=0.0,
                std=0.02,
            )

    def forward(self, visual_features):
        x = self.fc1(visual_features)
        x = self.activation(x)
        x = self.fc2(x)

        return x