import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.checkpoint import checkpoint

from configs.model import ModelConfig


# ============================================================
# PATCH EMBEDDING
# ============================================================

class PatchEmbedding(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()

        self.patch_size = config.patch_size
        self.embed_dim = config.vision_dim

        self.projection = nn.Conv2d(
            in_channels=3,
            out_channels=config.vision_dim,
            kernel_size=config.patch_size,
            stride=config.patch_size,
            bias=False,
        )

    def forward(self, images):
        if images.ndim != 4:
            raise ValueError(
                "Expected images with shape [B, 3, H, W]"
            )

        _, channels, height, width = images.shape

        if channels != 3:
            raise ValueError("Expected RGB images.")

        if (
            height % self.patch_size != 0
            or width % self.patch_size != 0
        ):
            raise ValueError(
                "Image dimensions must be divisible "
                "by patch size."
            )

        x = self.projection(images)

        grid_height = x.size(2)
        grid_width = x.size(3)

        x = x.flatten(2).transpose(1, 2)

        return x, grid_height, grid_width


# ============================================================
# VISION MULTI-HEAD SELF-ATTENTION
# ============================================================

class VisionAttention(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()

        self.dim = config.vision_dim
        self.num_heads = config.vision_heads

        self.head_dim = (
            self.dim // self.num_heads
        )

        self.dropout = config.dropout

        self.qkv = nn.Linear(
            self.dim,
            3 * self.dim,
            bias=False,
        )

        self.out_proj = nn.Linear(
            self.dim,
            self.dim,
            bias=False,
        )

    def forward(self, x):
        batch_size, num_tokens, dim = x.shape

        qkv = self.qkv(x)

        qkv = qkv.reshape(
            batch_size,
            num_tokens,
            3,
            self.num_heads,
            self.head_dim,
        )

        qkv = qkv.permute(2, 0, 3, 1, 4)

        q, k, v = qkv.unbind(dim=0)

        attention = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=(
                self.dropout
                if self.training else 0.0
            ),
            is_causal=False,
        )

        attention = (
            attention.transpose(1, 2)
            .contiguous()
            .reshape(batch_size, num_tokens, dim)
        )

        return self.out_proj(attention)


# ============================================================
# VISION FEED FORWARD NETWORK
# ============================================================

class VisionMLP(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()

        hidden_dim = (
            config.vision_dim
            * config.vision_mlp_ratio
        )

        self.fc1 = nn.Linear(
            config.vision_dim,
            hidden_dim,
            bias=False,
        )

        self.activation = nn.GELU()

        self.fc2 = nn.Linear(
            hidden_dim,
            config.vision_dim,
            bias=False,
        )

        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        x = self.fc1(x)
        x = self.activation(x)
        x = self.fc2(x)

        return self.dropout(x)


# ============================================================
# VISION TRANSFORMER BLOCK
# ============================================================

class VisionBlock(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()

        self.norm1 = nn.LayerNorm(
            config.vision_dim,
            eps=config.norm_eps,
        )

        self.attention = VisionAttention(config)

        self.norm2 = nn.LayerNorm(
            config.vision_dim,
            eps=config.norm_eps,
        )

        self.mlp = VisionMLP(config)

        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        x = x + self.dropout(
            self.attention(self.norm1(x))
        )

        x = x + self.mlp(
            self.norm2(x)
        )

        return x


# ============================================================
# VISION TRANSFORMER
# ============================================================

class VisionTransformer(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()

        self.config = config

        self.patch_embedding = PatchEmbedding(config)

        self.base_grid_size = (
            config.image_size // config.patch_size
        )

        self.position_embedding = nn.Parameter(
            torch.zeros(
                1,
                config.num_patches,
                config.vision_dim,
            )
        )

        self.blocks = nn.ModuleList([
            VisionBlock(config)
            for _ in range(config.vision_layers)
        ])

        self.final_norm = nn.LayerNorm(
            config.vision_dim,
            eps=config.norm_eps,
        )

        self.dropout = nn.Dropout(config.dropout)

        self.gradient_checkpointing = (
            config.gradient_checkpointing
        )

        self.apply(self._init_weights)

        nn.init.trunc_normal_(
            self.position_embedding,
            std=0.02,
        )

        self._init_residual_weights()

        actual = sum(
            p.numel() for p in self.parameters()
        )

        if actual != config.vision_parameters:
            raise RuntimeError(
                f"Vision parameter mismatch. "
                f"Expected {config.vision_parameters:,}, "
                f"received {actual:,}"
            )

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.trunc_normal_(
                module.weight,
                std=0.02,
            )

            if module.bias is not None:
                nn.init.zeros_(module.bias)

        elif isinstance(module, nn.Conv2d):
            nn.init.xavier_uniform_(
                module.weight.flatten(1)
            )

        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def _init_residual_weights(self):
        std = 0.02 / math.sqrt(
            2 * self.config.vision_layers
        )

        for block in self.blocks:
            nn.init.normal_(
                block.attention.out_proj.weight,
                mean=0.0,
                std=std,
            )

            nn.init.normal_(
                block.mlp.fc2.weight,
                mean=0.0,
                std=std,
            )

    def interpolate_positions(
        self,
        grid_height,
        grid_width,
    ):
        if (
            grid_height == self.base_grid_size
            and grid_width == self.base_grid_size
        ):
            return self.position_embedding

        positions = self.position_embedding

        positions = positions.reshape(
            1,
            self.base_grid_size,
            self.base_grid_size,
            self.config.vision_dim,
        )

        positions = positions.permute(0, 3, 1, 2)

        positions = F.interpolate(
            positions.float(),
            size=(grid_height, grid_width),
            mode="bicubic",
            align_corners=False,
        )

        positions = positions.flatten(2)

        return positions.transpose(1, 2)

    def forward(
        self,
        images,
        return_intermediate=False,
        patch_mask=None,
    ):
        x, grid_height, grid_width = (
            self.patch_embedding(images)
        )

        if patch_mask is not None:
            if patch_mask.shape != x.shape[:2]:
                raise ValueError(
                    "Invalid patch mask shape."
                )

            x = x.masked_fill(
                patch_mask.bool().unsqueeze(-1),
                0.0,
            )

        positions = self.interpolate_positions(
            grid_height,
            grid_width,
        )

        x = x + positions.to(dtype=x.dtype)

        x = self.dropout(x)

        intermediate = []

        for block in self.blocks:
            if (
                self.training
                and self.gradient_checkpointing
                and torch.is_grad_enabled()
            ):
                x = checkpoint(
                    block,
                    x,
                    use_reentrant=False,
                )

            else:
                x = block(x)

            if return_intermediate:
                intermediate.append(x)

        x = self.final_norm(x)

        if return_intermediate:
            return {
                "tokens": x,
                "intermediate": intermediate,
                "grid_size": (
                    grid_height,
                    grid_width,
                ),
            }

        return x

    def pooled_features(self, images):
        tokens = self.forward(images)

        return tokens.mean(dim=1)

    def parameter_count(self):
        return {
            "total": sum(
                p.numel()
                for p in self.parameters()
            ),
            "trainable": sum(
                p.numel()
                for p in self.parameters()
                if p.requires_grad
            ),
        }