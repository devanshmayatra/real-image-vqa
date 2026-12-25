import torch
import torch.nn as nn
import torch.nn.functional as F

from models.vision import VisionTransformer

from configs.vision import VISION_CONFIG


class ClassificationHead(nn.Module):
    def __init__(self, vision_dim, num_classes):
        super().__init__()

        self.head = nn.Linear(
            vision_dim,
            num_classes,
        )

    def forward(self, tokens):
        features = tokens.mean(dim=1)

        return self.head(features)


class ContrastiveHead(nn.Module):
    def __init__(
        self,
        vision_dim,
        hidden_dim,
        projection_dim,
    ):
        super().__init__()

        self.head = nn.Sequential(
            nn.Linear(
                vision_dim,
                hidden_dim,
                bias=False,
            ),

            nn.LayerNorm(hidden_dim),

            nn.GELU(),

            nn.Linear(
                hidden_dim,
                projection_dim,
                bias=False,
            ),
        )

    def forward(self, tokens):
        features = tokens.mean(dim=1)

        projection = self.head(features)

        return F.normalize(
            projection.float(),
            dim=-1,
        )


class LocalizationHead(nn.Module):
    def __init__(
        self,
        vision_dim,
        num_classes,
    ):
        super().__init__()

        self.head = nn.Sequential(
            nn.Linear(
                vision_dim,
                vision_dim,
            ),

            nn.GELU(),

            nn.Linear(
                vision_dim,
                num_classes,
            ),
        )

        nn.init.constant_(
            self.head[-1].bias,
            -4.595,
        )

    def forward(
        self,
        tokens,
        grid_height,
        grid_width,
    ):
        logits = self.head(tokens)

        batch_size = logits.size(0)

        logits = logits.transpose(1, 2)

        return logits.reshape(
            batch_size,
            -1,
            grid_height,
            grid_width,
        )


class ReconstructionHead(nn.Module):
    def __init__(
        self,
        vision_dim,
        patch_size,
    ):
        super().__init__()

        output_dim = (
            3 * patch_size * patch_size
        )

        self.head = nn.Sequential(
            nn.LayerNorm(vision_dim),

            nn.Linear(
                vision_dim,
                output_dim,
            ),
        )

    def forward(self, tokens):
        return self.head(tokens)


class VisionPretrainingModel(nn.Module):
    def __init__(
        self,
        model_config,
        vision_config=VISION_CONFIG,
    ):
        super().__init__()

        self.model_config = model_config
        self.vision_config = vision_config

        if (
            model_config.patch_size
            != vision_config.patch_size
        ):
            raise ValueError(
                "Vision patch size mismatch."
            )

        dim = model_config.vision_dim

        self.vision = VisionTransformer(
            model_config
        )

        self.classifier = ClassificationHead(
            dim,
            vision_config.num_classes,
        )

        self.contrastive_head = ContrastiveHead(
            dim,
            vision_config.projection_hidden_dim,
            vision_config.projection_dim,
        )

        self.localizer = LocalizationHead(
            dim,
            vision_config.num_classes,
        )

        self.reconstruction_head = (
            ReconstructionHead(
                dim,
                model_config.patch_size,
            )
        )

    def create_patch_mask(
        self,
        batch_size,
        num_patches,
        device,
    ):
        num_masked = int(
            num_patches
            * self.vision_config.mask_ratio
        )

        num_masked = max(
            1,
            min(num_patches - 1, num_masked),
        )

        noise = torch.rand(
            batch_size,
            num_patches,
            device=device,
        )

        indices = noise.argsort(
            dim=1
        )[:, :num_masked]

        mask = torch.zeros(
            batch_size,
            num_patches,
            device=device,
            dtype=torch.bool,
        )

        mask.scatter_(
            1,
            indices,
            True,
        )

        return mask

    def patchify(self, images):
        patch_size = (
            self.model_config.patch_size
        )

        patches = F.unfold(
            images,
            kernel_size=patch_size,
            stride=patch_size,
        )

        patches = patches.transpose(1, 2)

        return patches

    def forward(
        self,
        images,
        contrastive_view=None,
    ):
        batch_size = images.size(0)

        patch_size = (
            self.model_config.patch_size
        )

        grid_height = images.size(2) // patch_size
        grid_width = images.size(3) // patch_size

        tokens = self.vision(images)

        result = {
            "class_logits": self.classifier(tokens),

            "center_logits": self.localizer(
                tokens,
                grid_height,
                grid_width,
            ),
        }

        if not self.training:
            return result

        if contrastive_view is None:
            raise ValueError(
                "Contrastive view required for training."
            )

        # Contrastive learning
        second_tokens = self.vision(
            contrastive_view
        )

        result["projection_a"] = (
            self.contrastive_head(tokens)
        )

        result["projection_b"] = (
            self.contrastive_head(second_tokens)
        )

        # Masked image modeling
        patch_mask = self.create_patch_mask(
            batch_size=batch_size,
            num_patches=tokens.size(1),
            device=images.device,
        )

        masked_tokens = self.vision(
            images,
            patch_mask=patch_mask,
        )

        result["reconstruction"] = (
            self.reconstruction_head(
                masked_tokens
            )
        )

        result["patch_targets"] = self.patchify(
            images
        )

        result["patch_mask"] = patch_mask

        return result

    def print_parameters(self):
        print("=" * 65)

        total = 0
        trainable = 0

        for name, module in self.named_children():
            count = sum(
                p.numel()
                for p in module.parameters()
            )

            active = sum(
                p.numel()
                for p in module.parameters()
                if p.requires_grad
            )

            total += count
            trainable += active

            print(
                f"{name:<30}"
                f"{count:>16,}"
            )

        print("-" * 65)

        print(f"Total parameters: {total:,}")
        print(f"Trainable parameters: {trainable:,}")

        print("=" * 65)