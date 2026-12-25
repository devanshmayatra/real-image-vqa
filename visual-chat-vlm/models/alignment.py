import torch
import torch.nn as nn


class MultimodalAlignmentModel(nn.Module):
    def __init__(self, vlm):
        super().__init__()

        self.vlm = vlm

    def encode_text(
        self,
        caption_ids,
        caption_mask,
    ):
        output = self.vlm.language(
            input_ids=caption_ids,
            attention_mask=caption_mask,
            return_hidden=True,
        )

        hidden = output["hidden_states"]

        mask = caption_mask.unsqueeze(
            -1
        ).float()

        pooled = (
            hidden.float() * mask
        ).sum(dim=1)

        pooled = pooled / mask.sum(
            dim=1
        ).clamp_min(1.0)

        return pooled

    def forward(
        self,
        images,
        input_ids,
        targets,
        attention_mask,
        caption_ids,
        caption_mask,
        image_ids,
    ):
        batch_size = images.size(0)

        if batch_size < 2:
            raise ValueError(
                "Alignment requires at least "
                "two images per local batch."
            )

        if image_ids.unique().numel() != batch_size:
            raise ValueError(
                "Local alignment batch must "
                "contain distinct image IDs."
            )

        # Encode each image once
        image_tokens = self.vlm.encode_image(
            images
        )

        image_features = image_tokens.float().mean(
            dim=1
        )

        # Caption representation without image
        text_features = self.encode_text(
            caption_ids,
            caption_mask,
        )

        # Matched image-caption forward pass
        matched = self.vlm(
            input_ids=input_ids,
            image_tokens=image_tokens,
            attention_mask=attention_mask,
        )

        # Mismatched image-caption forward pass
        shuffled_tokens = image_tokens.roll(
            shifts=1,
            dims=0,
        )

        mismatched = self.vlm(
            input_ids=input_ids,
            image_tokens=shuffled_tokens,
            attention_mask=attention_mask,
        )

        return {
            "matched_logits": matched["logits"],

            "mismatched_logits": (
                mismatched["logits"]
            ),

            "image_features": image_features,

            "text_features": text_features,
        }