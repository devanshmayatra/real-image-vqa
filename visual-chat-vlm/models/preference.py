import torch
import torch.nn as nn

from training.dpo_loss import (
    sequence_log_probabilities,
)


class PreferenceModel(nn.Module):
    def __init__(self, vlm):
        super().__init__()

        self.vlm = vlm

    def forward(
        self,
        images,
        input_ids,
        targets,
        attention_mask,
    ):
        batch_size = images.size(0)

        if input_ids.size(0) != 2 * batch_size:
            raise ValueError(
                "Expected chosen and rejected pairs."
            )

        image_tokens = self.vlm.encode_image(
            images
        )

        image_tokens = torch.cat(
            [
                image_tokens,
                image_tokens,
            ],
            dim=0,
        )

        output = self.vlm(
            input_ids=input_ids,
            image_tokens=image_tokens,
            attention_mask=attention_mask,
        )

        log_probs, token_counts = (
            sequence_log_probabilities(
                output["logits"],
                targets,
            )
        )

        chosen, rejected = log_probs.chunk(
            2,
            dim=0,
        )

        chosen_counts, _ = token_counts.chunk(
            2,
            dim=0,
        )

        return {
            "chosen": chosen,

            "rejected": rejected,

            "chosen_token_counts": (
                chosen_counts
            ),
        }