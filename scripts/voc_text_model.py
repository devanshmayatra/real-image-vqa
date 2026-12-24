import torch
from torch import nn

from scripts.voc_vlm_data import VOC_EOS_ID, VOC_PAD_ID
from torch import nn
from torch.nn import functional as F

class VOCTextVLM(nn.Module):
    def __init__(self, width=128, max_text_length=64):
        super().__init__()
        self.patch_embed = nn.Conv2d(3, width, kernel_size=16, stride=16)
        self.image_positions = nn.Parameter(torch.randn(1, 196, width) * 0.02)
        self.image_encoder = nn.TransformerEncoderLayer(
            d_model=width, nhead=4, dim_feedforward=4 * width,
            dropout=0.0, activation="gelu", batch_first=True, norm_first=True,
        )

        self.token_embed = nn.Embedding(258, width, padding_idx=VOC_PAD_ID)
        self.text_positions = nn.Embedding(max_text_length, width)
        self.decoder_layers = nn.ModuleList([
            nn.TransformerDecoderLayer(
                d_model=width, nhead=4, dim_feedforward=4 * width,
                dropout=0.0, activation="gelu", batch_first=True, norm_first=True,
            )
            for _ in range(2)
        ])
        self.output_norm = nn.LayerNorm(width)
        self.lm_head = nn.Linear(width, 258)

    def encode_image(self, images):
        patches = self.patch_embed(images).flatten(2).transpose(1, 2)
        return self.image_encoder(patches + self.image_positions)

    def decode(self, token_ids, image_tokens):
        length = token_ids.size(1)
        positions = torch.arange(length, device=token_ids.device)
        text = self.token_embed(token_ids) + self.text_positions(positions)

        causal_mask = torch.ones(
            length, length, dtype=torch.bool, device=token_ids.device
        ).triu(diagonal=1)
        padding_mask = token_ids.eq(VOC_PAD_ID)

        for layer in self.decoder_layers:
            text = layer(
                text,
                image_tokens,
                tgt_mask=causal_mask,
                tgt_key_padding_mask=padding_mask,
            )

        return self.lm_head(self.output_norm(text))

    def forward(self, images, token_ids):
        return self.decode(token_ids, self.encode_image(images))
    
@torch.inference_mode()
def generate_voc_reply(model, image_tokens, question, max_new_tokens=6):
    history = torch.tensor(
        [list(question.encode("utf-8"))],
        dtype=torch.long,
        device=image_tokens.device,
    )
    reply = []

    for _ in range(max_new_tokens):
        token = model.decode(history, image_tokens)[:, -1].argmax(dim=-1, keepdim=True)
        token_id = token.item()
        reply.append(token_id)

        if token_id == VOC_EOS_ID:
            break

        history = torch.cat((history, token), dim=1)

    return reply

class LocalizedVOCTextVLM(VOCTextVLM):
    def __init__(self, width=128, max_text_length=64):
        super().__init__(width=width, max_text_length=max_text_length)
        self.center_head = nn.Linear(width, 2)

    def forward_with_localization(self, images, input_ids):
        image_tokens = self.encode_image(images)
        answer_logits = self.decode(input_ids, image_tokens)
        center_logits = self.center_head(image_tokens).transpose(1, 2)
        center_logits = center_logits.reshape(images.size(0), 2, 14, 14)
        return answer_logits, center_logits


def balanced_center_loss(logits, center_targets):
    cell_losses = F.binary_cross_entropy_with_logits(
        logits, center_targets, reduction="none"
    )
    positive = center_targets.bool()
    negative = ~positive

    n_positive = positive.sum(dim=(-2, -1))
    n_negative = negative.sum(dim=(-2, -1))
    positive_mean = (cell_losses * positive).sum(dim=(-2, -1))
    positive_mean = positive_mean / n_positive.clamp_min(1)
    negative_mean = (cell_losses * negative).sum(dim=(-2, -1))
    negative_mean = negative_mean / n_negative.clamp_min(1)

    groups_present = (n_positive > 0).int() + (n_negative > 0).int()
    return ((positive_mean + negative_mean) / groups_present).mean()