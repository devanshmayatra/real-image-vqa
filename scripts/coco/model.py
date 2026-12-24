from torch import nn
import torch
from scripts.coco.coco_caption_data import CAPTION_PAD_ID, CAPTION_PROMPT, CAPTION_EOS_ID
from scripts.voc_text_model import VOCTextVLM


class CocoCaptionVLM(VOCTextVLM):
    def __init__(self, vocab_size=514, width=128, max_text_length=128):
        super().__init__(width=width, max_text_length=max_text_length)
        self.token_embed = nn.Embedding(
            vocab_size, width, padding_idx=CAPTION_PAD_ID
        )
        self.lm_head = nn.Linear(width, vocab_size)
        
@torch.inference_mode()
def generate_caption(model, image_tokens, tokenizer, max_new_tokens=64):
    prompt_ids = tokenizer.encode(CAPTION_PROMPT)
    history = torch.tensor([prompt_ids], dtype=torch.long, device=image_tokens.device)
    reply = []

    for _ in range(max_new_tokens):
        if history.size(1) >= model.text_positions.num_embeddings:
            break

        logits = model.decode(history, image_tokens)
        next_id = logits[:, -1].argmax(dim=-1, keepdim=True)
        token = next_id.item()
        reply.append(token)

        if token == CAPTION_EOS_ID:
            break

        history = torch.cat((history, next_id), dim=1)

    return tokenizer.decode(reply), bool(reply and reply[-1] == CAPTION_EOS_ID)