import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.checkpoint import checkpoint

from configs.model import ModelConfig
from models.layers import (
    RMSNorm,
    RotaryEmbedding,
    TransformerBlock,
)


class LanguageModel(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()

        self.config = config

        self.token_embedding = nn.Embedding(
            config.vocab_size,
            config.dim,
        )

        self.rope = RotaryEmbedding(
            head_dim=config.head_dim,
            max_seq_len=config.max_seq_len,
            theta=config.rope_theta,
        )

        self.layers = nn.ModuleList([
            TransformerBlock(config)
            for _ in range(config.num_layers)
        ])

        self.final_norm = RMSNorm(
            config.dim,
            config.norm_eps,
        )

        self.lm_head = nn.Linear(
            config.dim,
            config.vocab_size,
            bias=False,
        )

        self.gradient_checkpointing = (
            config.gradient_checkpointing
        )

        self.apply(self._init_weights)

        if config.tie_embeddings:
            self.lm_head.weight = (
                self.token_embedding.weight
            )

        self._init_residual_weights()

        actual = sum(
            p.numel() for p in self.parameters()
        )

        if actual != config.language_parameters:
            raise RuntimeError(
                f"Parameter count mismatch. "
                f"Expected {config.language_parameters:,}, "
                f"received {actual:,}"
            )

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(
                module.weight,
                mean=0.0,
                std=0.02,
            )

            if module.bias is not None:
                nn.init.zeros_(module.bias)

        elif isinstance(module, nn.Embedding):
            nn.init.normal_(
                module.weight,
                mean=0.0,
                std=0.02,
            )

    def _init_residual_weights(self):
        std = 0.02 / math.sqrt(
            2 * self.config.num_layers
        )

        for layer in self.layers:
            nn.init.normal_(
                layer.attention.out_proj.weight,
                mean=0.0,
                std=std,
            )

            nn.init.normal_(
                layer.feed_forward.down_proj.weight,
                mean=0.0,
                std=std,
            )

    def embed_tokens(self, input_ids):
        return self.token_embedding(input_ids)

    def parameter_count(self):
        total = sum(
            p.numel() for p in self.parameters()
        )

        trainable = sum(
            p.numel()
            for p in self.parameters()
            if p.requires_grad
        )

        return {
            "total": total,
            "trainable": trainable,
        }

    def forward(
        self,
        input_ids=None,
        inputs_embeds=None,
        targets=None,
        attention_mask=None,
        past_key_values=None,
        use_cache=False,
        last_token_only=False,
        return_hidden=False,
    ):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError(
                "Provide exactly one of input_ids "
                "or inputs_embeds."
            )

        if input_ids is not None:
            x = self.embed_tokens(input_ids)
        else:
            x = inputs_embeds

        batch_size, seq_len, _ = x.shape

        if past_key_values is not None:
            if len(past_key_values) != len(self.layers):
                raise ValueError(
                    "Invalid number of KV cache entries."
                )

            past_length = (
                past_key_values[0][0].size(-2)
            )
        else:
            past_length = 0

        if seq_len + past_length > self.config.max_seq_len:
            raise ValueError(
                "Maximum context length exceeded."
            )

        if self.training and (
            use_cache or past_key_values is not None
        ):
            raise ValueError(
                "KV caching is intended for inference."
            )

        new_cache = [] if use_cache else None

        for index, layer in enumerate(self.layers):
            past_kv = (
                None
                if past_key_values is None
                else past_key_values[index]
            )

            if (
                self.training
                and self.gradient_checkpointing
                and torch.is_grad_enabled()
            ):
                def run_block(
                    hidden_states,
                    block=layer,
                ):
                    return block(
                        hidden_states,
                        rope=self.rope,
                        attention_mask=attention_mask,
                        use_cache=False,
                    )[0]

                x = checkpoint(
                    run_block,
                    x,
                    use_reentrant=False,
                )

            else:
                x, present_kv = layer(
                    x,
                    rope=self.rope,
                    attention_mask=attention_mask,
                    past_kv=past_kv,
                    use_cache=use_cache,
                )

                if use_cache:
                    new_cache.append(present_kv)

        x = self.final_norm(x)

        if return_hidden:
            return {
                "hidden_states": x,
                "past_key_values": new_cache,
            }

        if last_token_only:
            if targets is not None:
                raise ValueError(
                    "Full logits required for training."
                )

            x = x[:, -1:, :]

        logits = self.lm_head(x)

        loss = None

        if targets is not None:
            if targets.shape != logits.shape[:2]:
                raise ValueError(
                    "Targets must align with logits."
                )

            loss = F.cross_entropy(
                logits.flatten(0, 1),
                targets.flatten(),
                ignore_index=-100,
            )

        return {
            "logits": logits,
            "loss": loss,
            "past_key_values": new_cache,
        }

    @torch.inference_mode()
    def generate(
        self,
        input_ids,
        max_new_tokens=128,
        temperature=0.8,
        top_k=50,
        top_p=0.95,
        eos_token_id=None,
        repetition_penalty=1.0,
    ):
        self.eval()

        if input_ids.size(1) == 0:
            raise ValueError("Empty prompt.")

        if not 0 < top_p <= 1:
            raise ValueError("top_p must be in (0, 1].")

        if temperature < 0:
            raise ValueError(
                "Temperature cannot be negative."
            )

        if repetition_penalty <= 0:
            raise ValueError(
                "Repetition penalty must be positive."
            )

        generated = input_ids.clone()

        cache = None
        current_ids = input_ids

        finished = torch.zeros(
            input_ids.size(0),
            dtype=torch.bool,
            device=input_ids.device,
        )

        for _ in range(max_new_tokens):
            if generated.size(1) >= self.config.max_seq_len:
                break

            output = self(
                input_ids=current_ids,
                past_key_values=cache,
                use_cache=True,
                last_token_only=True,
            )

            cache = output["past_key_values"]

            logits = output["logits"][:, -1].float()

            if repetition_penalty != 1.0:
                previous_scores = logits.gather(
                    1,
                    generated,
                )

                adjusted_scores = torch.where(
                    previous_scores < 0,
                    previous_scores * repetition_penalty,
                    previous_scores / repetition_penalty,
                )

                logits.scatter_(
                    1,
                    generated,
                    adjusted_scores,
                )

            if temperature == 0:
                next_token = logits.argmax(
                    dim=-1,
                    keepdim=True,
                )

            else:
                logits = logits / temperature

                if top_k is not None and top_k > 0:
                    k = min(top_k, logits.size(-1))

                    threshold = torch.topk(
                        logits,
                        k,
                        dim=-1,
                    ).values[:, -1:]

                    logits = logits.masked_fill(
                        logits < threshold,
                        float("-inf"),
                    )

                if top_p < 1.0:
                    sorted_logits, sorted_indices = (
                        torch.sort(
                            logits,
                            descending=True,
                            dim=-1,
                        )
                    )

                    cumulative_probs = torch.softmax(
                        sorted_logits,
                        dim=-1,
                    ).cumsum(dim=-1)

                    remove = cumulative_probs > top_p

                    remove[:, 1:] = remove[:, :-1].clone()
                    remove[:, 0] = False

                    sorted_logits = sorted_logits.masked_fill(
                        remove,
                        float("-inf"),
                    )

                    logits = torch.full_like(
                        logits,
                        float("-inf"),
                    ).scatter(
                        1,
                        sorted_indices,
                        sorted_logits,
                    )

                probabilities = torch.softmax(
                    logits,
                    dim=-1,
                )

                next_token = torch.multinomial(
                    probabilities,
                    num_samples=1,
                )

            if eos_token_id is not None:
                next_token = torch.where(
                    finished[:, None],
                    torch.full_like(
                        next_token,
                        eos_token_id,
                    ),
                    next_token,
                )

                finished |= (
                    next_token.squeeze(-1)
                    == eos_token_id
                )

            generated = torch.cat(
                (generated, next_token),
                dim=1,
            )

            current_ids = next_token

            if finished.all():
                break

        return generated