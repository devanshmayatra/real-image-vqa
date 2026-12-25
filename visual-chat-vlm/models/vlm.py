import torch
import torch.nn as nn
import torch.nn.functional as F

from configs.model import ModelConfig
from models.language import LanguageModel
from models.vision import VisionTransformer
from models.projector import MultimodalProjector


class VisualChatVLM(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()

        self.config = config

        self.vision = VisionTransformer(config)

        self.projector = MultimodalProjector(config)

        self.language = LanguageModel(config)

        self.training_stage = "joint"

        actual = sum(
            p.numel() for p in self.parameters()
        )

        if actual != config.total_parameters:
            raise RuntimeError(
                f"Total parameter mismatch. "
                f"Expected {config.total_parameters:,}, "
                f"received {actual:,}"
            )

    # ========================================================
    # PARAMETER REPORTING
    # ========================================================

    def parameter_count(self):
        report = {}

        for name, module in (
            ("vision", self.vision),
            ("projector", self.projector),
            ("language", self.language),
        ):
            report[name] = {
                "total": sum(
                    p.numel()
                    for p in module.parameters()
                ),
                "trainable": sum(
                    p.numel()
                    for p in module.parameters()
                    if p.requires_grad
                ),
            }

        report["total"] = {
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

        return report

    def print_parameters(self):
        report = self.parameter_count()

        print("=" * 65)

        print(
            f"{'Component':<18}"
            f"{'Total':>20}"
            f"{'Trainable':>20}"
        )

        print("-" * 65)

        for name, values in report.items():
            print(
                f"{name:<18}"
                f"{values['total']:>20,}"
                f"{values['trainable']:>20,}"
            )

        print("=" * 65)

    # ========================================================
    # TRAINING STAGES
    # ========================================================

    def set_training_stage(
        self,
        stage,
        unfreeze_vision_layers=4,
    ):
        valid_stages = {
            "language",
            "vision",
            "alignment",
            "frozen_vision",
            "partial",
            "joint",
            "sft",
            "reasoning",
        }

        if stage not in valid_stages:
            raise ValueError(
                f"Unknown training stage: {stage}"
            )

        self.training_stage = stage

        self.requires_grad_(False)

        if stage == "language":
            self.language.requires_grad_(True)

        elif stage == "vision":
            self.vision.requires_grad_(True)

        elif stage == "alignment":
            self.projector.requires_grad_(True)

        elif stage == "frozen_vision":
            self.projector.requires_grad_(True)
            self.language.requires_grad_(True)

        elif stage == "partial":
            if not (
                1 <= unfreeze_vision_layers
                <= len(self.vision.blocks)
            ):
                raise ValueError(
                    "Invalid number of layers to unfreeze."
                )

            self.projector.requires_grad_(True)
            self.language.requires_grad_(True)

            for block in self.vision.blocks[
                -unfreeze_vision_layers:
            ]:
                block.requires_grad_(True)

            self.vision.final_norm.requires_grad_(True)

        elif stage == "joint":
            self.requires_grad_(True)

        elif stage in {"sft", "reasoning"}:
            self.projector.requires_grad_(True)
            self.language.requires_grad_(True)

        self.train(self.training)

    def train(self, mode=True):
        super().train(mode)

        if mode:
            for module in (
                self.vision,
                self.projector,
                self.language,
            ):
                if not any(
                    p.requires_grad
                    for p in module.parameters()
                ):
                    module.eval()

            if self.training_stage == "partial":
                for block in self.vision.blocks:
                    if not any(
                        p.requires_grad
                        for p in block.parameters()
                    ):
                        block.eval()

        return self

    # ========================================================
    # IMAGE ENCODING
    # ========================================================

    def encode_image(self, images):
        if images.ndim == 4:
            visual_features = self.vision(images)

            return self.projector(
                visual_features
            )

        if images.ndim == 5:
            batch_size, num_images, c, h, w = (
                images.shape
            )

            flattened = images.reshape(
                batch_size * num_images,
                c,
                h,
                w,
            )

            visual_features = self.vision(flattened)

            projected = self.projector(
                visual_features
            )

            return projected.reshape(
                batch_size,
                -1,
                self.config.dim,
            )

        raise ValueError(
            "Images must have shape "
            "[B, C, H, W] or [B, N, C, H, W]."
        )

    # ========================================================
    # MULTIMODAL EMBEDDINGS
    # ========================================================

    def prepare_embeddings(
        self,
        input_ids,
        images=None,
        image_tokens=None,
        targets=None,
        attention_mask=None,
    ):
        if images is not None and image_tokens is not None:
            raise ValueError(
                "Provide images or precomputed image tokens."
            )

        text_embeddings = (
            self.language.embed_tokens(input_ids)
        )

        visual_length = 0

        if images is not None:
            image_tokens = self.encode_image(images)

        if image_tokens is not None:
            if image_tokens.size(0) != input_ids.size(0):
                raise ValueError(
                    "Image and text batch sizes must match."
                )

            visual_length = image_tokens.size(1)

            image_tokens = image_tokens.to(
                dtype=text_embeddings.dtype
            )

            embeddings = torch.cat(
                (image_tokens, text_embeddings),
                dim=1,
            )

            if targets is not None:
                targets = F.pad(
                    targets,
                    (visual_length, 0),
                    value=-100,
                )

            if attention_mask is not None:
                attention_mask = F.pad(
                    attention_mask,
                    (visual_length, 0),
                    value=1,
                )

        else:
            embeddings = text_embeddings

        if embeddings.size(1) > self.config.max_seq_len:
            raise ValueError(
                f"Combined sequence length "
                f"{embeddings.size(1)} exceeds "
                f"{self.config.max_seq_len}"
            )

        return (
            embeddings,
            targets,
            attention_mask,
            visual_length,
        )

    # ========================================================
    # FORWARD
    # ========================================================

    def forward(
        self,
        input_ids,
        images=None,
        targets=None,
        attention_mask=None,
        image_tokens=None,
        return_hidden=False,
    ):
        (
            embeddings,
            targets,
            attention_mask,
            visual_length,
        ) = self.prepare_embeddings(
            input_ids=input_ids,
            images=images,
            image_tokens=image_tokens,
            targets=targets,
            attention_mask=attention_mask,
        )

        output = self.language(
            inputs_embeds=embeddings,
            attention_mask=attention_mask,
            return_hidden=True,
        )

        hidden = output["hidden_states"]

        # Only text positions need vocabulary logits
        text_hidden = hidden[:, visual_length:, :]

        logits = self.language.lm_head(text_hidden)

        loss = None

        if targets is not None:
            text_targets = targets[:, visual_length:]

            if text_targets.shape != logits.shape[:2]:
                raise ValueError(
                    "Targets must match text logits."
                )

            loss = F.cross_entropy(
                logits.flatten(0, 1),
                text_targets.flatten(),
                ignore_index=-100,
            )

        result = {
            "loss": loss,
            "logits": logits,
            "visual_length": visual_length,
        }

        if return_hidden:
            result["hidden_states"] = hidden

        return result

    # ========================================================
    # TOKEN SAMPLING
    # ========================================================

    @staticmethod
    def sample_token(
        logits,
        temperature=0.7,
        top_k=50,
        top_p=0.95,
    ):
        logits = logits.float()

        if temperature < 0:
            raise ValueError(
                "Temperature must be nonnegative."
            )

        if not 0 < top_p <= 1:
            raise ValueError(
                "top_p must be in (0, 1]."
            )

        if temperature == 0:
            return logits.argmax(
                dim=-1,
                keepdim=True,
            )

        logits = logits / temperature

        if top_k is not None and top_k > 0:
            k = min(
                top_k,
                logits.size(-1),
            )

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

        return torch.multinomial(
            probabilities,
            num_samples=1,
        )

    # ========================================================
    # AUTOREGRESSIVE GENERATION
    # ========================================================

    @torch.inference_mode()
    def generate(
        self,
        input_ids,
        images=None,
        image_tokens=None,
        max_new_tokens=128,
        temperature=0.7,
        top_k=50,
        top_p=0.95,
        eos_token_id=None,
        repetition_penalty=1.0,
    ):
        self.eval()

        if input_ids.size(1) == 0:
            raise ValueError("Empty prompt.")

        if repetition_penalty <= 0:
            raise ValueError(
                "Repetition penalty must be positive."
            )

        (
            embeddings,
            _,
            _,
            visual_length,
        ) = self.prepare_embeddings(
            input_ids=input_ids,
            images=images,
            image_tokens=image_tokens,
        )

        generated = input_ids.clone()

        batch_size = input_ids.size(0)

        finished = torch.zeros(
            batch_size,
            dtype=torch.bool,
            device=input_ids.device,
        )

        available_tokens = (
            self.config.max_seq_len
            - embeddings.size(1)
        )

        max_new_tokens = min(
            max_new_tokens,
            available_tokens,
        )

        if max_new_tokens <= 0:
            return generated

        # Process the image and prompt once
        output = self.language(
            inputs_embeds=embeddings,
            use_cache=True,
            last_token_only=True,
        )

        cache = output["past_key_values"]

        logits = output["logits"][:, -1]

        for step in range(max_new_tokens):
            logits = logits.float()

            if repetition_penalty != 1.0:
                previous_scores = logits.gather(
                    1,
                    generated,
                )

                adjusted = torch.where(
                    previous_scores < 0,
                    previous_scores * repetition_penalty,
                    previous_scores / repetition_penalty,
                )

                logits.scatter_(
                    1,
                    generated,
                    adjusted,
                )

            next_token = self.sample_token(
                logits,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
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

            if finished.all():
                break

            if step + 1 == max_new_tokens:
                break

            output = self.language(
                input_ids=next_token,
                past_key_values=cache,
                use_cache=True,
                last_token_only=True,
            )

            cache = output["past_key_values"]

            logits = output["logits"][:, -1]

        return generated