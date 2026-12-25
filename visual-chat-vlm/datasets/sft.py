from pathlib import Path

import torch

from PIL import Image
from torch.nn.utils.rnn import pad_sequence

from datasets.vqa import VQADataset


IGNORE_INDEX = -100


class SFTDataset(VQADataset):
    def __init__(
        self,
        manifest,
        image_dir,
        tokenizer,
        config,
        modality="multimodal",
    ):
        if modality not in {"text", "multimodal"}:
            raise ValueError(
                f"Unsupported modality: {modality}"
            )

        if modality == "multimodal" and image_dir is None:
            raise ValueError(
                "Multimodal SFT requires an image directory."
            )

        super().__init__(
            manifest=manifest,
            image_dir=image_dir if image_dir is not None else ".",
            tokenizer=tokenizer,
            config=config,
            training=False,
        )

        self.modality = modality

        self.max_length = config.max_text_length

        self.system_id = tokenizer.token_to_id(
            "<system>"
        )

        if self.system_id is None:
            raise ValueError(
                "Tokenizer is missing <system>."
            )

    def normalize_messages(self, record):
        if "messages" in record:
            messages = record["messages"]

        elif "conversations" in record:
            messages = record["conversations"]

        elif "question" in record and "answer" in record:
            messages = [
                {
                    "role": "user",
                    "content": record["question"],
                },
                {
                    "role": "assistant",
                    "content": record["answer"],
                },
            ]

        elif "instruction" in record and "output" in record:
            instruction = str(record["instruction"])

            extra_input = record.get("input")

            if extra_input:
                instruction += "\n" + str(extra_input)

            messages = [
                {
                    "role": "user",
                    "content": instruction,
                },
                {
                    "role": "assistant",
                    "content": record["output"],
                },
            ]

        elif "prompt" in record and "response" in record:
            messages = [
                {
                    "role": "user",
                    "content": record["prompt"],
                },
                {
                    "role": "assistant",
                    "content": record["response"],
                },
            ]

        else:
            raise ValueError(
                "Unsupported instruction record format."
            )

        if not isinstance(messages, list) or not messages:
            raise ValueError("Empty conversation.")

        aliases = {
            "human": "user",
            "gpt": "assistant",
            "user": "user",
            "assistant": "assistant",
            "system": "system",
        }

        normalized = []

        for message in messages:
            role = message.get(
                "role",
                message.get("from"),
            )

            content = message.get(
                "content",
                message.get("value"),
            )

            if role not in aliases:
                raise ValueError(
                    f"Unknown conversation role: {role}"
                )

            if content is None:
                raise ValueError(
                    "Missing message content."
                )

            role = aliases[role]

            content = str(content).strip()

            # Images are passed separately to the VLM.
            if self.modality == "multimodal":
                content = content.replace(
                    "<image>", ""
                ).strip()

            if not content:
                raise ValueError(
                    "Empty message content."
                )

            normalized.append((role, content))

        if normalized[-1][0] != "assistant":
            raise ValueError(
                "Conversation must end with an assistant reply."
            )

        start = int(normalized[0][0] == "system")

        for i, (role, _) in enumerate(normalized[start:]):
            expected = (
                "user" if i % 2 == 0 else "assistant"
            )

            if role != expected:
                raise ValueError(
                    f"Expected {expected}, received {role}."
                )

        return normalized

    def encode_conversation(self, messages):
        tokenizer = self.tokenizer

        role_ids = {
            "system": self.system_id,
            "user": tokenizer.user_id,
            "assistant": tokenizer.assistant_id,
        }

        tokens = [tokenizer.bos_id]
        labels = [IGNORE_INDEX]

        for index, (role, content) in enumerate(messages):
            content_ids = list(
                tokenizer.encode(content)
            )

            final_message = index == len(messages) - 1

            termination_id = (
                tokenizer.eos_id
                if final_message
                else tokenizer.turn_end_id
            )

            tokens.append(role_ids[role])
            labels.append(IGNORE_INDEX)

            tokens.extend(content_ids)
            tokens.append(termination_id)

            if role == "assistant":
                labels.extend(content_ids)
                labels.append(termination_id)

            else:
                labels.extend(
                    [IGNORE_INDEX] * (len(content_ids) + 1)
                )

        # Shift once for autoregressive prediction.
        input_ids = tokens[:-1]
        targets = labels[1:]

        if len(input_ids) > self.max_length:
            raise ValueError(
                f"Conversation requires {len(input_ids)} "
                f"positions, limit is {self.max_length}. "
                "Filter long records or increase context."
            )

        if not any(
            token != IGNORE_INDEX for token in targets
        ):
            raise ValueError(
                "No supervised assistant tokens."
            )

        return (
            torch.tensor(input_ids, dtype=torch.long),
            torch.tensor(targets, dtype=torch.long),
        )

    def load_image(self, record):
        if self.modality == "text":
            return None

        filename = record.get("image")

        if not filename:
            raise ValueError(
                "Missing image in multimodal record."
            )

        root = Path(self.image_dir).resolve()
        path = (root / filename).resolve()

        if not path.is_relative_to(root):
            raise ValueError(
                f"Image outside dataset directory: {filename}"
            )

        with Image.open(path) as image:
            image = image.convert("RGB")
            image = self.transform(image)

        return image

    def __getitem__(self, index):
        record = self.read_record(index)

        try:
            messages = self.normalize_messages(record)

            input_ids, targets = (
                self.encode_conversation(messages)
            )

            image = self.load_image(record)

        except Exception as error:
            raise RuntimeError(
                f"Failed to process {self.manifest}, "
                f"record {index}: {error}"
            ) from error

        return {
            "image": image,
            "input_ids": input_ids,
            "targets": targets,
        }


class SFTCollator:
    def __init__(self, pad_id):
        self.pad_id = pad_id

    def __call__(self, examples):
        if not examples:
            raise ValueError("Empty SFT batch.")

        input_ids = pad_sequence(
            [
                example["input_ids"]
                for example in examples
            ],
            batch_first=True,
            padding_value=self.pad_id,
        )

        targets = pad_sequence(
            [
                example["targets"]
                for example in examples
            ],
            batch_first=True,
            padding_value=IGNORE_INDEX,
        )

        image_list = [
            example["image"]
            for example in examples
        ]

        if all(image is None for image in image_list):
            images = None

        elif all(image is not None for image in image_list):
            images = torch.stack(image_list)

        else:
            raise ValueError(
                "Cannot mix text-only and multimodal "
                "examples in one batch."
            )

        if input_ids.shape != targets.shape:
            raise RuntimeError(
                "Input and target shapes differ."
            )

        padding_mask = input_ids.eq(self.pad_id)

        return {
            "images": images,
            "input_ids": input_ids,
            "targets": targets,
            "padding_mask": padding_mask,
            "attention_mask": ~padding_mask,
        }
