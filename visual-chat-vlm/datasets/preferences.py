import json

from pathlib import Path

import torch

from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence

from PIL import Image

import torchvision.transforms as T

from datasets.vision import (
    IMAGE_MEAN,
    IMAGE_STD,
)

from tokenizer.chat_template import ChatTemplate


class PreferenceDataset(Dataset):
    def __init__(
        self,
        manifest,
        image_dir,
        tokenizer,
        config,
    ):
        self.image_dir = Path(
            image_dir
        ).resolve()

        self.tokenizer = tokenizer
        self.config = config

        self.template = ChatTemplate(
            tokenizer
        )

        self.records = []

        with open(
            manifest,
            "r",
            encoding="utf-8",
        ) as file:
            for line in file:
                if not line.strip():
                    continue

                record = json.loads(line)

                if (
                    record["chosen"].strip()
                    == record["rejected"].strip()
                ):
                    continue

                self.records.append(record)

        if not self.records:
            raise RuntimeError(
                "Empty preference dataset."
            )

        self.transform = T.Compose([
            T.Resize((
                config.image_size,
                config.image_size,
            )),

            T.ToTensor(),

            T.Normalize(
                IMAGE_MEAN,
                IMAGE_STD,
            ),
        ])

    def __len__(self):
        return len(self.records)

    def encode_response(
        self,
        question,
        response,
    ):
        messages = [
            {
                "role": "user",
                "content": question,
            },
            {
                "role": "assistant",
                "content": response,
            },
        ]

        encoded = self.template.encode_training(
            messages,
            max_length=self.config.max_text_length,
        )

        supervised = sum(
            token != -100
            for token in encoded["targets"]
        )

        if supervised > self.config.max_response_length:
            raise ValueError(
                "Preference response exceeds budget."
            )

        return {
            "input_ids": torch.tensor(
                encoded["input_ids"],
                dtype=torch.long,
            ),

            "targets": torch.tensor(
                encoded["targets"],
                dtype=torch.long,
            ),
        }

    def __getitem__(self, index):
        record = self.records[index]

        image_path = (
            self.image_dir / record["image"]
        ).resolve()

        if not image_path.is_relative_to(
            self.image_dir
        ):
            raise ValueError(
                "Invalid image path."
            )

        with Image.open(image_path) as source:
            image = source.convert("RGB")

        image = self.transform(image)

        chosen = self.encode_response(
            record["question"],
            record["chosen"],
        )

        rejected = self.encode_response(
            record["question"],
            record["rejected"],
        )

        return {
            "images": image,
            "chosen": chosen,
            "rejected": rejected,
        }


class PreferenceCollator:
    def __init__(self, pad_id):
        self.pad_id = pad_id

    def __call__(self, examples):
        images = torch.stack([
            example["images"]
            for example in examples
        ])

        chosen = [
            example["chosen"]
            for example in examples
        ]

        rejected = [
            example["rejected"]
            for example in examples
        ]

        combined = chosen + rejected

        input_ids = pad_sequence(
            [
                item["input_ids"]
                for item in combined
            ],
            batch_first=True,
            padding_value=self.pad_id,
        )

        targets = pad_sequence(
            [
                item["targets"]
                for item in combined
            ],
            batch_first=True,
            padding_value=-100,
        )

        return {
            "images": images,

            "input_ids": input_ids,

            "targets": targets,

            "attention_mask": input_ids.ne(
                self.pad_id
            ),
        }