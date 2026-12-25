import json
import random

from pathlib import Path
from collections import defaultdict

import torch

from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence

from PIL import Image

import torchvision.transforms as T

from datasets.vision import (
    IMAGE_MEAN,
    IMAGE_STD,
)


CAPTION_PROMPTS = (
    "Describe the image.",
    "What is happening in this image?",
    "Write a caption for this image.",
    "What do you see?",
    "Describe this photograph.",
)


class AlignmentDataset(Dataset):
    def __init__(
        self,
        image_dir,
        caption_file,
        tokenizer,
        config,
        training=True,
        excluded_ids=None,
        included_ids=None,
    ):
        self.image_dir = Path(image_dir)
        self.tokenizer = tokenizer
        self.config = config
        self.training = training
        self.epoch = 0

        with open(
            caption_file,
            "r",
            encoding="utf-8",
        ) as file:
            data = json.load(file)

        excluded_ids = {
            int(i)
            for i in (excluded_ids or [])
        }

        if included_ids is not None:
            included_ids = {
                int(i)
                for i in included_ids
            }

        captions = defaultdict(list)

        for annotation in data["annotations"]:
            caption = annotation["caption"].strip()

            if caption:
                captions[
                    annotation["image_id"]
                ].append(caption)

        self.records = []

        for image in data["images"]:
            image_id = image["id"]

            if image_id in excluded_ids:
                continue

            if (
                included_ids is not None
                and image_id not in included_ids
            ):
                continue

            if not captions[image_id]:
                continue

            self.records.append({
                "image_id": image_id,
                "filename": image["file_name"],
                "captions": captions[image_id],
            })

        if not self.records:
            raise RuntimeError(
                "No alignment records found."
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

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]

        image_id = record["image_id"]

        rng = random.Random(
            self.config.seed + image_id
        )

        captions = record["captions"]

        if self.training:
            offset = rng.randrange(len(captions))

            caption_index = (
                offset + self.epoch
            ) % len(captions)

            caption = captions[caption_index]

            prompt = CAPTION_PROMPTS[
                (
                    index + self.epoch
                ) % len(CAPTION_PROMPTS)
            ]

        else:
            caption = captions[0]
            prompt = CAPTION_PROMPTS[0]

        image_path = (
            self.image_dir / record["filename"]
        )

        with Image.open(image_path) as source:
            image = source.convert("RGB")

        image = self.transform(image)

        prompt_ids = [
            self.tokenizer.bos_id,
            self.tokenizer.user_id,
            *self.tokenizer.encode(prompt),
            self.tokenizer.turn_end_id,
            self.tokenizer.assistant_id,
        ]

        caption_ids = self.tokenizer.encode(
            caption
        )

        available = (
            self.config.max_text_length
            - len(prompt_ids)
        )

        if available <= 0:
            raise ValueError(
                "Prompt exceeds text context."
            )

        caption_ids = caption_ids[:available]

        reply_ids = (
            caption_ids
            + [self.tokenizer.eos_id]
        )

        sequence = prompt_ids + reply_ids

        input_ids = sequence[:-1]

        targets = (
            [-100] * (len(prompt_ids) - 1)
            + reply_ids
        )

        text_only_ids = [
            self.tokenizer.bos_id,
            *caption_ids,
            self.tokenizer.eos_id,
        ]

        return {
            "images": image,

            "input_ids": torch.tensor(
                input_ids,
                dtype=torch.long,
            ),

            "targets": torch.tensor(
                targets,
                dtype=torch.long,
            ),

            "caption_ids": torch.tensor(
                text_only_ids,
                dtype=torch.long,
            ),

            "image_id": image_id,

            "caption": caption,

            "prompt": prompt,
        }


class AlignmentCollator:
    def __init__(self, pad_id):
        self.pad_id = pad_id

    def __call__(self, examples):
        images = torch.stack([
            item["images"]
            for item in examples
        ])

        input_ids = pad_sequence(
            [
                item["input_ids"]
                for item in examples
            ],
            batch_first=True,
            padding_value=self.pad_id,
        )

        targets = pad_sequence(
            [
                item["targets"]
                for item in examples
            ],
            batch_first=True,
            padding_value=-100,
        )

        caption_ids = pad_sequence(
            [
                item["caption_ids"]
                for item in examples
            ],
            batch_first=True,
            padding_value=self.pad_id,
        )

        image_ids = torch.tensor(
            [
                item["image_id"]
                for item in examples
            ],
            dtype=torch.long,
        )

        return {
            "images": images,
            "input_ids": input_ids,
            "targets": targets,
            "attention_mask": input_ids.ne(
                self.pad_id
            ),
            "caption_ids": caption_ids,
            "caption_mask": caption_ids.ne(
                self.pad_id
            ),
            "image_ids": image_ids,
        }