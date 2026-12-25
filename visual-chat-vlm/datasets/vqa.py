import json
import random
import os

from pathlib import Path

import numpy as np
import torch

from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence

from PIL import Image

import torchvision.transforms as T

from datasets.vision import (
    IMAGE_MEAN,
    IMAGE_STD,
)


class VQADataset(Dataset):
    def __init__(
        self,
        manifest,
        image_dir,
        tokenizer,
        config,
        training=True,
    ):
        self.manifest = Path(manifest)
        self.image_dir = Path(image_dir)

        self.tokenizer = tokenizer
        self.config = config
        self.training = training

        self.epoch = 0

        self._file = None
        self._pid = None

        offsets = []

        with open(self.manifest, "rb") as file:
            while True:
                offset = file.tell()

                line = file.readline()

                if not line:
                    break

                if line.strip():
                    offsets.append(offset)

        self.offsets = np.asarray(
            offsets,
            dtype=np.int64,
        )

        if len(self.offsets) == 0:
            raise RuntimeError(
                "Empty VQA dataset."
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
        return len(self.offsets)

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __getstate__(self):
        state = self.__dict__.copy()

        state["_file"] = None
        state["_pid"] = None

        return state

    def read_record(self, index):
        pid = os.getpid()

        if self._file is None or self._pid != pid:
            if self._file is not None:
                self._file.close()

            self._file = open(
                self.manifest,
                "rb",
            )

            self._pid = pid

        self._file.seek(
            int(self.offsets[index])
        )

        return json.loads(
            self._file.readline()
        )

    def choose_answer(
        self,
        record,
        index,
    ):
        if not self.training:
            return record["answer"]

        if (
            record["source"] == "vqav2"
            and self.config.answer_strategy
            == "sample"
        ):
            rng = random.Random(
                self.config.seed
                + index
                + self.epoch * len(self)
            )

            answers = [
                answer
                for answer in record["answers"]
                if answer.strip()
            ]

            if answers:
                return rng.choice(answers)

        return record["answer"]

    def __getitem__(self, index):
        record = self.read_record(index)

        image_path = (
            self.image_dir / record["image"]
        )

        with Image.open(image_path) as source:
            image = source.convert("RGB")

        image = self.transform(image)

        question = record["question"]

        answer = self.choose_answer(
            record,
            index,
        )

        question_ids = self.tokenizer.encode(
            question
        )

        answer_ids = self.tokenizer.encode(
            answer
        )

        answer_ids = answer_ids[
            :self.config.max_answer_tokens
        ]

        max_question_length = (
            self.config.max_text_length
            - len(answer_ids)
            - 4
        )

        if max_question_length <= 0:
            raise ValueError(
                "Insufficient text context."
            )

        question_ids = question_ids[
            :max_question_length
        ]

        prompt_ids = [
            self.tokenizer.bos_id,
            self.tokenizer.user_id,
            *question_ids,
            self.tokenizer.turn_end_id,
            self.tokenizer.assistant_id,
        ]

        reply_ids = [
            *answer_ids,
            self.tokenizer.eos_id,
        ]

        sequence = prompt_ids + reply_ids

        input_ids = sequence[:-1]

        targets = (
            [-100] * (len(prompt_ids) - 1)
            + reply_ids
        )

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

            "prompt_ids": torch.tensor(
                prompt_ids,
                dtype=torch.long,
            ),

            "record": record,
        }


class VQACollator:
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

        return {
            "images": images,

            "input_ids": input_ids,

            "targets": targets,

            "attention_mask": input_ids.ne(
                self.pad_id
            ),

            "prompt_ids": [
                item["prompt_ids"]
                for item in examples
            ],

            "records": [
                item["record"]
                for item in examples
            ],
        }