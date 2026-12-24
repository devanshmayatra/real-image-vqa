import json
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset
from torchvision.transforms.functional import to_tensor

VOC_EOS_ID = 256
VOC_PAD_ID = 257

class VOCSpatialTextDataset(Dataset):
    def __init__(self, voc_root, records, image_size=224, mirror=False):
        self.image_root = Path(voc_root) / "JPEGImages"
        self.records = records
        self.image_size = image_size
        self.mirror = mirror

    def __len__(self):
        return 2 * len(self.records)

    def __getitem__(self, index):
        photo_index, side_index = divmod(index, 2)
        record = self.records[photo_index]
        image_id = record["image_id"]
        side = ("left", "right")[side_index]

        with Image.open(self.image_root / f"{image_id}.jpg") as source:
            image = ImageOps.pad(
                source.convert("RGB"),
                (self.image_size, self.image_size),
                method=Image.Resampling.BILINEAR,
                color=(0, 0, 0),
            )

        image_tensor = to_tensor(image)
        answer_side = side

        if self.mirror:
            image_tensor = image_tensor.flip(-1)
            answer_side = ("right", "left")[side_index]

        return {
            "image": image_tensor,
            "question": f"How many people are to the {side} of the bicycle?\n",
            "answer": str(record[f"{answer_side}_count"]),
            "image_id": image_id,
        }


def load_voc_text_splits(voc_root, manifest_path):
    records = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    return (
        VOCSpatialTextDataset(voc_root, records["train"]),
        VOCSpatialTextDataset(voc_root, records["eval"]),
    )


def collate_voc_text(examples):
    inputs, targets, prompt_lengths = [], [], []

    for example in examples:
        prompt = list(example["question"].encode("utf-8"))
        reply = list(example["answer"].encode("utf-8")) + [VOC_EOS_ID]

        inputs.append(torch.tensor((prompt + reply)[:-1], dtype=torch.long))
        targets.append(torch.tensor(
            ([-100] * len(prompt) + reply)[1:],
            dtype=torch.long,
        ))
        prompt_lengths.append(len(prompt))

    return {
        "images": torch.stack([example["image"] for example in examples]),
        "input_ids": pad_sequence(inputs, batch_first=True, padding_value=VOC_PAD_ID),
        "targets": pad_sequence(targets, batch_first=True, padding_value=-100),
        "prompt_lengths": torch.tensor(prompt_lengths),
    }