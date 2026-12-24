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
    def __init__(self, voc_root, records, image_size=224, mirror=False, center_records=None):
        self.image_root = Path(voc_root) / "JPEGImages"
        self.records = records
        self.image_size = image_size
        self.mirror = mirror
        self.center_records = center_records

    def __len__(self):
        return 2 * len(self.records)

    def __getitem__(self, index):
        photo_index, side_index = divmod(index, 2)
        record = self.records[photo_index]
        image_id = record["image_id"]
        side = ("left", "right")[side_index]
        size = self.image_size

        with Image.open(self.image_root / f"{image_id}.jpg") as source:
            source = source.convert("RGB")
            width, height = source.size
            resized = ImageOps.contain(
                source, (size, size), method=Image.Resampling.BILINEAR
            )

        pad_x = round((size - resized.width) / 2)
        pad_y = round((size - resized.height) / 2)
        canvas = Image.new("RGB", (size, size))
        canvas.paste(resized, (pad_x, pad_y))
        pixels = to_tensor(canvas)

        answer_side = ("right", "left")[side_index] if self.mirror else side
        sample = {
            "image": pixels.flip(-1) if self.mirror else pixels,
            "question": f"How many people are to the {side} of the bicycle?\n",
            "answer": str(record[f"{answer_side}_count"]),
            "image_id": image_id,
        }

        if self.center_records is not None:
            annotation = self.center_records[image_id]
            grid = size // 16
            center_map = torch.zeros(2, grid, grid)
            box_groups = (annotation["people_xyxy"], [annotation["bicycle_xyxy"]])

            for channel, boxes in enumerate(box_groups):
                for xmin, ymin, xmax, ymax in boxes:
                    x = ((xmin - 1 + xmax) / 2) * resized.width / width + pad_x
                    y = ((ymin - 1 + ymax) / 2) * resized.height / height + pad_y
                    col = min(grid - 1, max(0, int(x // 16)))
                    row = min(grid - 1, max(0, int(y // 16)))
                    center_map[channel, row, col] = 1

            sample["center_targets"] = center_map.flip(-1) if self.mirror else center_map

        return sample


def load_voc_text_splits(voc_root, manifest_path, center_records=None):
    records = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    return (
        VOCSpatialTextDataset(voc_root, records["train"], center_records=center_records),
        VOCSpatialTextDataset(voc_root, records["eval"], center_records=center_records),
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

    batch =  {
        "images": torch.stack([example["image"] for example in examples]),
        "input_ids": pad_sequence(inputs, batch_first=True, padding_value=VOC_PAD_ID),
        "targets": pad_sequence(targets, batch_first=True, padding_value=-100),
        "prompt_lengths": torch.tensor(prompt_lengths),
    }
    
    if "center_targets" in examples[0]:
        batch["center_targets"] = torch.stack([
            example["center_targets"] for example in examples
        ])

    return batch