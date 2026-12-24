import json
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset
from torchvision.transforms.functional import to_tensor


class CocoObjectDataset(Dataset):
    def __init__(self, image_root, subset_manifest, instances_path, image_size=224):
        self.image_root = Path(image_root)
        self.image_size = image_size

        subset = json.loads(Path(subset_manifest).read_text(encoding="utf-8"))
        instances = json.loads(Path(instances_path).read_text(encoding="utf-8"))
        self.records = subset["images"]

        categories = sorted(instances["categories"], key=lambda row: row["id"])
        self.class_names = [row["name"] for row in categories]
        class_index = {row["id"]: i for i, row in enumerate(categories)}

        selected = {row["id"] for row in self.records}
        labels = defaultdict(set)
        for obj in instances["annotations"]:
            if obj["image_id"] in selected and not obj["iscrowd"]:
                labels[obj["image_id"]].add(class_index[obj["category_id"]])

        self.targets = torch.zeros(len(self.records), len(categories))
        for index, record in enumerate(self.records):
            positive = sorted(labels[record["id"]])
            if positive:
                self.targets[index, positive] = 1

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        with Image.open(self.image_root / record["file_name"]) as source:
            image = ImageOps.pad(
                source.convert("RGB"),
                (self.image_size, self.image_size),
                method=Image.Resampling.BILINEAR,
                color=(0, 0, 0),
            )

        return {
            "image": to_tensor(image),
            "targets": self.targets[index],
            "image_id": record["id"],
        }