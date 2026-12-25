import json
import random

from collections import defaultdict
from pathlib import Path

import torch
from torch.utils.data import Dataset

from PIL import Image

import torchvision.transforms as T
import torchvision.transforms.functional as TF

from configs.vision import VISION_CONFIG


IMAGE_MEAN = (0.485, 0.456, 0.406)
IMAGE_STD = (0.229, 0.224, 0.225)


class COCOVisionDataset(Dataset):
    def __init__(
        self,
        image_dir,
        annotation_file,
        config=VISION_CONFIG,
        training=True,
        excluded_ids=None,
        included_ids=None,
    ):
        self.image_dir = Path(image_dir)
        self.annotation_file = Path(annotation_file)

        self.config = config
        self.training = training

        with open(
            self.annotation_file,
            "r",
            encoding="utf-8",
        ) as file:
            data = json.load(file)

        excluded_ids = {
            int(value)
            for value in (excluded_ids or [])
        }

        if included_ids is not None:
            included_ids = {
                int(value)
                for value in included_ids
            }

        categories = sorted(
            data["categories"],
            key=lambda item: item["id"],
        )

        self.class_names = [
            category["name"]
            for category in categories
        ]

        self.category_to_index = {
            category["id"]: index
            for index, category in enumerate(categories)
        }

        if len(categories) != config.num_classes:
            raise ValueError(
                f"Expected {config.num_classes} classes, "
                f"found {len(categories)}."
            )

        self.records = []

        annotations = defaultdict(list)

        for annotation in data["annotations"]:
            if annotation.get("iscrowd", 0):
                continue

            x, y, width, height = annotation["bbox"]

            if width <= 0 or height <= 0:
                continue

            category_id = annotation["category_id"]

            annotations[
                annotation["image_id"]
            ].append({
                "box": [
                    x,
                    y,
                    x + width,
                    y + height,
                ],
                "label": self.category_to_index[
                    category_id
                ],
            })

        for image in data["images"]:
            image_id = image["id"]

            if image_id in excluded_ids:
                continue

            if (
                included_ids is not None
                and image_id not in included_ids
            ):
                continue

            objects = annotations[image_id]

            if not objects:
                continue

            self.records.append({
                "image_id": image_id,
                "filename": image["file_name"],
                "objects": objects,
            })

        if not self.records:
            raise RuntimeError(
                "No vision training records found."
            )

        self.normalize = T.Normalize(
            mean=IMAGE_MEAN,
            std=IMAGE_STD,
        )

        self.color_augmentation = T.Compose([
            T.RandomApply(
                [
                    T.ColorJitter(
                        brightness=0.3,
                        contrast=0.3,
                        saturation=0.3,
                        hue=0.08,
                    )
                ],
                p=config.color_jitter_probability,
            ),
        ])

        self.contrastive_transform = T.Compose([
            T.RandomResizedCrop(
                config.image_size,
                scale=(0.4, 1.0),
            ),

            T.RandomHorizontalFlip(
                p=config.horizontal_flip_probability
            ),

            T.RandomApply(
                [
                    T.ColorJitter(
                        brightness=0.4,
                        contrast=0.4,
                        saturation=0.4,
                        hue=0.1,
                    )
                ],
                p=config.color_jitter_probability,
            ),

            T.RandomGrayscale(
                p=config.grayscale_probability
            ),

            T.RandomApply(
                [
                    T.GaussianBlur(
                        kernel_size=15,
                        sigma=(0.1, 2.0),
                    )
                ],
                p=0.5,
            ),

            T.ToTensor(),

            self.normalize,
        ])

        self.grid_y, self.grid_x = torch.meshgrid(
            torch.arange(config.grid_size),
            torch.arange(config.grid_size),
            indexing="ij",
        )

    def __len__(self):
        return len(self.records)

    def create_center_targets(
        self,
        boxes,
        labels,
    ):
        grid_size = self.config.grid_size

        targets = torch.zeros(
            self.config.num_classes,
            grid_size,
            grid_size,
            dtype=torch.float32,
        )

        for box, label in zip(boxes, labels):
            x1, y1, x2, y2 = box.tolist()

            center_x = (
                (x1 + x2) / 2
                / self.config.patch_size
            )

            center_y = (
                (y1 + y2) / 2
                / self.config.patch_size
            )

            cell_x = min(
                grid_size - 1,
                max(0, int(center_x)),
            )

            cell_y = min(
                grid_size - 1,
                max(0, int(center_y)),
            )

            sigma = self.config.center_sigma

            gaussian = torch.exp(
                -(
                    (self.grid_x - cell_x).square()
                    + (self.grid_y - cell_y).square()
                )
                / (2 * sigma**2)
            )

            index = int(label)

            targets[index] = torch.maximum(
                targets[index],
                gaussian,
            )

        return targets

    def __getitem__(self, index):
        record = self.records[index]

        image_path = (
            self.image_dir / record["filename"]
        )

        with Image.open(image_path) as source:
            image = source.convert("RGB")

        width, height = image.size

        boxes = torch.tensor(
            [
                obj["box"]
                for obj in record["objects"]
            ],
            dtype=torch.float32,
        )

        labels = torch.tensor(
            [
                obj["label"]
                for obj in record["objects"]
            ],
            dtype=torch.long,
        )

        class_targets = torch.zeros(
            self.config.num_classes,
            dtype=torch.float32,
        )

        class_targets[labels] = 1.0

        size = self.config.image_size

        boxes[:, [0, 2]] *= size / width
        boxes[:, [1, 3]] *= size / height

        boxes.clamp_(0, size)

        if self.training:
            contrastive_view = (
                self.contrastive_transform(image)
            )

        image = TF.resize(
            image,
            [size, size],
        )

        if self.training:
            if (
                random.random()
                < self.config.horizontal_flip_probability
            ):
                image = TF.hflip(image)

                old_x1 = boxes[:, 0].clone()
                old_x2 = boxes[:, 2].clone()

                boxes[:, 0] = size - old_x2
                boxes[:, 2] = size - old_x1

            image = self.color_augmentation(image)

        pixels = TF.to_tensor(image)
        pixels = self.normalize(pixels)

        center_targets = self.create_center_targets(
            boxes,
            labels,
        )

        result = {
            "images": pixels,
            "class_targets": class_targets,
            "center_targets": center_targets,
            "image_id": record["image_id"],
        }

        if self.training:
            result["contrastive_view"] = (
                contrastive_view
            )

        return result