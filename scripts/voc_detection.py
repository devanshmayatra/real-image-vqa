import xml.etree.ElementTree as ET

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms.functional import to_tensor

DETECTOR_LABELS = {"person": 1, "bicycle": 2}

def read_box(obj):
    box = obj.find("bndbox")
    return tuple(
        int(box.findtext(key)) for key in ("xmin", "ymin", "xmax", "ymax")
    )


def build_detection_records(root, split):
    split_file = root / "ImageSets" / "Main" / f"{split}.txt"
    records = []

    for image_id in split_file.read_text().split():
        xml_path = root / "Annotations" / f"{image_id}.xml"
        annotation = ET.parse(xml_path).getroot()
        boxes, labels = [], []

        for obj in annotation.findall("object"):
            name = obj.findtext("name")
            if name in DETECTOR_LABELS and obj.findtext("difficult") != "1":
                xmin, ymin, xmax, ymax = read_box(obj)
                # Convert VOC's 1-based inclusive boxes to 0-based half-open boxes.
                boxes.append((xmin - 1, ymin - 1, xmax, ymax))
                labels.append(DETECTOR_LABELS[name])

        records.append({
            "image_id": image_id,
            "image_path": root / "JPEGImages" / annotation.findtext("filename"),
            "boxes": boxes,
            "labels": labels,
        })

    return records

class VOCDetectionDataset(Dataset):
    def __init__(self, records):
        self.records = records

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]

        with Image.open(record["image_path"]) as image:
            pixels = to_tensor(image.convert("RGB"))

        target = {
            "boxes": torch.tensor(record["boxes"], dtype=torch.float32).reshape(-1, 4),
            "labels": torch.tensor(record["labels"], dtype=torch.int64),
        }
        return pixels, target


def collate_detection(batch):
    images, targets = zip(*batch)
    return list(images), list(targets)