import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_320_fpn
from torchvision.ops import box_iou

from scripts.voc_detection import (
    DETECTOR_LABELS,
    VOCDetectionDataset,
    build_detection_records,
    collate_detection,
)


@torch.inference_mode()
def top_bicycle_recall(model, loader, device):
    model.eval()
    bicycle_label = DETECTOR_LABELS["bicycle"]
    hits = total = 0

    for images, targets in loader:
        predictions = model([image.to(device) for image in images])

        for prediction, target in zip(predictions, targets):
            total += 1
            keep = (prediction["labels"] == bicycle_label) & (
                prediction["scores"] >= 0.05
            )
            boxes = prediction["boxes"][keep]

            if len(boxes):
                best = prediction["scores"][keep].argmax()
                reference = target["boxes"][target["labels"] == bicycle_label]
                iou = box_iou(boxes[best].unsqueeze(0), reference.to(device))
                hits += int(iou.item() >= 0.50)

    return hits, total


class HorizontalFlipVOC(VOCDetectionDataset):
    def __getitem__(self, index):
        image, target = super().__getitem__(index)

        if torch.rand(()).item() < 0.5:
            width = image.shape[-1]
            image = image.flip(dims=(-1,))

            boxes = target["boxes"].clone()
            boxes[:, 0] = width - target["boxes"][:, 2]
            boxes[:, 2] = width - target["boxes"][:, 0]
            target["boxes"] = boxes

        return image, target

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--voc-root", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, default=Path("runs/voc-detector-v3"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--min-size", type=int, default=320)
    parser.add_argument("--max-size", type=int, default=640)
    parser.add_argument("--smoke", action="store_true", help="Run one update and exit.")
    args = parser.parse_args()

    torch.manual_seed(42)
    device = torch.device("cuda")
    bicycle_label = DETECTOR_LABELS["bicycle"]

    records = build_detection_records(args.voc_root, "train")
    has_bicycle = [bicycle_label in record["labels"] for record in records]
    n_bicycle = sum(has_bicycle)
    n_other = len(records) - n_bicycle
    if not n_bicycle or not n_other:
        raise ValueError("Expected training images both with and without bicycles.")

    sample_weights = [
        0.25 / n_bicycle if present else 0.75 / n_other
        for present in has_bicycle
    ]
    sampler = WeightedRandomSampler(
        sample_weights,
        num_samples=len(records),
        replacement=True,
        generator=torch.Generator().manual_seed(42),
    )
    train_loader = DataLoader(
        HorizontalFlipVOC(records),
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=args.workers,
        collate_fn=collate_detection,
    )

    val_records = [
        record for record in build_detection_records(args.voc_root, "val")
        if record["labels"].count(bicycle_label) == 1
    ]
    if not val_records:
        raise ValueError("No validation images with exactly one eligible bicycle.")

    val_loader = DataLoader(
        VOCDetectionDataset(val_records),
        batch_size=args.batch_size,
        num_workers=args.workers,
        collate_fn=collate_detection,
    )

    model = fasterrcnn_mobilenet_v3_large_320_fpn(
        weights=None,
        weights_backbone=None,
        num_classes=3,
    ).to(device)
    model.transform.min_size = (args.min_size,)
    model.transform.max_size = args.max_size

    optimizer = torch.optim.SGD(
        model.parameters(), lr=1e-3, momentum=0.9, weight_decay=5e-4
    )

    print(f"GPU {torch.cuda.get_device_name(0)} | training images {len(records)}")
    print(f"Detector resize min {args.min_size} | max {args.max_size}")

    best_hits = -1

    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        images_seen = 0

        for images, targets in train_loader:
            images = [image.to(device) for image in images]
            targets = [
                {key: value.to(device) for key, value in target.items()}
                for target in targets
            ]

            optimizer.zero_grad(set_to_none=True)
            losses = model(images, targets)
            loss = sum(losses.values())

            if not torch.isfinite(loss).item():
                raise RuntimeError(f"Non-finite loss at epoch {epoch}: {losses}")

            loss.backward()
            optimizer.step()

            if args.smoke:
                print(f"One training update passed | loss {loss.item():.4f}")
                return

            loss_sum += loss.item() * len(images)
            images_seen += len(images)

        print(f"Epoch {epoch:02d} | mean train loss {loss_sum / images_seen:.4f}")

        hits, total = top_bicycle_recall(model, val_loader, device)
        print(f"Epoch {epoch:02d} | top bicycle recall @0.50 IoU: {hits}/{total}")

        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_bicycle_hits": hits,
            "val_bicycle_total": total,
            "min_size": args.min_size,
            "max_size": args.max_size,
        }
        args.run_dir.mkdir(parents=True, exist_ok=True)

        temporary = args.run_dir / "last.pt.tmp"
        torch.save(checkpoint, temporary)
        temporary.replace(args.run_dir / "last.pt")

        if hits > best_hits:
            best_hits = hits
            temporary = args.run_dir / "best.pt.tmp"
            torch.save(checkpoint, temporary)
            temporary.replace(args.run_dir / "best.pt")
            print(f"Saved best.pt at epoch {epoch}")


if __name__ == "__main__":
    main()