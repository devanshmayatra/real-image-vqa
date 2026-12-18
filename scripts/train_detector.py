import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_320_fpn

from scripts.voc_detection import (
    VOCDetectionDataset,
    build_detection_records,
    collate_detection,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--voc-root", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, default=Path("runs/voc-detector"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--smoke", action="store_true", help="Run one update and exit.")
    args = parser.parse_args()

    torch.manual_seed(42)
    device = torch.device("cuda")

    records = build_detection_records(args.voc_root, "train")
    loader = DataLoader(
        VOCDetectionDataset(records),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        collate_fn=collate_detection,
    )

    model = fasterrcnn_mobilenet_v3_large_320_fpn(
        weights=None, weights_backbone=None, num_classes=3
    ).to(device)
    optimizer = torch.optim.SGD(
        model.parameters(), lr=1e-3, momentum=0.9, weight_decay=5e-4
    )

    print(f"GPU {torch.cuda.get_device_name(0)} | training images {len(records)}")

    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        images_seen = 0

        for images, targets in loader:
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

        args.run_dir.mkdir(parents=True, exist_ok=True)
        temporary = args.run_dir / "last.pt.tmp"
        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
        }, temporary)
        temporary.replace(args.run_dir / "last.pt")


if __name__ == "__main__":
    main()