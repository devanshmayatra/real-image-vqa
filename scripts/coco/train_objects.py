import argparse
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from scripts.coco.object_data import CocoObjectDataset
from scripts.coco.object_model import CocoObjectClassifier


def macro_average_precision(scores, targets):
    """Average AP across classes with both positives and negatives."""
    class_aps = []

    for class_scores, class_targets in zip(scores.T, targets.T):
        positives = class_targets.sum()
        if positives.item() in (0, len(class_targets)):
            continue

        ranked_scores, order = class_scores.sort(descending=True)
        true_positives = class_targets[order].cumsum(dim=0)

        # Evaluate at each distinct score so ties are handled together.
        _, group_sizes = torch.unique_consecutive(
            ranked_scores, return_counts=True
        )
        last = group_sizes.cumsum(dim=0) - 1
        tp = true_positives[last]
        precision = tp / (last + 1)
        recall = tp / positives
        recall_gain = torch.diff(recall, prepend=recall.new_zeros(1))
        class_aps.append((precision * recall_gain).sum())

    if not class_aps:
        raise ValueError("No validation class has both positive and negative examples.")

    return torch.stack(class_aps).mean().item(), len(class_aps)


@torch.inference_mode()
def evaluate(model, loader, device, class_frequency):
    model.eval()
    scores, targets = [], []

    for batch in loader:
        scores.append(model(batch["image"].to(device)).cpu())
        targets.append(batch["targets"])

    scores = torch.cat(scores)
    targets = torch.cat(targets)

    model_map, classes = macro_average_precision(scores, targets)
    prior_map, _ = macro_average_precision(
        class_frequency.expand_as(scores), targets
    )
    return {"map": model_map, "frequency_map": prior_map, "classes": classes}


def save_checkpoint(path, checkpoint):
    temporary = path.with_suffix(".pt.tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--coco-root", type=Path, default=Path("data/coco"))
    parser.add_argument("--run-dir", type=Path, default=Path("runs/coco-objects"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--disable-cudnn", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    if args.disable_cudnn:
        torch.backends.cudnn.enabled = False

    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = args.coco_root
    annotations = root / "annotations"

    train = CocoObjectDataset(
        root / "train2017",
        annotations / "captions_train2017_5k_seed42.json",
        annotations / "instances_train2017.json",
    )
    val = CocoObjectDataset(
        root / "val2017",
        annotations / "captions_val2017_128_seed43.json",
        annotations / "instances_val2017.json",
    )
    assert train.class_names == val.class_names

    train_loader = DataLoader(
        train, batch_size=args.batch_size, shuffle=True,
        num_workers=args.workers, generator=torch.Generator().manual_seed(42),
    )
    val_loader = DataLoader(
        val, batch_size=args.batch_size, shuffle=False, num_workers=args.workers,
    )

    model = CocoObjectClassifier(num_classes=len(train.class_names)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)

    positives = train.targets.sum(dim=0)
    class_frequency = positives / len(train)

    # Modest extra weight for rare positive labels.
    negatives = len(train) - positives
    pos_weight = (negatives / positives.clamp_min(1)).sqrt().clamp(1, 10)
    pos_weight[positives == 0] = 1
    pos_weight = pos_weight.to(device)

    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Device: {device} | cuDNN enabled: {torch.backends.cudnn.enabled}")
    print(f"Train: {len(train):,} photos | Validation: {len(val)} photos")
    print(f"Parameters: {total:,} total | {trainable:,} trainable")

    if not args.smoke:
        args.run_dir.mkdir(parents=True, exist_ok=True)

    best_map = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_total = 0.0

        for batch in train_loader:
            images = batch["image"].to(device)
            targets = batch["targets"].to(device)

            optimizer.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(
                model(images), targets, pos_weight=pos_weight
            )
            if not torch.isfinite(loss).item():
                raise RuntimeError(f"Non-finite training loss at epoch {epoch}")

            loss.backward()
            optimizer.step()

            if args.smoke:
                print(f"One training update passed | loss {loss.item():.4f}")
                return

            loss_total += loss.item() * len(images)

        metrics = evaluate(model, val_loader, device, class_frequency)
        print(
            f"Epoch {epoch:02d} | train loss {loss_total / len(train):.4f}"
            f" | val mAP {metrics['map']:.2%}"
            f" | frequency baseline {metrics['frequency_map']:.2%}"
            f" | classes {metrics['classes']}"
        )

        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "class_names": train.class_names,
            "metrics": metrics,
        }
        save_checkpoint(args.run_dir / "last.pt", checkpoint)

        if metrics["map"] > best_map:
            best_map = metrics["map"]
            save_checkpoint(args.run_dir / "best.pt", checkpoint)
            print(f"Saved best.pt at epoch {epoch}")


if __name__ == "__main__":
    main()