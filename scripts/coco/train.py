import argparse
import json
from collections import defaultdict
from functools import partial
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

from scripts.coco.coco_caption_data import (
    CAPTION_PROMPT,
    CaptionTokenizer,
    CocoCaptionDataset,
    collate_coco_captions,
)
from scripts.coco.model import CocoCaptionVLM, generate_caption
from scripts.coco.transfer_vision import load_pretrained_vision


def token_loss_sum(logits, targets):
    return F.cross_entropy(
        logits.transpose(1, 2),
        targets,
        ignore_index=-100,
        reduction="sum",
    )


def validation_data(dataset):
    first_index = {}
    references = defaultdict(list)

    for index, row in enumerate(dataset.annotations):
        image_id = row["image_id"]
        first_index.setdefault(image_id, index)
        references[image_id].append(row["caption"])

    image_ids = list(first_index)
    return Subset(dataset, list(first_index.values())), image_ids, references


@torch.inference_mode()
def evaluate(model, loader, tokenizer, image_ids, references, device):
    model.eval()
    features = []
    text_batches = []

    for batch in loader:
        features.append(model.encode_image(batch["images"].to(device)))
        text_batches.append((batch["input_ids"], batch["targets"]))

    matched_features = torch.cat(features, dim=0)
    assert len(matched_features) == len(image_ids) > 1

    shuffled_features = matched_features.roll(1, dims=0)
    matched_total = shuffled_total = 0.0
    target_tokens = start = 0

    for input_ids, targets in text_batches:
        input_ids = input_ids.to(device)
        targets = targets.to(device)
        stop = start + len(input_ids)

        matched_logits = model.decode(input_ids, matched_features[start:stop])
        shuffled_logits = model.decode(input_ids, shuffled_features[start:stop])

        matched_total += token_loss_sum(matched_logits, targets).item()
        shuffled_total += token_loss_sum(shuffled_logits, targets).item()
        target_tokens += targets.ne(-100).sum().item()
        start = stop

    matched_loss = matched_total / target_tokens
    shuffled_loss = shuffled_total / target_tokens
    metrics = {
        "matched_loss": matched_loss,
        "shuffled_loss": shuffled_loss,
        "image_gain": shuffled_loss - matched_loss,
    }

    samples = []
    for index, image_id in enumerate(image_ids[:6]):
        caption, ended = generate_caption(
            model, matched_features[index:index + 1], tokenizer
        )
        shuffled_caption, shuffled_ended = generate_caption(
            model, shuffled_features[index:index + 1], tokenizer
        )
        samples.append({
            "image_id": image_id,
            "caption": caption,
            "ended_with_eos": ended,
            "shuffled_image_id": image_ids[index - 1],
            "shuffled_caption": shuffled_caption,
            "shuffled_ended_with_eos": shuffled_ended,
            "references": references[image_id],
        })

    return metrics, samples


def check_context(train, val, tokenizer, max_text_length):
    prompt_length = len(tokenizer.encode(CAPTION_PROMPT))
    longest = max(
        prompt_length + len(tokenizer.encode(row["caption"]))
        for dataset in (train, val)
        for row in dataset.annotations
    )
    print(f"Longest input: {longest} tokens | context: {max_text_length}")

    if longest > max_text_length:
        raise ValueError(
            f"Input needs {longest} positions. Increase --max-text-length "
            "to fit it without truncating the caption."
        )


def save_checkpoint(path, checkpoint):
    temporary = path.with_suffix(".pt.tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--coco-root", type=Path, default=Path("data/coco"))
    parser.add_argument("--run-dir", type=Path, default=Path("runs/coco-caption"))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--max-text-length", type=int, default=128)
    parser.add_argument("--disable-cudnn", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--vision-checkpoint", type=Path)
    parser.add_argument("--freeze-vision", action="store_true")
    args = parser.parse_args()

    if args.disable_cudnn:
        torch.backends.cudnn.enabled = False

    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = args.coco_root

    tokenizer = CaptionTokenizer.load(root / "caption_bpe_5k_seed42.json")
    train = CocoCaptionDataset(
        root / "train2017",
        root / "annotations/captions_train2017_5k_seed42.json",
    )
    val = CocoCaptionDataset(
        root / "val2017",
        root / "annotations/captions_val2017_128_seed43.json",
    )

    collate = partial(collate_coco_captions, tokenizer=tokenizer)
    train_loader = DataLoader(
        train,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        collate_fn=collate,
        generator=torch.Generator().manual_seed(42),
    )
    val_subset, val_ids, references = validation_data(val)
    val_loader = DataLoader(
        val_subset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        collate_fn=collate,
    )

    model = CocoCaptionVLM(
        vocab_size=tokenizer.vocab_size,
        max_text_length=args.max_text_length,
    ).to(device)
    if args.vision_checkpoint is not None:
        vision_epoch = load_pretrained_vision(model, args.vision_checkpoint)
        print(f"Loaded pretrained vision encoder from object epoch {vision_epoch}")
    if args.freeze_vision:
        model.patch_embed.requires_grad_(False)
        model.image_positions.requires_grad_(False)
        model.image_encoder.requires_grad_(False)

    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=3e-4,
    )

    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Device: {device} | cuDNN enabled: {torch.backends.cudnn.enabled}")
    print(f"Train: {len(train):,} captions | Validation: {len(val_ids)} photos")
    print(f"Parameters: {total:,} total | {trainable:,} trainable")

    if not args.smoke:
        check_context(train, val, tokenizer, args.max_text_length)
        args.run_dir.mkdir(parents=True, exist_ok=True)

    best_loss = float("inf")

    for epoch in range(1, args.epochs + 1):
        model.train()
        if args.freeze_vision:
            model.image_encoder.eval()
        epoch_loss_sum = 0.0
        epoch_tokens = 0

        for batch in train_loader:
            images = batch["images"].to(device)
            input_ids = batch["input_ids"].to(device)
            targets = batch["targets"].to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(images, input_ids)
            supervised = targets.ne(-100).sum()
            loss_sum = token_loss_sum(logits, targets)
            loss = loss_sum / supervised

            if not torch.isfinite(loss).item():
                raise RuntimeError(f"Non-finite training loss at epoch {epoch}")

            loss.backward()
            optimizer.step()

            if args.smoke:
                print(f"One training update passed | loss {loss.item():.4f}")
                return

            epoch_loss_sum += loss_sum.detach().item()
            epoch_tokens += supervised.item()

        print(f"Epoch {epoch:02d} | train loss {epoch_loss_sum / epoch_tokens:.4f}")

        metrics, samples = evaluate(
            model, val_loader, tokenizer, val_ids, references, device
        )
        print(
            f"Validation | matched {metrics['matched_loss']:.4f}"
            f" | shuffled {metrics['shuffled_loss']:.4f}"
            f" | image gain {metrics['image_gain']:+.4f}"
        )

        samples_path = args.run_dir / f"samples_epoch{epoch:02d}.json"
        samples_path.write_text(
            json.dumps(samples, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "model_config": {
                "vocab_size": tokenizer.vocab_size,
                "max_text_length": args.max_text_length,
            },
            "metrics": metrics,
        }
        save_checkpoint(args.run_dir / "last.pt", checkpoint)

        if metrics["matched_loss"] < best_loss:
            best_loss = metrics["matched_loss"]
            save_checkpoint(args.run_dir / "best.pt", checkpoint)
            print(f"Saved best.pt at epoch {epoch}")


if __name__ == "__main__":
    main()