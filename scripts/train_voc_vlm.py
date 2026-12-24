import argparse
import json
from math import isfinite
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import ConcatDataset, DataLoader, RandomSampler

from scripts.voc_text_model import (
    LocalizedVOCTextVLM,
    VOCTextVLM,
    balanced_center_loss,
    generate_voc_reply,
)
from scripts.voc_vlm_data import (
    VOC_EOS_ID,
    VOCSpatialTextDataset,
    collate_voc_text,
    load_voc_text_splits,
)


@torch.inference_mode()
def evaluate(model, dataset, device, unequal_results=None):
    model.eval()
    count_hits = exact_hits = unequal_hits = unequal_total = 0
    center_hits = [0, 0]
    center_total = [0, 0]

    for index in range(0, len(dataset), 2):
        left, right = dataset[index], dataset[index + 1]
        image_tokens = model.encode_image(left["image"].unsqueeze(0).to(device))

        if "center_targets" in left:
            scores = model.center_head(image_tokens)[0].transpose(0, 1)
            expected_cells = left["center_targets"].flatten(1).to(device).bool()

            for channel in range(2):
                k = int(expected_cells[channel].sum().item())
                if k:
                    top_cells = scores[channel].topk(k).indices
                    center_hits[channel] += int(
                        expected_cells[channel, top_cells].sum().item()
                    )
                    center_total[channel] += k

        pair_correct = []
        for example in (left, right):
            expected = list(example["answer"].encode("utf-8"))
            reply = generate_voc_reply(model, image_tokens, example["question"])
            end = reply.index(VOC_EOS_ID) if VOC_EOS_ID in reply else len(reply)
            correct = reply[:end] == expected

            count_hits += int(correct)
            exact_hits += int(reply == expected + [VOC_EOS_ID])
            pair_correct.append(correct)

        if left["answer"] != right["answer"]:
            pair_ok = all(pair_correct)
            unequal_total += 1
            unequal_hits += int(pair_ok)
            if unequal_results is not None:
                unequal_results.append(pair_ok)

    return {
        "count_hits": count_hits,
        "exact_hits": exact_hits,
        "questions": len(dataset),
        "unequal_hits": unequal_hits,
        "unequal_pairs": unequal_total,
        "center_hits": center_hits,
        "center_total": center_total,
    }


def save_checkpoint(path, checkpoint):
    temporary = path.with_suffix(".pt.tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--voc-root", type=Path, required=True)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("splits/voc2007_spatial_qa_v1.json"),
    )
    parser.add_argument("--center-manifest", type=Path)
    parser.add_argument("--run-dir", type=Path, default=Path("runs/direct-voc-vlm"))
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--disable-cudnn", action="store_true")
    parser.add_argument("--nonzero-weight", type=float, default=1.0)
    parser.add_argument("--mirror-train", action="store_true")
    args = parser.parse_args()

    if not isfinite(args.nonzero_weight) or args.nonzero_weight <= 0:
        parser.error("--nonzero-weight must be finite and positive")

    if args.disable_cudnn:
        torch.backends.cudnn.enabled = False

    print(f"Nonzero reply weight: {args.nonzero_weight:g}")
    print(f"cuDNN enabled: {torch.backends.cudnn.enabled}")

    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    center_records = None
    if args.center_manifest is not None:
        center_records = json.loads(args.center_manifest.read_text(encoding="utf-8"))

    train, val = load_voc_text_splits(
        args.voc_root, args.manifest, center_records=center_records
    )
    train_data = train
    mirror_val = None
    sampler = None

    if args.mirror_train:
        mirror_train = VOCSpatialTextDataset(
            args.voc_root,
            train.records,
            mirror=True,
            center_records=center_records,
        )
        mirror_val = VOCSpatialTextDataset(
            args.voc_root,
            val.records,
            mirror=True,
            center_records=center_records,
        )
        train_data = ConcatDataset([train, mirror_train])
        sampler = RandomSampler(
            train_data,
            replacement=False,
            num_samples=len(train),
            generator=torch.Generator().manual_seed(42),
        )
        print(
            f"Mirror training: {len(train_data)} available questions, "
            f"{len(sampler)} per epoch"
        )

    loader = DataLoader(
        train_data,
        batch_size=args.batch_size,
        shuffle=sampler is None,
        sampler=sampler,
        num_workers=args.workers,
        collate_fn=collate_voc_text,
        generator=torch.Generator().manual_seed(42),
    )

    model_class = LocalizedVOCTextVLM if center_records is not None else VOCTextVLM
    model = model_class().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)

    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Device: {device} | train: {len(train)} | eval: {len(val)}")
    print(f"Parameters: {total:,} total | {trainable:,} trainable")

    if not args.smoke:
        args.run_dir.mkdir(parents=True, exist_ok=True)

    best_score = (-1, -1)

    for epoch in range(1, args.epochs + 1):
        model.train()
        weighted_loss_sum = 0.0
        weight_sum = 0.0

        for batch in loader:
            images = batch["images"].to(device)
            input_ids = batch["input_ids"].to(device)
            targets = batch["targets"].to(device)

            optimizer.zero_grad(set_to_none=True)
            if center_records is not None:
                logits, center_logits = model.forward_with_localization(
                    images, input_ids
                )
            else:
                logits = model(images, input_ids)

            supervised = targets.ne(-100)
            first_reply_position = batch["prompt_lengths"].to(device) - 1
            first_reply_byte = targets.gather(1, first_reply_position[:, None])

            # Counts are decimal strings without leading zeros.
            reply_weights = torch.ones_like(first_reply_byte, dtype=logits.dtype)
            reply_weights.masked_fill_(
                first_reply_byte.ne(ord("0")), args.nonzero_weight
            )
            token_weights = supervised * reply_weights

            token_losses = F.cross_entropy(
                logits.transpose(1, 2),
                targets,
                ignore_index=-100,
                reduction="none",
            )
            batch_loss_sum = (token_losses * token_weights).sum()
            batch_weight = token_weights.sum()
            loss = batch_loss_sum / batch_weight

            if center_records is not None:
                center_targets = batch["center_targets"].to(device)
                location_loss = balanced_center_loss(center_logits, center_targets)
                loss = loss + 0.5 * location_loss

            if not torch.isfinite(loss).item():
                raise RuntimeError(f"Non-finite loss at epoch {epoch}")

            loss.backward()
            optimizer.step()

            if args.smoke:
                if center_records is not None:
                    print(f"Center loss: {location_loss.item():.4f}")
                print(f"One training update passed | loss {loss.item():.4f}")
                return

            weighted_loss_sum += batch_loss_sum.detach().item()
            weight_sum += batch_weight.item()

        print(f"Epoch {epoch:02d} | train answer loss {weighted_loss_sum / weight_sum:.4f}")

        if epoch % args.eval_every != 0 and epoch != args.epochs:
            continue

        original_results = []
        metrics = evaluate(model, val, device, unequal_results=original_results)

        if center_records is not None:
            people_hits, bicycle_hits = metrics["center_hits"]
            people_total, bicycle_total = metrics["center_total"]
            print(
                f"Center cells | people {people_hits}/{people_total}"
                f" | bicycle {bicycle_hits}/{bicycle_total}"
            )

        if mirror_val is not None:
            mirror_results = []
            mirror_metrics = evaluate(
                model, mirror_val, device, unequal_results=mirror_results
            )
            assert len(original_results) == len(mirror_results)

            metrics["mirror_unequal_hits"] = mirror_metrics["unequal_hits"]
            metrics["both_views_hits"] = sum(
                original_ok and mirror_ok
                for original_ok, mirror_ok in zip(original_results, mirror_results)
            )
            print(
                f"Mirrored unequal pairs: {metrics['mirror_unequal_hits']}/{len(mirror_results)}"
                f" | Both views correct: {metrics['both_views_hits']}/{len(original_results)}"
            )

        print(
            f"Eval | counts {metrics['count_hits']}/{metrics['questions']}"
            f" | count + EOS {metrics['exact_hits']}/{metrics['questions']}"
            f" | unequal pairs {metrics['unequal_hits']}/{metrics['unequal_pairs']}"
        )

        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "metrics": metrics,
            "nonzero_weight": args.nonzero_weight,
        }
        save_checkpoint(args.run_dir / "last.pt", checkpoint)

        score = (metrics["unequal_hits"], metrics["count_hits"])
        if mirror_val is not None:
            score = (metrics["both_views_hits"], *score)

        if score > best_score:
            best_score = score
            save_checkpoint(args.run_dir / "best.pt", checkpoint)
            print(f"Saved best.pt at epoch {epoch}")


if __name__ == "__main__":
    main()