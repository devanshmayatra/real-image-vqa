import argparse
import json
import random

from pathlib import Path


def save_ids(path, image_ids):
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    payload = {
        "count": len(image_ids),
        "image_ids": sorted(image_ids),
    }

    path.write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--coco-instances",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--vqa-val-questions",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("splits"),
    )

    parser.add_argument(
        "--dev-images",
        type=int,
        default=2000,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    args = parser.parse_args()

    with open(
        args.coco_instances,
        "r",
        encoding="utf-8",
    ) as file:
        coco = json.load(file)

    coco_ids = {
        image["id"]
        for image in coco["images"]
    }

    del coco

    with open(
        args.vqa_val_questions,
        "r",
        encoding="utf-8",
    ) as file:
        vqa = json.load(file)

    benchmark_ids = {
        question["image_id"]
        for question in vqa["questions"]
    }

    eligible_ids = sorted(
        coco_ids - benchmark_ids
    )

    if not 0 < args.dev_images < len(eligible_ids):
        raise ValueError(
            "Invalid development split size."
        )

    rng = random.Random(args.seed)

    rng.shuffle(eligible_ids)

    dev_ids = set(
        eligible_ids[:args.dev_images]
    )

    train_ids = set(
        eligible_ids[args.dev_images:]
    )

    assert not train_ids & benchmark_ids
    assert not train_ids & dev_ids
    assert not dev_ids & benchmark_ids

    save_ids(
        args.output_dir / "coco_train_ids.json",
        train_ids,
    )

    save_ids(
        args.output_dir / "coco_dev_ids.json",
        dev_ids,
    )

    save_ids(
        args.output_dir / "vqav2_holdout_ids.json",
        benchmark_ids,
    )

    print(f"Original COCO images: {len(coco_ids):,}")

    print(
        f"Reserved benchmark images: "
        f"{len(benchmark_ids):,}"
    )

    print(
        f"Overlapping COCO train images removed: "
        f"{len(coco_ids & benchmark_ids):,}"
    )

    print(f"Training images: {len(train_ids):,}")

    print(f"Development images: {len(dev_ids):,}")


if __name__ == "__main__":
    main()