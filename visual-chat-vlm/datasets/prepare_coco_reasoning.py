import json
import random

from collections import Counter, defaultdict
from pathlib import Path

from datasets.prepare_multimodal_sft import (
    load_ids,
    conversation_length,
)

from tokenizer.bpe import VLMTokenizer


def questions(groups, width, height, rng):
    pairs = [
        (a, b)
        for a in groups
        if len(groups[a]) == 1
        for b in groups
        if b != a and len(groups[b]) <= 8
    ]

    rng.shuffle(pairs)

    for anchor, target in pairs:
        center = groups[anchor][0]
        points = groups[target]

        axes = [
            (0, width, "left", "right"),
            (1, height, "above", "below"),
        ]

        rng.shuffle(axes)

        for axis, span, low, high in axes:
            offsets = [
                point[axis] - center[axis]
                for point in points
            ]

            if min(map(abs, offsets)) < 0.05 * span:
                continue

            n = sum(d < 0 for d in offsets)
            m = len(points) - n

            def side(direction):
                if axis == 0:
                    return f"to the {direction} of"

                return direction

            for direction, count in (
                (low, n),
                (high, m),
            ):
                question = (
                    f'How many objects of type "{target}" '
                    f"are {side(direction)} the {anchor}? "
                    "Use box centers."
                )

                yield (
                    "count",
                    question,
                    str(count),
                    str(count),
                )

            if len(points) == 1:
                result = low if n else high

                question = (
                    f"Using box centers, is the {target} "
                    f"{side(low)} or {side(high)} "
                    f"the {anchor}?"
                )

                yield (
                    "relation",
                    question,
                    result,
                    result,
                )

            else:
                result = (
                    low if n > m
                    else high if m > n
                    else "equal"
                )

                question = (
                    f"Which side of the {anchor} has "
                    f'more objects of type "{target}" '
                    f"by box center, {low} or {high}? "
                    "Give both counts and say equal "
                    "for a tie."
                )

                answer = (
                    f"{low}: {n}, {high}: {m}. "
                    f"Answer: {result}."
                )

                yield (
                    "comparison",
                    question,
                    answer,
                    result,
                )

            return


def prepare_split(
    name,
    ids,
    images,
    objects,
    crowds,
    tokenizer,
    seed,
):
    rng = random.Random(seed)

    output = Path(
        f"data/manifests/reasoning_{name}.jsonl"
    )

    temporary = output.with_suffix(".jsonl.tmp")

    categories = Counter()
    answer_distribution = Counter()

    image_count = 0
    example_count = 0

    with temporary.open(
        "w",
        encoding="utf-8",
    ) as file:

        for image_id in sorted(ids):
            if image_id not in images:
                raise KeyError(
                    f"Missing COCO image {image_id}"
                )

            metadata = images[image_id]

            groups = {
                category: points
                for category, points
                in objects[image_id].items()
                if category not in crowds[image_id]
                and points
            }

            if len(groups) < 2:
                continue

            examples = list(
                questions(
                    groups,
                    metadata["width"],
                    metadata["height"],
                    rng,
                )
            )

            if not examples:
                continue

            records = []

            for index, example in enumerate(examples):
                category, question, answer, reference = example

                messages = [
                    {
                        "role": "user",
                        "content": question,
                    },
                    {
                        "role": "assistant",
                        "content": answer,
                    },
                ]

                length = conversation_length(
                    messages,
                    tokenizer,
                )

                if length > 1024:
                    break

                record = {
                    "source": "coco_reasoning",
                    "image_id": image_id,
                    "image": metadata["file_name"],
                    "question_id": f"{image_id}_{index}",
                    "category": category,
                    "reference_answer": reference,
                    "messages": messages,
                    "num_tokens": length,
                }

                records.append(record)

            # Preserve complete question groups.
            if len(records) != 3:
                continue

            image_count += 1

            for record in records:
                file.write(
                    json.dumps(
                        record,
                        ensure_ascii=False,
                    ) + "\n"
                )

                categories[record["category"]] += 1

                answer_distribution[
                    record["reference_answer"]
                ] += 1

                example_count += 1

            if image_count % 5000 == 0:
                print(
                    f"{name}: {image_count:,} images | "
                    f"{example_count:,} examples",
                    flush=True,
                )

    if example_count == 0:
        raise RuntimeError(
            f"No reasoning examples for {name}"
        )

    temporary.replace(output)

    print("=" * 60)
    print(f"Split: {name}")
    print(f"Images: {image_count:,}")
    print(f"Reasoning examples: {example_count:,}")
    print(f"Categories: {dict(categories)}")
    print(
        f"Answer distribution: "
        f"{dict(answer_distribution)}"
    )
    print(f"Saved: {output}")


def main():
    tokenizer = VLMTokenizer.load(
        Path("artifacts/tokenizer")
    )

    train_ids = load_ids(
        Path("splits/coco_train_ids.json")
    )

    dev_ids = load_ids(
        Path("splits/coco_dev_ids.json")
    )

    holdout_ids = load_ids(
        Path("splits/vqav2_holdout_ids.json")
    )

    if train_ids & dev_ids:
        raise RuntimeError(
            "Training and development overlap."
        )

    if (train_ids | dev_ids) & holdout_ids:
        raise RuntimeError(
            "Benchmark contamination detected."
        )

    allowed = train_ids | dev_ids

    annotation_path = Path(
        "data/coco/annotations/instances_train2017.json"
    )

    print("Loading COCO annotations...", flush=True)

    data = json.loads(
        annotation_path.read_text()
    )

    categories = {
        row["id"]: row["name"]
        for row in data["categories"]
    }

    images = {
        row["id"]: row
        for row in data["images"]
        if row["id"] in allowed
    }

    objects = defaultdict(
        lambda: defaultdict(list)
    )

    crowds = defaultdict(set)

    for annotation in data["annotations"]:
        image_id = annotation["image_id"]

        if image_id not in allowed:
            continue

        category = categories[
            annotation["category_id"]
        ]

        if annotation.get("iscrowd", 0):
            crowds[image_id].add(category)
            continue

        x, y, width, height = annotation["bbox"]

        if width <= 0 or height <= 0:
            continue

        center_x = x + width / 2
        center_y = y + height / 2

        objects[image_id][category].append(
            (center_x, center_y)
        )

    print(f"Available images: {len(images):,}")
    print(f"Object categories: {len(categories)}")

    del data

    prepare_split(
        "train",
        train_ids,
        images,
        objects,
        crowds,
        tokenizer,
        42,
    )

    prepare_split(
        "dev",
        dev_ids,
        images,
        objects,
        crowds,
        tokenizer,
        43,
    )


if __name__ == "__main__":
    main()
