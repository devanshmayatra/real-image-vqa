import argparse
import json
import random

from pathlib import Path
from collections import Counter


def binary_preference(record):
    answer = record["answer"].strip().lower()

    if answer not in {"yes", "no"}:
        return None

    if record["source"] == "vqav2":
        references = [
            item.strip().lower()
            for item in record["answers"]
        ]

        agreement = sum(
            item == answer
            for item in references
        )

        if agreement < 9:
            return None

    elif record["source"] != "gqa":
        return None

    rejected = (
        "no" if answer == "yes"
        else "yes"
    )

    return {
        "image": record["image"],
        "image_id": record["image_id"],
        "question_id": record["question_id"],
        "question": record["question"],
        "chosen": answer,
        "rejected": rejected,
        "source": record["source"],
        "preference_type": "binary_factual",
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--output",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--max-pairs",
        type=int,
        default=50000,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    args = parser.parse_args()

    if args.max_pairs < 2:
        parser.error(
            "At least two preference pairs required."
        )

    rng = random.Random(args.seed)

    groups = {
        "yes": [],
        "no": [],
    }

    seen = Counter()

    capacity = args.max_pairs // 2

    with open(
        args.input,
        "r",
        encoding="utf-8",
    ) as file:
        for line in file:
            if not line.strip():
                continue

            record = json.loads(line)

            preference = binary_preference(
                record
            )

            if preference is None:
                continue

            answer = preference["chosen"]

            seen[answer] += 1

            group = groups[answer]

            # Reservoir sampling
            if len(group) < capacity:
                group.append(preference)

            else:
                index = rng.randrange(
                    seen[answer]
                )

                if index < capacity:
                    group[index] = preference

    count = min(
        len(groups["yes"]),
        len(groups["no"]),
    )

    if count == 0:
        raise RuntimeError(
            "Insufficient balanced preferences."
        )

    selected = (
        rng.sample(groups["yes"], count)
        + rng.sample(groups["no"], count)
    )

    rng.shuffle(selected)

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = args.output.with_suffix(
        ".jsonl.tmp"
    )

    with open(
        temporary,
        "w",
        encoding="utf-8",
    ) as file:
        for item in selected:
            file.write(
                json.dumps(
                    item,
                    ensure_ascii=False,
                )
                + "\n"
            )

    temporary.replace(args.output)

    print("=" * 60)
    print(f"Available preferences: {dict(seen)}")
    print(f"Chosen yes: {count:,}")
    print(f"Chosen no: {count:,}")
    print(f"Total pairs: {len(selected):,}")
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()