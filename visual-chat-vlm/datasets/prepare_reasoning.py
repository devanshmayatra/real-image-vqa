import argparse
import json
import random

from pathlib import Path
from collections import Counter

from tokenizer.bpe import VLMTokenizer
from tokenizer.chat_template import ChatTemplate


EXPLANATION_PROMPTS = (
    "Answer in a complete sentence.",
    "Give a clear answer based on the image.",
    "Describe the visual evidence relevant to the question.",
)


SYSTEM_MESSAGE = (
    "You are a visual reasoning assistant. "
    "Use the visual information available in "
    "the image. Avoid unsupported assumptions."
)


def reasoning_category(record):
    operations = set(
        record.get("operations", [])
    )

    semantic = record.get(
        "question_type",
        "other",
    )

    if any(
        "compare" in operation
        for operation in operations
    ):
        return "comparison"

    if any(
        "relate" in operation
        for operation in operations
    ):
        return "relation"

    if semantic == "attribute":
        return "attribute"

    if semantic == "relation":
        return "relation"

    if semantic == "category":
        return "classification"

    return semantic


def create_reasoning_example(
    record,
    rng,
):
    question = record["question"].strip()

    answer = record["answer"].strip()

    full_answer = record.get(
        "full_answer",
        "",
    ).strip()

    if not question or not answer:
        return None

    if not full_answer:
        return None

    if full_answer.lower() == answer.lower():
        return None

    # Request a full answer without requiring
    # evidence absent from the annotation.
    instruction = rng.choice(
        EXPLANATION_PROMPTS[:2]
    )

    messages = [
        {
            "role": "system",
            "content": SYSTEM_MESSAGE,
        },

        {
            "role": "user",
            "content": (
                f"{question} {instruction}"
            ),
        },

        {
            "role": "assistant",
            "content": full_answer,
        },
    ]

    return {
        "image": record["image"],

        "image_id": record["image_id"],

        "question_id": record["question_id"],

        "source": "gqa_reasoning",

        "category": reasoning_category(
            record
        ),

        "reference_answer": answer,

        "operations": record.get(
            "operations",
            [],
        ),

        "messages": messages,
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
        "--tokenizer-dir",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--max-length",
        type=int,
        default=1024,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    args = parser.parse_args()

    tokenizer = VLMTokenizer.load(
        args.tokenizer_dir
    )

    template = ChatTemplate(tokenizer)

    rng = random.Random(args.seed)

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = args.output.with_suffix(
        ".jsonl.tmp"
    )

    categories = Counter()

    accepted = 0
    skipped = 0

    with open(
        args.input,
        "r",
        encoding="utf-8",
    ) as source, open(
        temporary,
        "w",
        encoding="utf-8",
    ) as destination:

        for line in source:
            if not line.strip():
                continue

            record = json.loads(line)

            if record["source"] != "gqa":
                continue

            example = create_reasoning_example(
                record,
                rng,
            )

            if example is None:
                skipped += 1
                continue

            try:
                encoded = template.encode_training(
                    example["messages"],
                    max_length=args.max_length,
                )

            except ValueError:
                skipped += 1
                continue

            example["num_tokens"] = len(
                encoded["input_ids"]
            )

            destination.write(
                json.dumps(
                    example,
                    ensure_ascii=False,
                )
                + "\n"
            )

            accepted += 1

            categories[
                example["category"]
            ] += 1

    if accepted == 0:
        raise RuntimeError(
            "No valid reasoning examples."
        )

    temporary.replace(args.output)

    print("=" * 60)

    print(
        f"Reasoning examples: {accepted:,}"
    )

    print(
        f"Skipped examples: {skipped:,}"
    )

    for category, count in categories.items():
        print(
            f"{category:<25} {count:,}"
        )

    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()