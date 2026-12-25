import argparse
import json

from collections import Counter
from pathlib import Path

import ijson

from tokenizer.bpe import VLMTokenizer
from tokenizer.chat_template import ChatTemplate


DEFAULT_SYSTEM = (
    "You are a helpful visual assistant. "
    "Answer accurately and clearly. "
    "If the available information is insufficient, "
    "say so."
)


def read_records(path):
    path = Path(path)

    if path.suffix == ".jsonl":
        with open(
            path,
            "r",
            encoding="utf-8",
        ) as file:
            for line in file:
                if line.strip():
                    yield json.loads(line)

    elif path.suffix == ".json":
        with open(path, "rb") as file:
            yield from ijson.items(
                file,
                "item",
            )

    else:
        raise ValueError(
            f"Unsupported file type: {path}"
        )


def convert_vqa(record):
    return {
        "image": record["image"],

        "source": record["source"],

        "messages": [
            {
                "role": "system",
                "content": DEFAULT_SYSTEM,
            },
            {
                "role": "user",
                "content": record["question"],
            },
            {
                "role": "assistant",
                "content": record["answer"],
            },
        ],
    }


def convert_llava(record):
    role_map = {
        "human": "user",
        "gpt": "assistant",
        "user": "user",
        "assistant": "assistant",
        "system": "system",
    }

    messages = []

    for message in record["conversations"]:
        role = role_map[message["from"]]

        content = message["value"]

        if not isinstance(content, str):
            raise ValueError(
                "Invalid conversation content."
            )

        content = content.replace(
            "<image>",
            "",
        ).strip()

        messages.append({
            "role": role,
            "content": content,
        })

    if (
        messages
        and messages[0]["role"] != "system"
    ):
        messages.insert(
            0,
            {
                "role": "system",
                "content": DEFAULT_SYSTEM,
            },
        )

    return {
        "image": record.get("image"),
        "messages": messages,
        "source": "llava",
    }


def convert_messages(record):
    return {
        "image": record.get("image"),
        "messages": record["messages"],
        "source": record.get(
            "source",
            "instruction",
        ),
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
        "--format",
        choices=[
            "vqa",
            "llava",
            "messages",
        ],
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
        "--exclude-ids",
        type=Path,
    )

    args = parser.parse_args()

    tokenizer = VLMTokenizer.load(
        args.tokenizer_dir
    )

    template = ChatTemplate(tokenizer)

    excluded = set()

    if args.exclude_ids is not None:
        data = json.loads(
            args.exclude_ids.read_text(
                encoding="utf-8"
            )
        )

        if isinstance(data, dict):
            data = data["image_ids"]

        excluded = {
            str(int(value))
            for value in data
        }

    converters = {
        "vqa": convert_vqa,
        "llava": convert_llava,
        "messages": convert_messages,
    }

    converter = converters[args.format]

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = args.output.with_suffix(
        ".jsonl.tmp"
    )

    stats = Counter()

    with open(
        temporary,
        "w",
        encoding="utf-8",
    ) as output:
        for record in read_records(
            args.input
        ):
            try:
                example = converter(record)

                image = example.get("image")

                if image is not None:
                    if not isinstance(image, str):
                        raise ValueError(
                            "Expected one image."
                        )

                    image_path = Path(image)

                    if (
                        image_path.is_absolute()
                        or ".." in image_path.parts
                    ):
                        raise ValueError(
                            "Invalid image path."
                        )

                    image_stem = (
                        image_path.stem.split("_")[-1]
                    )

                    if excluded:
                        if not image_stem.isdigit():
                            stats["unmapped_image"] += 1
                            continue

                        if str(
                            int(image_stem)
                        ) in excluded:
                            stats["excluded"] += 1
                            continue

                encoded = template.encode_training(
                    example["messages"],
                    max_length=args.max_length,
                )

                example["num_tokens"] = len(
                    encoded["input_ids"]
                )

                example["supervised_tokens"] = sum(
                    token != -100
                    for token in encoded["targets"]
                )

                output.write(
                    json.dumps(
                        example,
                        ensure_ascii=False,
                    )
                    + "\n"
                )

                stats["accepted"] += 1

                if image is None:
                    stats["text_only"] += 1

                else:
                    stats["multimodal"] += 1

                if len(example["messages"]) >= 4:
                    stats["multi_turn"] += 1

            except (
                KeyError,
                TypeError,
                ValueError,
            ):
                stats["invalid_or_too_long"] += 1

    if stats["accepted"] == 0:
        raise RuntimeError(
            "No valid training examples."
        )

    temporary.replace(args.output)

    print("=" * 60)

    for name, count in stats.items():
        print(f"{name:<25} {count:,}")

    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()