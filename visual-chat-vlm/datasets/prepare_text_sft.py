import argparse
import hashlib
import json
import random

from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

from tokenizer.bpe import VLMTokenizer


def normalize(messages):
    if not isinstance(messages, list):
        return None

    if len(messages) < 2:
        return None

    output = []

    for message in messages:
        role = message.get("role")
        content = message.get("content")

        if role not in {
            "system",
            "user",
            "assistant",
        }:
            return None

        if not isinstance(content, str):
            return None

        content = content.strip()

        if not content:
            return None

        output.append({
            "role": role,
            "content": content,
        })

    start = int(output[0]["role"] == "system")

    for index, message in enumerate(output[start:]):
        expected = (
            "user" if index % 2 == 0
            else "assistant"
        )

        if message["role"] != expected:
            return None

    if output[-1]["role"] != "assistant":
        return None

    return output


def sequence_length(messages, tokenizer):
    length = 1

    for message in messages:
        length += 2

        length += len(
            tokenizer.encode(
                message["content"]
            )
        )

    return length - 1


def write_manifest(path, records):
    temporary = path.with_suffix(".jsonl.tmp")

    with temporary.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                ) + "\n"
            )

    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input-dir",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--tokenizer-dir",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--train-size",
        type=int,
        default=100000,
    )

    parser.add_argument(
        "--dev-size",
        type=int,
        default=2000,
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

    rng = random.Random(args.seed)

    tokenizer = VLMTokenizer.load(
        args.tokenizer_dir
    )

    source_manifest = json.loads(
        (args.input_dir / "manifest.json").read_text()
    )

    files = [
        args.input_dir / item["filename"]
        for item in source_manifest["files"]
    ]

    rng.shuffle(files)

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    required = args.train_size + args.dev_size

    records = []
    seen = set()

    stats = Counter()

    print(f"Vocabulary: {tokenizer.vocab_size}")
    print(f"Target examples: {required:,}")
    print(f"Maximum length: {args.max_length}")

    for path in files:
        print(f"Reading {path.name}", flush=True)

        parquet = pq.ParquetFile(path)

        for batch in parquet.iter_batches(
            batch_size=1024,
            columns=["messages", "source"],
        ):
            for row in batch.to_pylist():
                stats["processed"] += 1

                messages = normalize(
                    row["messages"]
                )

                if messages is None:
                    stats["invalid"] += 1
                    continue

                serialized = json.dumps(
                    messages,
                    ensure_ascii=False,
                    sort_keys=True,
                )

                fingerprint = hashlib.sha256(
                    serialized.encode("utf-8")
                ).digest()

                if fingerprint in seen:
                    stats["duplicate"] += 1
                    continue

                seen.add(fingerprint)

                length = sequence_length(
                    messages,
                    tokenizer,
                )

                if length > args.max_length:
                    stats["too_long"] += 1
                    continue

                record = {
                    "messages": messages,
                    "source": row["source"],
                }

                stats["eligible"] += 1

                # Reservoir sampling across eligible examples.
                if len(records) < required:
                    records.append(record)

                else:
                    index = rng.randrange(
                        stats["eligible"]
                    )

                    if index < required:
                        records[index] = record

            if stats["processed"] % 10240 == 0:
                print(
                    f"Processed: {stats['processed']:,} | "
                    f"Eligible: {stats['eligible']:,}",
                    flush=True,
                )

    if len(records) < required:
        raise RuntimeError(
            f"Only {len(records):,} usable records found."
        )

    rng.shuffle(records)

    dev = records[:args.dev_size]
    train = records[args.dev_size:]

    write_manifest(
        args.output_dir / "text_sft_train.jsonl",
        train,
    )

    write_manifest(
        args.output_dir / "text_sft_dev.jsonl",
        dev,
    )

    sources = Counter(
        record["source"]
        for record in train
    )

    print("=" * 60)
    print("Text instruction preparation completed")
    print("=" * 60)

    print(f"Training: {len(train):,}")
    print(f"Development: {len(dev):,}")
    print(f"Statistics: {dict(stats)}")

    print("Training sources:")

    for source, count in sources.most_common():
        print(f"  {source}: {count:,}")


if __name__ == "__main__":
    main()
