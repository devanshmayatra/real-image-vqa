import argparse
import os
from pathlib import Path

from tokenizer.bpe import VLMTokenizer

from datasets.text_source import (
    find_parquet_files,
    iter_tokenizer_batches,
)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data-dir",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/tokenizer"),
    )

    parser.add_argument(
        "--vocab-size",
        type=int,
        default=32768,
    )

    parser.add_argument(
        "--max-bytes",
        type=int,
        default=500_000_000,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--threads",
        type=int,
        default=8,
    )

    args = parser.parse_args()

    os.environ["RAYON_NUM_THREADS"] = str(
        args.threads
    )

    files = find_parquet_files(
        args.data_dir,
        seed=args.seed,
    )

    print(f"Parquet files: {len(files):,}")

    print(
        f"Target vocabulary: "
        f"{args.vocab_size:,}"
    )

    print(
        f"Tokenizer training budget: "
        f"{args.max_bytes:,} bytes"
    )

    iterator = iter_tokenizer_batches(
        files,
        max_bytes=args.max_bytes,
    )

    tokenizer = VLMTokenizer.train(
        iterator=iterator,
        vocab_size=args.vocab_size,
    )

    tokenizer.save(args.output_dir)

    print(
        f"Vocabulary size: "
        f"{tokenizer.vocab_size:,}"
    )

    print(f"Saved to {args.output_dir}")

    for token, token_id in tokenizer.special_ids.items():
        print(f"{token:<20} {token_id}")


if __name__ == "__main__":
    main()