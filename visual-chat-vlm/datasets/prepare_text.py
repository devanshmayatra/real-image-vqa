import argparse
import hashlib
import json
import os

from pathlib import Path

import numpy as np

from tokenizer.bpe import VLMTokenizer

from datasets.text_source import (
    find_parquet_files,
    iter_documents,
    document_split,
)


class TokenShardWriter:
    def __init__(
        self,
        output_dir,
        split,
        shard_size=100_000_000,
    ):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.split = split
        self.shard_size = shard_size

        self.buffer = np.empty(
            shard_size,
            dtype="<u2",
        )

        self.position = 0
        self.total_tokens = 0
        self.shard_index = 0

        self.shards = []

    def write(self, ids):
        if not ids:
            return

        values = np.asarray(
            ids,
            dtype="<u2",
        )

        offset = 0

        while offset < len(values):
            remaining = (
                self.shard_size - self.position
            )

            length = min(
                remaining,
                len(values) - offset,
            )

            self.buffer[
                self.position:self.position + length
            ] = values[
                offset:offset + length
            ]

            self.position += length
            self.total_tokens += length
            offset += length

            if self.position == self.shard_size:
                self.flush()

    def flush(self):
        if self.position == 0:
            return

        filename = (
            f"{self.split}_{self.shard_index:06d}.bin"
        )

        path = self.output_dir / filename

        temporary = path.with_suffix(".bin.tmp")

        values = self.buffer[:self.position]

        if path.exists():
            raise FileExistsError(
                f"Shard already exists: {path}"
            )

        with open(temporary, "wb") as file:
            values.tofile(file)
            file.flush()
            os.fsync(file.fileno())

        temporary.replace(path)

        checksum = hashlib.sha256(
            memoryview(values)
        ).hexdigest()

        self.shards.append({
            "file": filename,
            "tokens": self.position,
            "bytes": self.position * 2,
            "sha256": checksum,
        })

        print(
            f"Saved {filename} | "
            f"{self.position:,} tokens | "
            f"Total {self.total_tokens:,}",
            flush=True,
        )

        self.shard_index += 1
        self.position = 0

    def close(self):
        self.flush()

        return {
            "split": self.split,
            "dtype": "<u2",
            "total_tokens": self.total_tokens,
            "shards": self.shards,
        }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data-dir",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--tokenizer-dir",
        type=Path,
        default=Path("artifacts/tokenizer"),
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--target-tokens",
        type=int,
        default=17_618_135_040,
    )

    parser.add_argument(
        "--val-tokens",
        type=int,
        default=5_000_000,
    )

    parser.add_argument(
        "--shard-size",
        type=int,
        default=100_000_000,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=512,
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

    if args.target_tokens <= 0:
        parser.error("Target tokens must be positive.")

    if args.val_tokens <= 0:
        parser.error("Validation tokens must be positive.")

    if args.shard_size <= 0:
        parser.error("Shard size must be positive.")

    tokenizer = VLMTokenizer.load(
        args.tokenizer_dir
    )

    if tokenizer.vocab_size > 65536:
        raise ValueError(
            "Vocabulary exceeds uint16 capacity."
        )

    files = find_parquet_files(
        args.data_dir,
        seed=args.seed,
    )

    train_writer = TokenShardWriter(
        args.output_dir,
        "train",
        args.shard_size,
    )

    val_writer = TokenShardWriter(
        args.output_dir,
        "val",
        min(args.shard_size, args.val_tokens),
    )

    writers = {
        "train": train_writer,
        "val": val_writer,
    }

    limits = {
        "train": args.target_tokens,
        "val": args.val_tokens,
    }

    documents = {
        "train": 0,
        "val": 0,
    }

    pending_texts = []
    pending_splits = []

    def process_batch():
        if not pending_texts:
            return

        token_batches = tokenizer.encode_batch(
            pending_texts,
            add_bos=True,
            add_eos=True,
        )

        for split, ids in zip(
            pending_splits,
            token_batches,
        ):
            writer = writers[split]

            remaining = (
                limits[split] - writer.total_tokens
            )

            if remaining <= 0:
                continue

            if len(ids) > remaining:
                ids = ids[:remaining]

                if ids:
                    ids[-1] = tokenizer.eos_id

            writer.write(ids)

            documents[split] += 1

        pending_texts.clear()
        pending_splits.clear()

    print(
        f"Training token target: "
        f"{args.target_tokens:,}"
    )

    print(
        f"Validation token target: "
        f"{args.val_tokens:,}"
    )

    for text in iter_documents(files):
        split = document_split(text)

        if (
            writers[split].total_tokens
            >= limits[split]
        ):
            continue

        pending_texts.append(text)
        pending_splits.append(split)

        if len(pending_texts) >= args.batch_size:
            process_batch()

            if (
                train_writer.total_tokens
                >= args.target_tokens
                and val_writer.total_tokens
                >= args.val_tokens
            ):
                break

    process_batch()

    train_manifest = train_writer.close()
    val_manifest = val_writer.close()

    tokenizer_path = (
        args.tokenizer_dir / "tokenizer.json"
    )

    tokenizer_hash = hashlib.sha256(
        tokenizer_path.read_bytes()
    ).hexdigest()

    manifest = {
        "vocab_size": tokenizer.vocab_size,
        "tokenizer_sha256": tokenizer_hash,
        "seed": args.seed,
        "documents": documents,
        "train": train_manifest,
        "val": val_manifest,
        "source_files": [
            str(path.relative_to(args.data_dir))
            for path in files
        ],
    }

    manifest_path = (
        args.output_dir / "manifest.json"
    )

    temporary = manifest_path.with_suffix(
        ".json.tmp"
    )

    temporary.write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    temporary.replace(manifest_path)

    print("=" * 60)

    print(
        f"Train tokens: "
        f"{train_writer.total_tokens:,}"
    )

    print(
        f"Validation tokens: "
        f"{val_writer.total_tokens:,}"
    )

    print(f"Manifest: {manifest_path}")

    if (
        train_writer.total_tokens < args.target_tokens
        or val_writer.total_tokens < args.val_tokens
    ):
        raise RuntimeError(
            "Source data exhausted before reaching "
            "the requested token budget."
        )


if __name__ == "__main__":
    main()