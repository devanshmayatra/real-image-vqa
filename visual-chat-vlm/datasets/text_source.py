import hashlib
import random

from pathlib import Path

import pyarrow.parquet as pq


def clean_document(text):
    if not isinstance(text, str):
        return None

    text = text.replace("\x00", "")

    text = text.replace(
        "\r\n", "\n"
    ).replace(
        "\r", "\n"
    )

    text = text.strip()

    if len(text) < 100:
        return None

    if len(text) > 200000:
        return None

    return text


def document_hash(text):
    return hashlib.blake2b(
        text.encode("utf-8"),
        digest_size=8,
    ).digest()


def document_split(
    text,
    validation_fraction=0.001,
):
    if not 0 < validation_fraction < 1:
        raise ValueError(
            "Invalid validation fraction."
        )

    digest = document_hash(text)

    value = int.from_bytes(
        digest,
        byteorder="little",
    )

    threshold = int(
        validation_fraction * (1 << 64)
    )

    if value < threshold:
        return "val"

    return "train"


def find_parquet_files(
    data_dir,
    seed=42,
):
    data_dir = Path(data_dir)

    files = sorted(
        data_dir.rglob("*.parquet")
    )

    if not files:
        raise FileNotFoundError(
            f"No Parquet files found in {data_dir}"
        )

    rng = random.Random(seed)
    rng.shuffle(files)

    return files


def iter_documents(
    files,
    batch_size=512,
    text_column="text",
):
    for path in files:
        parquet = pq.ParquetFile(path)

        if text_column not in parquet.schema_arrow.names:
            raise ValueError(
                f"Missing {text_column} in {path}"
            )

        for batch in parquet.iter_batches(
            batch_size=batch_size,
            columns=[text_column],
            use_threads=True,
        ):
            texts = batch.column(0).to_pylist()

            for text in texts:
                text = clean_document(text)

                if text is not None:
                    yield text


def iter_tokenizer_batches(
    files,
    max_bytes=500_000_000,
    batch_size=512,
    validation_fraction=0.001,
):
    consumed_bytes = 0

    batch = []

    for text in iter_documents(files):
        if document_split(
            text,
            validation_fraction,
        ) != "train":
            continue

        batch.append(text)

        consumed_bytes += len(
            text.encode("utf-8")
        )

        if len(batch) >= batch_size:
            yield batch
            batch = []

        if consumed_bytes >= max_bytes:
            break

    if batch:
        yield batch