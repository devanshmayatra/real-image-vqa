import json
import zipfile

from collections import Counter
from pathlib import Path


def load_ids(path):
    data = json.loads(
        path.read_text(encoding="utf-8")
    )

    if isinstance(data, dict):
        data = data["image_ids"]

    return {int(value) for value in data}


def archive_ids(path):
    if not path.is_file():
        return set()

    with zipfile.ZipFile(path) as archive:
        return {
            int(Path(name).stem)
            for name in archive.namelist()
            if name.lower().endswith(".jpg")
            and Path(name).stem.isdigit()
        }


def directory_ids(path):
    if not path.is_dir():
        return set()

    return {
        int(file.stem)
        for file in path.glob("*.jpg")
        if file.stem.isdigit()
    }


def main():
    coco = Path("data/coco")

    benchmark = Path(
        "data/manifests/vqav2_benchmark.jsonl"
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

    train_archive = archive_ids(
        coco / "train2017.zip"
    )

    val_archive = archive_ids(
        coco / "val2017.zip"
    )

    train_extracted = directory_ids(
        coco / "train2017"
    )

    val_extracted = directory_ids(
        coco / "val2017"
    )

    available = (
        train_archive
        | val_archive
        | train_extracted
        | val_extracted
    )

    benchmark_ids = set()
    question_ids = set()

    answer_types = Counter()

    questions = 0
    covered_questions = 0

    with benchmark.open(
        encoding="utf-8"
    ) as file:
        for line in file:
            if not line.strip():
                continue

            record = json.loads(line)

            image_id = int(record["image_id"])
            question_id = int(record["question_id"])

            if question_id in question_ids:
                raise RuntimeError(
                    f"Duplicate question: {question_id}"
                )

            question_ids.add(question_id)

            benchmark_ids.add(image_id)

            answer_types[
                record.get("answer_type", "unknown")
            ] += 1

            questions += 1

            if image_id in available:
                covered_questions += 1

    missing = benchmark_ids - available

    print("=" * 60)
    print("VQAv2 benchmark availability")
    print("=" * 60)

    print(f"Questions: {questions:,}")
    print(f"Unique images: {len(benchmark_ids):,}")

    print()
    print("Answer distribution")

    for name, count in answer_types.items():
        print(f"  {name}: {count:,}")

    print()
    print("COCO storage")

    print(
        f"Train archive: {len(train_archive):,}"
    )

    print(
        f"Val archive: {len(val_archive):,}"
    )

    print(
        f"Train extracted: {len(train_extracted):,}"
    )

    print(
        f"Val extracted: {len(val_extracted):,}"
    )

    print()
    print("Benchmark coverage")

    print(
        f"Available images: "
        f"{len(benchmark_ids & available):,}"
    )

    print(f"Missing images: {len(missing):,}")

    print(
        f"Covered questions: "
        f"{covered_questions:,}/{questions:,}"
    )

    print(
        f"Question coverage: "
        f"{covered_questions / questions:.2%}"
    )

    print()
    print("Data leakage checks")

    print(
        f"Train overlap: "
        f"{len(train_ids & benchmark_ids):,}"
    )

    print(
        f"Development overlap: "
        f"{len(dev_ids & benchmark_ids):,}"
    )

    if benchmark_ids != holdout_ids:
        raise RuntimeError(
            "Benchmark and holdout IDs differ."
        )

    if benchmark_ids & (train_ids | dev_ids):
        raise RuntimeError(
            "Benchmark contamination detected."
        )

    print("Image split integrity passed.")

    output = Path(
        "splits/vqav2_missing_ids.json"
    )

    output.write_text(
        json.dumps(
            {"image_ids": sorted(missing)},
            indent=2,
        )
    )

    print(f"Missing IDs saved to {output}")

    if missing:
        print("Benchmark image coverage incomplete.")
    else:
        print("All benchmark image IDs available.")


if __name__ == "__main__":
    main()
