import argparse
import json

from pathlib import Path


def export_predictions(
    predictions,
    benchmark_path,
    output_path,
):
    benchmark_path = Path(benchmark_path)
    output_path = Path(output_path)

    expected_ids = set()

    with benchmark_path.open(
        encoding="utf-8"
    ) as file:
        for line in file:
            if not line.strip():
                continue

            row = json.loads(line)

            question_id = int(
                row["question_id"]
            )

            if question_id in expected_ids:
                raise RuntimeError(
                    f"Duplicate benchmark ID: {question_id}"
                )

            expected_ids.add(question_id)

    if not expected_ids:
        raise RuntimeError("Empty benchmark.")

    results = {}

    empty_answers = 0

    for prediction in predictions:
        question_id = int(
            prediction["question_id"]
        )

        if question_id in results:
            raise RuntimeError(
                f"Duplicate prediction: {question_id}"
            )

        answer = prediction["answer"]

        if not isinstance(answer, str):
            raise TypeError(
                f"Invalid answer for {question_id}"
            )

        answer = answer.strip()

        if not answer:
            empty_answers += 1

        results[question_id] = answer

    received_ids = set(results)

    missing = expected_ids - received_ids
    unexpected = received_ids - expected_ids

    print("=" * 60)
    print("VQAv2 prediction validation")
    print("=" * 60)

    print(f"Expected questions: {len(expected_ids):,}")
    print(f"Generated answers: {len(received_ids):,}")
    print(f"Missing predictions: {len(missing):,}")
    print(f"Unexpected predictions: {len(unexpected):,}")
    print(f"Empty answers: {empty_answers:,}")

    if missing or unexpected:
        raise RuntimeError(
            "Prediction IDs do not match benchmark."
        )

    official_results = [
        {
            "question_id": question_id,
            "answer": results[question_id],
        }
        for question_id in sorted(results)
    ]

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = output_path.with_suffix(
        ".json.tmp"
    )

    temporary.write_text(
        json.dumps(
            official_results,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    temporary.replace(output_path)

    print(f"Saved: {output_path}")

    return {
        "questions": len(expected_ids),
        "predictions": len(received_ids),
        "empty_answers": empty_answers,
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--predictions",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--benchmark",
        type=Path,
        default=Path(
            "data/manifests/vqav2_benchmark.jsonl"
        ),
    )

    parser.add_argument(
        "--output",
        type=Path,
        required=True,
    )

    args = parser.parse_args()

    predictions = json.loads(
        args.predictions.read_text()
    )

    if isinstance(predictions, dict):
        predictions = predictions["predictions"]

    export_predictions(
        predictions,
        args.benchmark,
        args.output,
    )


if __name__ == "__main__":
    main()
