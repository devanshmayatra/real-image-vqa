import argparse
import json

from pathlib import Path

from training.model_selection import (
    compare_alignment_runs,
)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--runs",
        type=Path,
        nargs="+",
        required=True,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "reports/alignment_selection.json"
        ),
    )

    args = parser.parse_args()

    results = compare_alignment_runs(
        args.runs
    )

    print("=" * 95)

    print(
        f"{'Run':<25}"
        f"{'Loss':>12}"
        f"{'Gain':>12}"
        f"{'Match':>12}"
        f"{'Score':>12}"
    )

    print("-" * 95)

    for result in results:
        print(
            f"{result['run']:<25}"
            f"{result['matched_loss']:>12.4f}"
            f"{result['image_gain']:>12.4f}"
            f"{result['matching_accuracy']:>12.2%}"
            f"{result['score']:>12.4f}"
        )

    best = results[0]

    print("=" * 95)

    print(
        f"Selected run: {best['run']}"
    )

    print(
        f"Checkpoint: {best['checkpoint']}"
    )

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = args.output.with_suffix(
        ".json.tmp"
    )

    temporary.write_text(
        json.dumps(
            {
                "selected": best,
                "experiments": results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    temporary.replace(args.output)


if __name__ == "__main__":
    main()