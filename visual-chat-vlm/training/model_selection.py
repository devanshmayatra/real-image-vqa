import json
import math

from pathlib import Path


def alignment_score(metrics):
    required = (
        "matched_loss",
        "matching_accuracy",
        "image_gain",
        "visual_improvement",
    )

    for key in required:
        if not math.isfinite(metrics[key]):
            raise ValueError(
                f"Invalid selection metric: {key}"
            )

    # Cap gain contributions so degrading
    # mismatched predictions cannot dominate.
    image_gain = max(
        -0.5,
        min(metrics["image_gain"], 0.5),
    )

    visual_gain = max(
        -0.5,
        min(metrics["visual_improvement"], 0.5),
    )

    score = (
        -metrics["matched_loss"]
        + 0.5 * metrics["matching_accuracy"]
        + 0.25 * image_gain
        + 0.25 * visual_gain
    )

    return score


def compare_alignment_runs(run_dirs):
    results = []

    for directory in run_dirs:
        directory = Path(directory)

        metrics_path = (
            directory / "best_metrics.json"
        )

        checkpoint_path = (
            directory / "best.pt"
        )

        status_path = (
            directory / "status.json"
        )

        if not (
            metrics_path.is_file()
            and checkpoint_path.is_file()
            and status_path.is_file()
        ):
            continue

        status = json.loads(
            status_path.read_text(
                encoding="utf-8"
            )
        )

        if status["status"] != "complete":
            continue

        metrics = json.loads(
            metrics_path.read_text(
                encoding="utf-8"
            )
        )

        score = alignment_score(metrics)

        results.append({
            "run": directory.name,

            "checkpoint": str(
                checkpoint_path.resolve()
            ),

            "score": score,

            "matched_loss": metrics[
                "matched_loss"
            ],

            "image_gain": metrics[
                "image_gain"
            ],

            "matching_accuracy": metrics[
                "matching_accuracy"
            ],

            "visual_improvement": metrics[
                "visual_improvement"
            ],
        })

    if not results:
        raise RuntimeError(
            "No completed alignment runs found."
        )

    results.sort(
        key=lambda item: item["score"],
        reverse=True,
    )

    return results