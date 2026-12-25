from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class PipelineConfig:
    project_name: str = "visual-chat-vlm"

    model_size: str = "1b"

    account: str = "data602-class"

    partition: str = "gpu"

    gpu_type: str = "h100"

    gpu_count: int = 4

    su_per_gpu_hour: int = 144

    # Maximum GPU charges for this pipeline.
    budget_su: int = 38000

    # Preserve some budget for recovery.
    recovery_reserve_su: int = 3000

    # Independent protection for the shared account.
    minimum_shared_balance_su: int = 8000

    poll_seconds: int = 30

    checkpoint_timeout_seconds: int = 3600

    maximum_retries: int = 2

    resume_hours: int = 2

    seed: int = 42

    @property
    def hourly_cost(self):
        return (
            self.gpu_count
            * self.su_per_gpu_hour
        )

    @property
    def maximum_gpu_hours(self):
        return (
            self.budget_su
            / self.hourly_cost
        )


@dataclass(frozen=True)
class PipelineStage:
    name: str

    worker: str

    hours: int

    task: Optional[str] = None

    train_manifest: Optional[str] = None

    val_manifest: Optional[str] = None

    previous_stage: Optional[str] = None


PIPELINE = PipelineConfig()


STAGES = (
    PipelineStage(
        name="language",
        worker="train_language.sbatch",
        hours=34,
    ),

    PipelineStage(
        name="vision",
        worker="train_vision.sbatch",
        hours=6,
    ),

    PipelineStage(
        name="alignment",
        worker="train_alignment.sbatch",
        hours=2,
        task="alignment",
    ),

    PipelineStage(
        name="frozen_vision",
        worker="train_alignment.sbatch",
        hours=1,
        task="frozen_vision",
        previous_stage="alignment",
    ),

    PipelineStage(
        name="partial",
        worker="train_alignment.sbatch",
        hours=1,
        task="partial",
        previous_stage="frozen_vision",
    ),

    PipelineStage(
        name="joint",
        worker="train_alignment.sbatch",
        hours=2,
        task="joint",
        previous_stage="partial",
    ),

    PipelineStage(
        name="text_sft",
        worker="train_instruction.sbatch",
        hours=2,
        task="text_sft",
        train_manifest="text_sft_train.jsonl",
        val_manifest="text_sft_dev.jsonl",
        previous_stage="joint",
    ),

    PipelineStage(
        name="vqa",
        worker="train_instruction.sbatch",
        hours=3,
        task="vqa",
        train_manifest="vqav2_train.jsonl",
        val_manifest="vqav2_dev.jsonl",
        previous_stage="text_sft",
    ),

    PipelineStage(
        name="multimodal_sft",
        worker="train_instruction.sbatch",
        hours=2,
        task="sft",
        train_manifest="multimodal_sft_train.jsonl",
        val_manifest="multimodal_sft_dev.jsonl",
        previous_stage="vqa",
    ),

    PipelineStage(
        name="reasoning",
        worker="train_instruction.sbatch",
        hours=2,
        task="reasoning",
        train_manifest="reasoning_train.jsonl",
        val_manifest="reasoning_dev.jsonl",
        previous_stage="multimodal_sft",
    ),

    PipelineStage(
        name="dpo",
        worker="train_dpo.sbatch",
        hours=1,
        previous_stage="reasoning",
    ),

    PipelineStage(
        name="benchmark",
        worker="run_benchmark.sbatch",
        hours=3,
        previous_stage="dpo",
    ),
)


def validate_plan():
    names = set()

    for stage in STAGES:
        if stage.name in names:
            raise ValueError(
                f"Duplicate stage: {stage.name}"
            )

        if stage.hours <= 0:
            raise ValueError(
                f"Invalid time for {stage.name}"
            )

        if (
            stage.previous_stage is not None
            and stage.previous_stage not in names
        ):
            raise ValueError(
                f"Missing dependency: "
                f"{stage.previous_stage}"
            )

        names.add(stage.name)

    total_hours = sum(
        stage.hours for stage in STAGES
    )

    planned_cost = (
        total_hours * PIPELINE.hourly_cost
    )

    if (
        planned_cost
        + PIPELINE.recovery_reserve_su
        > PIPELINE.budget_su
    ):
        raise RuntimeError(
            "Training plan exceeds reserved budget."
        )

    return total_hours, planned_cost


def print_plan():
    total_hours, planned_cost = validate_plan()

    print("=" * 70)
    print("VISUAL CHAT VLM")
    print("AUTOMATED TRAINING PLAN")
    print("=" * 70)

    print(f"Model size: {PIPELINE.model_size}")

    print(
        f"GPU allocation: "
        f"{PIPELINE.gpu_count} x "
        f"{PIPELINE.gpu_type.upper()}"
    )

    print(
        f"Hourly GPU charge: "
        f"{PIPELINE.hourly_cost:,} SU"
    )

    print(
        f"Pipeline budget: "
        f"{PIPELINE.budget_su:,} SU"
    )

    print()

    print(
        f"{'Stage':<25}"
        f"{'Hours':>10}"
        f"{'GPU SU':>15}"
    )

    print("-" * 50)

    for stage in STAGES:
        cost = stage.hours * PIPELINE.hourly_cost

        print(
            f"{stage.name:<25}"
            f"{stage.hours:>10}"
            f"{cost:>15,}"
        )

    print("-" * 50)

    print(
        f"{'Total':<25}"
        f"{total_hours:>10}"
        f"{planned_cost:>15,}"
    )

    print()

    print(
        f"Remaining buffer: "
        f"{PIPELINE.budget_su - planned_cost:,} SU"
    )

    print(
        f"Maximum GPU hours: "
        f"{PIPELINE.maximum_gpu_hours:.2f}"
    )

    print("=" * 70)
    print("Training plan validated.")
    print("No jobs submitted.")


if __name__ == "__main__":
    print_plan()
