import argparse
import hashlib
import json
import math
import time

from dataclasses import replace, asdict
from itertools import islice
from pathlib import Path

import torch

from configs.model import get_model_config
from configs.sft import SFT_CONFIG
from configs.vqa import VQA_CONFIG

from models.vlm import VisualChatVLM

from tokenizer.bpe import VLMTokenizer

from datasets.instruction_loaders import (
    build_instruction_loaders,
)

from training.distributed import (
    setup_distributed,
    cleanup_distributed,
    wrap_model,
    unwrap_model,
    set_rank_seed,
    synchronize,
    gpu_memory_stats,
)

from training.optimizer import (
    build_optimizer,
    print_optimizer_summary,
)

from training.scheduler import (
    WarmupCosineScheduler,
)

from training.engine import (
    train_update,
    evaluate_loss,
)

from training.runtime import RuntimeController

from training.checkpoint import (
    save_training_checkpoint,
    save_model_weights,
    load_training_checkpoint,
)

from training.transfer import load_weights

from evaluation.generate_vqa import (
    evaluate_vqa_generation,
)


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--task",
        choices=[
            "vqa",
            "sft",
            "text_sft",
            "reasoning",
        ],
        required=True,
    )

    parser.add_argument(
        "--model-size",
        choices=["300m", "600m", "1b"],
        default="1b",
    )

    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--tokenizer-dir",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--train-manifest",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--val-manifest",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--train-images",
        type=Path,
    )

    parser.add_argument(
        "--val-images",
        type=Path,
    )

    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--epochs",
        type=int,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
    )

    parser.add_argument(
        "--accumulation-steps",
        type=int,
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--lr",
        type=float,
    )

    parser.add_argument(
        "--image-size",
        type=int,
    )

    parser.add_argument(
        "--max-hours",
        type=float,
    )

    parser.add_argument(
        "--deadline-unix",
        type=float,
    )

    parser.add_argument(
        "--checkpoint-minutes",
        type=float,
        default=30,
    )

    parser.add_argument(
        "--log-every",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--eval-every",
        type=int,
        default=500,
    )

    parser.add_argument(
        "--eval-batches",
        type=int,
        default=100,
    )

    parser.add_argument(
        "--max-eval-questions",
        type=int,
        default=1024,
    )

    parser.add_argument(
        "--freeze-vision",
        action="store_true",
    )

    parser.add_argument(
        "--disable-cudnn",
        action="store_true",
    )

    parser.add_argument(
        "--disable-fused",
        action="store_true",
    )

    args = parser.parse_args()

    if args.task != "text_sft":
        if (
            args.train_images is None
            or args.val_images is None
        ):
            parser.error(
                "Visual tasks require image directories."
            )

    for name in (
        "epochs",
        "batch_size",
        "accumulation_steps",
        "eval_every",
        "log_every",
        "eval_batches",
        "max_eval_questions",
    ):
        value = getattr(args, name)

        if value is not None and value <= 0:
            parser.error(
                f"{name} must be positive."
            )

    if args.workers < 0:
        parser.error("Invalid worker count.")

    if args.lr is not None and args.lr <= 0:
        parser.error("Invalid learning rate.")

    if (
        args.image_size is not None
        and (
            args.image_size <= 0
            or args.image_size % 16 != 0
        )
    ):
        parser.error(
            "Image size must be divisible by 16."
        )

    return args


def save_json(path, data):
    temporary = path.with_suffix(".json.tmp")

    temporary.write_text(
        json.dumps(data, indent=2),
        encoding="utf-8",
    )

    temporary.replace(path)


def append_metrics(path, data):
    with open(
        path,
        "a",
        encoding="utf-8",
    ) as file:
        file.write(
            json.dumps(data) + "\n"
        )


def file_hash(path):
    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def build_config(args):
    base = (
        VQA_CONFIG
        if args.task == "vqa"
        else SFT_CONFIG
    )

    default_lr = (
        5e-6
        if args.task == "reasoning"
        else base.language_lr
    )

    return replace(
        base,

        epochs=(
            args.epochs
            if args.epochs is not None
            else base.epochs
        ),

        batch_size=(
            args.batch_size
            if args.batch_size is not None
            else base.batch_size
        ),

        accumulation_steps=(
            args.accumulation_steps
            if args.accumulation_steps is not None
            else base.accumulation_steps
        ),

        language_lr=(
            args.lr
            if args.lr is not None
            else default_lr
        ),

        num_workers=args.workers,

        image_size=(
            args.image_size
            if args.image_size is not None
            else base.image_size
        ),
    )


def initialize_model(
    args,
    config,
    model_config,
    device,
    resuming,
):
    model = VisualChatVLM(model_config)

    if not resuming:
        checkpoint = load_weights(
            args.checkpoint
        )

        if (
            checkpoint["model_config"]
            != model_config.to_dict()
        ):
            raise RuntimeError(
                "Checkpoint architecture mismatch."
            )

        model.load_state_dict(
            checkpoint["model_state_dict"],
            strict=True,
        )

        del checkpoint

    if args.task == "text_sft":
        model.set_training_stage(
            "language"
        )

    elif args.freeze_vision:
        model.set_training_stage(
            "sft"
        )

    else:
        model.set_training_stage(
            "partial",
            unfreeze_vision_layers=(
                config.unfreeze_vision_layers
            ),
        )

    return model.to(device)


def main():
    args = parse_args()

    config = build_config(args)

    model_config = get_model_config(
        args.model_size
    )

    distributed = setup_distributed(
        seed=config.seed,
        disable_cudnn=args.disable_cudnn,
    )

    rank = distributed["rank"]
    local_rank = distributed["local_rank"]
    world_size = distributed["world_size"]

    device = distributed["device"]
    is_main = distributed["is_main"]

    try:
        if world_size != 4:
            raise RuntimeError(
                "Expected four distributed workers."
            )

        runtime = RuntimeController(
            device=device,
            max_hours=args.max_hours,
            deadline_unix=args.deadline_unix,
            checkpoint_minutes=(
                args.checkpoint_minutes
            ),
        )

        if is_main:
            args.run_dir.mkdir(
                parents=True,
                exist_ok=True,
            )

        synchronize()

        last_path = args.run_dir / "last.pt"
        best_path = args.run_dir / "best.pt"
        final_path = args.run_dir / "final.pt"

        metrics_path = (
            args.run_dir / "metrics.jsonl"
        )

        status_path = (
            args.run_dir / "status.json"
        )

        tokenizer = VLMTokenizer.load(
            args.tokenizer_dir
        )

        if (
            tokenizer.vocab_size
            != model_config.vocab_size
        ):
            raise RuntimeError(
                "Tokenizer vocabulary mismatch."
            )

        (
            train_loader,
            val_loader,
            train_sampler,
        ) = build_instruction_loaders(
            task=args.task,

            train_manifest=args.train_manifest,

            val_manifest=args.val_manifest,

            tokenizer=tokenizer,

            config=config,

            rank=rank,

            world_size=world_size,

            train_image_dir=args.train_images,

            val_image_dir=args.val_images,
        )

        steps_per_epoch = math.ceil(
            len(train_loader)
            / config.accumulation_steps
        )

        total_steps = (
            steps_per_epoch * config.epochs
        )

        model = initialize_model(
            args=args,
            config=config,
            model_config=model_config,
            device=device,
            resuming=last_path.exists(),
        )

        if is_main:
            print("=" * 70)

            print(f"Task: {args.task}")

            print(
                f"Training examples: "
                f"{len(train_loader.dataset):,}"
            )

            print(
                f"Validation examples: "
                f"{len(val_loader.dataset):,}"
            )

            print(
                f"Global batch: "
                f"{config.batch_size * world_size * config.accumulation_steps}"
            )

            print(
                f"Optimizer steps: "
                f"{total_steps:,}"
            )

            model.print_parameters()

        model = wrap_model(
            model,
            local_rank=local_rank,
        )

        set_rank_seed(
            config.seed,
            rank,
        )

        optimizer = build_optimizer(
            model=model,

            learning_rate=config.language_lr,

            weight_decay=config.weight_decay,

            component_lrs={
                "vision": config.vision_lr,
                "language": config.language_lr,
                "projector": config.projector_lr,
            },

            use_fused=not args.disable_fused,
        )

        scheduler = WarmupCosineScheduler(
            optimizer=optimizer,

            total_steps=total_steps,

            warmup_ratio=config.warmup_ratio,

            min_lr_ratio=config.min_lr_ratio,
        )

        if is_main:
            print_optimizer_summary(optimizer)

        signature = {
            "task": args.task,

            "model_size": args.model_size,

            "config": asdict(config),

            "freeze_vision": args.freeze_vision,

            "world_size": world_size,

            "tokenizer_hash": file_hash(
                args.tokenizer_dir
                / "tokenizer.json"
            ),

            "train_manifest_hash": file_hash(
                args.train_manifest
            ),

            "val_manifest_hash": file_hash(
                args.val_manifest
            ),

            "max_eval_questions": (
                args.max_eval_questions
            ),

            "eval_batches": args.eval_batches,
        }

        state = {
            "global_step": 0,
            "epoch": 0,
            "batch_in_epoch": 0,
            "tokens_seen": 0,
            "examples_seen": 0,
            "best_score": float("-inf"),
            "best_step": 0,
            "last_eval_step": -1,
            "skipped_updates": 0,
            "consecutive_failures": 0,
            "run_signature": signature,
        }

        if last_path.exists():
            state = load_training_checkpoint(
                path=last_path,

                model=model,

                optimizer=optimizer,

                scheduler=scheduler,

                expected_stage=args.task,
            )

            if state["run_signature"] != signature:
                raise RuntimeError(
                    "Instruction training configuration "
                    "changed during resume."
                )

        if is_main:
            save_json(
                args.run_dir / "run_config.json",
                signature,
            )

        def save_progress():
            save_training_checkpoint(
                path=last_path,

                model=model,

                optimizer=optimizer,

                scheduler=scheduler,

                training_state=state,

                model_config=model_config,

                stage=args.task,
            )

            runtime.mark_checkpoint()

        def validate():
            # Unwrapped model permits unequal numbers
            # of validation batches across GPUs.
            raw_model = unwrap_model(model)

            val_loss = evaluate_loss(
                model=raw_model,
                loader=val_loader,
                device=device,
                max_batches=args.eval_batches,
            )

            metrics = {
                "task": args.task,

                "step": state["global_step"],

                "epoch": state["epoch"] + 1,

                "val_loss": val_loss,

                "perplexity": math.exp(
                    min(val_loss, 30.0)
                ),
            }

            if args.task == "vqa":
                evaluation = (
                    evaluate_vqa_generation(
                        model=raw_model,

                        loader=val_loader,

                        tokenizer=tokenizer,

                        device=device,

                        max_new_tokens=(
                            config.max_answer_tokens
                        ),

                        max_questions=(
                            args.max_eval_questions
                        ),
                    )
                )

                accuracy = evaluation[
                    "metrics"
                ]["overall"]["accuracy"]

                metrics["accuracy"] = accuracy

                metrics["categories"] = (
                    evaluation["metrics"]
                )

                score = accuracy

            else:
                score = -val_loss

            metrics["selection_score"] = score

            state["last_eval_step"] = (
                state["global_step"]
            )

            if is_main:
                print("=" * 70)

                print(
                    f"Validation | "
                    f"Step {state['global_step']:,} | "
                    f"Loss {val_loss:.4f} | "
                    f"PPL {metrics['perplexity']:.2f}",
                    flush=True,
                )

                if args.task == "vqa":
                    print(
                        f"Generated VQA accuracy: "
                        f"{accuracy:.2%}",
                        flush=True,
                    )

                append_metrics(
                    metrics_path,
                    {
                        "type": "validation",
                        **metrics,
                    },
                )

            if score > state["best_score"]:
                state["best_score"] = score

                state["best_step"] = (
                    state["global_step"]
                )

                save_model_weights(
                    path=best_path,
                    model=raw_model,
                    model_config=model_config,
                    training_state=state,
                    stage=args.task,
                )

                if is_main:
                    save_json(
                        args.run_dir
                        / "best_metrics.json",
                        metrics,
                    )

                    if args.task == "vqa":
                        save_json(
                            args.run_dir
                            / "best_predictions.json",
                            evaluation["predictions"],
                        )

                    print(
                        f"Saved best model at "
                        f"step {state['global_step']:,}",
                        flush=True,
                    )

        # ----------------------------------------------------
        # TRAINING
        # ----------------------------------------------------

        torch.cuda.reset_peak_memory_stats(
            device
        )

        started = time.monotonic()

        log_tokens = 0
        log_examples = 0

        while state["epoch"] < config.epochs:
            epoch = state["epoch"]

            train_sampler.set_epoch(epoch)

            if hasattr(
                train_loader.dataset,
                "set_epoch",
            ):
                train_loader.dataset.set_epoch(
                    epoch
                )

            train_sampler.set_start_index(
                state["batch_in_epoch"]
                * config.batch_size
            )

            iterator = iter(train_loader)

            while True:
                status = runtime.status()

                if status["stop"]:
                    save_progress()

                    if is_main:
                        save_json(
                            status_path,
                            {
                                "status": "paused",
                                "task": args.task,
                                "epoch": epoch,
                                "step": state[
                                    "global_step"
                                ],
                            },
                        )

                    return

                if status["checkpoint"]:
                    save_progress()

                batches = list(
                    islice(
                        iterator,
                        config.accumulation_steps,
                    )
                )

                if not batches:
                    break

                state["batch_in_epoch"] += len(
                    batches
                )

                result = train_update(
                    model=model,
                    batches=batches,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    device=device,
                    max_grad_norm=(
                        config.max_grad_norm
                    ),
                )

                if not result["success"]:
                    state["skipped_updates"] += 1

                    state[
                        "consecutive_failures"
                    ] += 1

                    if (
                        state["consecutive_failures"]
                        >= 3
                    ):
                        raise RuntimeError(
                            "Repeated numerical instability."
                        )

                    continue

                state["consecutive_failures"] = 0

                state["global_step"] += 1

                state["tokens_seen"] += (
                    result["tokens"]
                )

                processed = (
                    sum(
                        batch["input_ids"].size(0)
                        for batch in batches
                    )
                    * world_size
                )

                state["examples_seen"] += processed

                step = state["global_step"]

                log_tokens += result["tokens"]
                log_examples += processed

                if (
                    step == 1
                    or step % args.log_every == 0
                ):
                    elapsed = max(
                        time.monotonic() - started,
                        1e-8,
                    )

                    memory = gpu_memory_stats(
                        device
                    )

                    record = {
                        "type": "train",

                        "task": args.task,

                        "epoch": epoch + 1,

                        "step": step,

                        "loss": result["loss"],

                        "gradient_norm": (
                            result["grad_norm"]
                        ),

                        "tokens_per_second": (
                            log_tokens / elapsed
                        ),

                        "examples_per_second": (
                            log_examples / elapsed
                        ),

                        "tokens_seen": (
                            state["tokens_seen"]
                        ),

                        "learning_rates": {
                            group["group_name"]:
                            group["lr"]
                            for group in
                            optimizer.param_groups
                        },

                        **memory,
                    }

                    if is_main:
                        print(
                            f"{args.task} | "
                            f"Epoch {epoch + 1:02d} | "
                            f"Step {step:06d} | "
                            f"Loss {result['loss']:.4f} | "
                            f"Grad {result['grad_norm']:.3f} | "
                            f"Examples/s "
                            f"{log_examples / elapsed:.2f} | "
                            f"VRAM "
                            f"{memory['allocated_gb']:.2f} GB",
                            flush=True,
                        )

                        append_metrics(
                            metrics_path,
                            record,
                        )

                    log_tokens = 0
                    log_examples = 0
                    started = time.monotonic()

                if step % args.eval_every == 0:
                    validate()
                    save_progress()

                    started = time.monotonic()
                    log_tokens = 0
                    log_examples = 0

            if (
                state["last_eval_step"]
                != state["global_step"]
            ):
                validate()

            state["epoch"] += 1
            state["batch_in_epoch"] = 0

            save_progress()

            started = time.monotonic()
            log_tokens = 0
            log_examples = 0

        # ----------------------------------------------------
        # FINAL MODEL EXPORT
        # ----------------------------------------------------

        save_model_weights(
            path=final_path,

            model=unwrap_model(model),

            model_config=model_config,

            training_state=state,

            stage=args.task,
        )

        if is_main:
            save_json(
                status_path,
                {
                    "status": "complete",

                    "task": args.task,

                    "epochs": state["epoch"],

                    "steps": state["global_step"],

                    "tokens_seen": state[
                        "tokens_seen"
                    ],

                    "examples_seen": state[
                        "examples_seen"
                    ],

                    "best_score": state[
                        "best_score"
                    ],

                    "best_step": state[
                        "best_step"
                    ],
                },
            )

            print("=" * 70)

            print(
                f"Completed {args.task} training."
            )

            print(
                f"Best score: "
                f"{state['best_score']:.4f}"
            )

            print(
                f"Total runtime: "
                f"{runtime.elapsed_hours():.2f} hours"
            )

    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()