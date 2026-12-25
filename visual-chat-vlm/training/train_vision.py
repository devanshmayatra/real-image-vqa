import argparse
import json
import math
import time

from dataclasses import replace, asdict
from itertools import islice
from pathlib import Path

import torch

from configs.model import get_model_config
from configs.vision import VISION_CONFIG

from models.vision_heads import (
    VisionPretrainingModel,
)

from datasets.vision_loaders import (
    build_vision_loaders,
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

from training.checkpoint import (
    save_training_checkpoint,
    save_model_weights,
    load_training_checkpoint,
)

from training.runtime import RuntimeController

from training.vision_engine import (
    train_vision_update,
)

from evaluation.vision_metrics import (
    evaluate_vision,
)


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model-size",
        choices=["300m", "600m", "1b"],
        default="1b",
    )

    parser.add_argument(
        "--coco-root",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--exclude-ids",
        type=Path,
        default=None,
    )

    parser.add_argument(
        "--train-ids",
        type=Path,
        default=None,
    )

    parser.add_argument(
        "--val-ids",
        type=Path,
        default=None,
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=30,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
    )

    parser.add_argument(
        "--accumulation-steps",
        type=int,
        default=2,
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=6,
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=3e-4,
    )

    parser.add_argument(
        "--image-size",
        type=int,
        default=224,
    )

    parser.add_argument(
        "--max-hours",
        type=float,
        default=None,
    )

    parser.add_argument(
        "--deadline-unix",
        type=float,
        default=None,
    )

    parser.add_argument(
        "--checkpoint-minutes",
        type=float,
        default=30,
    )

    parser.add_argument(
        "--log-every",
        type=int,
        default=20,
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

    if min(
        args.epochs,
        args.batch_size,
        args.accumulation_steps,
        args.log_every,
    ) <= 0:
        parser.error(
            "Training counts must be positive."
        )

    if args.workers < 0:
        parser.error("Invalid worker count.")

    if args.image_size % 16 != 0:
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


def main():
    args = parse_args()

    config = replace(
        VISION_CONFIG,
        epochs=args.epochs,
        batch_size=args.batch_size,
        accumulation_steps=args.accumulation_steps,
        num_workers=args.workers,
        learning_rate=args.lr,
        image_size=args.image_size,
    )

    model_config = get_model_config(
        args.model_size
    )

    distributed = setup_distributed(
        seed=config.seed,
        disable_cudnn=args.disable_cudnn,
    )

    rank = distributed["rank"]
    local_rank = distributed["local_rank"]

    device = distributed["device"]
    world_size = distributed["world_size"]
    is_main = distributed["is_main"]

    try:
        if world_size != 4:
            raise RuntimeError(
                "Vision training requires four GPUs."
            )

        runtime = RuntimeController(
            device=device,
            max_hours=args.max_hours,
            checkpoint_minutes=(
                args.checkpoint_minutes
            ),
            deadline_unix=args.deadline_unix,
        )

        if is_main:
            args.run_dir.mkdir(
                parents=True,
                exist_ok=True,
            )

        synchronize()

        (
            train_loader,
            val_loader,
            train_sampler,
            class_names,
        ) = build_vision_loaders(
            coco_root=args.coco_root,
            config=config,
            rank=rank,
            world_size=world_size,
            excluded_ids_path=args.exclude_ids,
            train_ids_path=args.train_ids,
            val_ids_path=args.val_ids,
        )

        steps_per_epoch = math.ceil(
            len(train_loader)
            / config.accumulation_steps
        )

        total_steps = (
            steps_per_epoch * config.epochs
        )

        model = VisionPretrainingModel(
            model_config=model_config,
            vision_config=config,
        ).to(device)

        if is_main:
            print("=" * 65)

            print(
                f"Training images: "
                f"{len(train_loader.dataset):,}"
            )

            print(
                f"Validation images: "
                f"{len(val_loader.dataset):,}"
            )

            print(
                f"Image resolution: "
                f"{config.image_size}"
            )

            print(
                f"Global batch size: "
                f"{config.batch_size * world_size * config.accumulation_steps}"
            )

            print(
                f"Total optimizer steps: "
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
            learning_rate=config.learning_rate,
            weight_decay=config.weight_decay,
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

        last_path = args.run_dir / "last.pt"

        best_path = args.run_dir / "best.pt"

        encoder_path = (
            args.run_dir / "vision_encoder.pt"
        )

        metrics_path = (
            args.run_dir / "metrics.jsonl"
        )

        status_path = (
            args.run_dir / "status.json"
        )

        signature = {
            "model_size": args.model_size,
            "vision_config": asdict(config),
            "train_images": len(train_loader.dataset),
            "val_images": len(val_loader.dataset),
            "class_names": class_names,
            "world_size": world_size,
        }

        state = {
            "global_step": 0,
            "epoch": 0,
            "batch_in_epoch": 0,
            "images_seen": 0,
            "best_map": -1.0,
            "best_center": -1.0,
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
                expected_stage="vision",
            )

            if state["run_signature"] != signature:
                raise RuntimeError(
                    "Vision run configuration changed."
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
                stage="vision",
            )

            runtime.mark_checkpoint()

        # ----------------------------------------------------
        # TRAINING LOOP
        # ----------------------------------------------------

        torch.cuda.reset_peak_memory_stats(
            device
        )

        log_start = time.monotonic()
        log_images = 0

        while state["epoch"] < config.epochs:
            epoch = state["epoch"]

            train_sampler.set_epoch(epoch)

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
                                "epoch": epoch,
                                "step": state["global_step"],
                                "images": state["images_seen"],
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

                result = train_vision_update(
                    model=model,
                    batches=batches,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    device=device,
                    config=config,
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
                            "Repeated non-finite gradients."
                        )

                    continue

                state["consecutive_failures"] = 0

                state["global_step"] += 1

                processed_images = (
                    sum(
                        batch["images"].size(0)
                        for batch in batches
                    )
                    * world_size
                )

                state["images_seen"] += (
                    processed_images
                )

                log_images += processed_images

                step = state["global_step"]

                if (
                    step == 1
                    or step % args.log_every == 0
                ):
                    elapsed = max(
                        time.monotonic() - log_start,
                        1e-8,
                    )

                    throughput = (
                        log_images / elapsed
                    )

                    memory = gpu_memory_stats(
                        device
                    )

                    if is_main:
                        print(
                            f"Epoch {epoch + 1:02d} | "
                            f"Step {step:06d} | "
                            f"Loss {result['loss']:.4f} | "
                            f"CLS {result['classification']:.4f} | "
                            f"CLR {result['contrastive']:.4f} | "
                            f"MIM {result['reconstruction']:.4f} | "
                            f"LOC {result['localization']:.4f} | "
                            f"Grad {result['grad_norm']:.3f} | "
                            f"LR {result['lr']:.2e} | "
                            f"Images/s {throughput:,.1f} | "
                            f"VRAM {memory['allocated_gb']:.1f} GB",
                            flush=True,
                        )

                        append_metrics(
                            metrics_path,
                            {
                                "type": "train",
                                "epoch": epoch + 1,
                                "step": step,
                                "images_seen": (
                                    state["images_seen"]
                                ),
                                "images_per_second": (
                                    throughput
                                ),
                                **memory,
                                **result,
                            },
                        )

                    log_start = time.monotonic()
                    log_images = 0

            # ------------------------------------------------
            # VALIDATION
            # ------------------------------------------------

            metrics = evaluate_vision(
                model=model,
                loader=val_loader,
                device=device,
                class_names=class_names,
            )

            state["epoch"] += 1
            state["batch_in_epoch"] = 0

            if is_main:
                print("=" * 70)

                print(
                    f"Epoch {state['epoch']:02d} | "
                    f"mAP {metrics['map']:.2%} | "
                    f"Baseline {metrics['frequency_baseline']:.2%} | "
                    f"Centers {metrics['center_accuracy']:.2%} | "
                    f"BCE {metrics['classification_loss']:.4f}",
                    flush=True,
                )

                append_metrics(
                    metrics_path,
                    {
                        "type": "validation",
                        "epoch": state["epoch"],
                        "step": state["global_step"],
                        **metrics,
                    },
                )

            score = (
                metrics["map"],
                metrics["center_accuracy"],
            )

            previous_score = (
                state["best_map"],
                state["best_center"],
            )

            if score > previous_score:
                state["best_map"] = metrics["map"]

                state["best_center"] = (
                    metrics["center_accuracy"]
                )

                state["best_epoch"] = state["epoch"]

                save_model_weights(
                    path=best_path,
                    model=model,
                    model_config=model_config,
                    training_state=state,
                    stage="vision",
                )

                encoder = unwrap_model(
                    model
                ).vision

                save_model_weights(
                    path=encoder_path,
                    model=encoder,
                    model_config=model_config,
                    training_state=state,
                    stage="vision_encoder",
                )

                if is_main:
                    save_json(
                        args.run_dir / "best_metrics.json",
                        metrics,
                    )

                    print(
                        f"Saved best vision encoder "
                        f"at epoch {state['epoch']}",
                        flush=True,
                    )

            save_progress()

            log_start = time.monotonic()
            log_images = 0

        # ----------------------------------------------------
        # FINAL EXPORT
        # ----------------------------------------------------

        save_model_weights(
            path=args.run_dir / "final.pt",
            model=model,
            model_config=model_config,
            training_state=state,
            stage="vision",
        )

        if is_main:
            save_json(
                status_path,
                {
                    "status": "complete",
                    "epoch": state["epoch"],
                    "steps": state["global_step"],
                    "best_map": state["best_map"],
                    "best_center": state["best_center"],
                    "images_seen": state["images_seen"],
                },
            )

            print("=" * 70)

            print("Vision pretraining complete.")

            print(
                f"Best classification mAP: "
                f"{state['best_map']:.2%}"
            )

            print(
                f"Best checkpoint center accuracy: "
                f"{state['best_center']:.2%}"
            )

            print(
                f"Total images processed: "
                f"{state['images_seen']:,}"
            )

            print(
                f"Elapsed hours: "
                f"{runtime.elapsed_hours():.2f}"
            )

    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()