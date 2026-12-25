import argparse
import hashlib
import json
import math
import time

from pathlib import Path
from dataclasses import replace, asdict
from itertools import islice

import torch

from configs.model import get_model_config

from configs.alignment import (
    ALIGNMENT_CONFIG,
)

from configs.multimodal import (
    get_multimodal_stage,
    MULTIMODAL_STAGES,
)

from tokenizer.bpe import VLMTokenizer

from models.vlm import VisualChatVLM

from models.alignment import (
    MultimodalAlignmentModel,
)

from datasets.alignment_loaders import (
    build_alignment_loaders,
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

from training.transfer import (
    assemble_pretrained_vlm,
    load_weights,
)

from training.runtime import RuntimeController

from training.alignment_engine import (
    train_alignment_update,
)

from training.model_selection import (
    alignment_score,
)

from evaluation.alignment_metrics import (
    evaluate_alignment,
)


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model-size",
        choices=["300m", "600m", "1b"],
        default="1b",
    )

    parser.add_argument(
        "--stage",
        choices=list(MULTIMODAL_STAGES),
        required=True,
    )

    parser.add_argument(
        "--coco-root",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--tokenizer-dir",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--language-checkpoint",
        type=Path,
    )

    parser.add_argument(
        "--vision-checkpoint",
        type=Path,
    )

    parser.add_argument(
        "--vlm-checkpoint",
        type=Path,
    )

    parser.add_argument(
        "--exclude-ids",
        type=Path,
    )

    parser.add_argument(
        "--train-ids",
        type=Path,
    )

    parser.add_argument(
        "--val-ids",
        type=Path,
    )

    parser.add_argument(
        "--validation-source",
        choices=["train2017", "val2017"],
        default="val2017",
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=4,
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
        "--contrastive-weight",
        type=float,
    )

    parser.add_argument(
        "--matching-weight",
        type=float,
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

    if args.workers < 0:
        parser.error("Invalid worker count.")

    if args.log_every <= 0:
        parser.error("Invalid logging interval.")

    if (
        args.batch_size is not None
        and args.batch_size < 2
    ):
        parser.error(
            "Alignment requires batch size >= 2."
        )

    if (
        args.epochs is not None
        and args.epochs <= 0
    ):
        parser.error("Invalid epoch count.")

    if (
        args.accumulation_steps is not None
        and args.accumulation_steps <= 0
    ):
        parser.error("Invalid accumulation steps.")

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
    if path is None:
        return None

    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def create_model(
    args,
    model_config,
    stage,
    device,
    is_main,
    resuming,
):
    if resuming:
        vlm = VisualChatVLM(model_config)

        vlm = vlm.to(device)

    elif args.vlm_checkpoint is not None:
        checkpoint = load_weights(
            args.vlm_checkpoint
        )

        if (
            checkpoint["model_config"]
            != model_config.to_dict()
        ):
            raise ValueError(
                "VLM configuration mismatch."
            )

        vlm = VisualChatVLM(model_config)

        vlm.load_state_dict(
            checkpoint["model_state_dict"],
            strict=True,
        )

        del checkpoint

        vlm = vlm.to(device)

    else:
        if (
            args.language_checkpoint is None
            or args.vision_checkpoint is None
        ):
            raise ValueError(
                "Provide both pretrained components "
                "or an existing VLM checkpoint."
            )

        vlm = assemble_pretrained_vlm(
            config=model_config,
            language_checkpoint=(
                args.language_checkpoint
            ),
            vision_checkpoint=(
                args.vision_checkpoint
            ),
            device=device,
            stage=stage.name,
            verbose=False,
        )

    vlm.set_training_stage(
        stage.name,
        unfreeze_vision_layers=(
            stage.unfreeze_vision_layers
        ),
    )

    if is_main:
        print(f"Stage: {stage.name}")
        vlm.print_parameters()

    return MultimodalAlignmentModel(vlm)


def main():
    args = parse_args()

    stage = get_multimodal_stage(
        args.stage
    )

    config = replace(
        ALIGNMENT_CONFIG,

        epochs=(
            args.epochs
            if args.epochs is not None
            else stage.epochs
        ),

        batch_size=(
            args.batch_size
            if args.batch_size is not None
            else stage.batch_size
        ),

        accumulation_steps=(
            args.accumulation_steps
            if args.accumulation_steps is not None
            else stage.accumulation_steps
        ),

        image_size=stage.image_size,

        num_workers=args.workers,

        learning_rate=stage.projector_lr,

        weight_decay=stage.weight_decay,

        warmup_ratio=stage.warmup_ratio,

        min_lr_ratio=stage.min_lr_ratio,

        max_grad_norm=stage.max_grad_norm,

        caption_weight=stage.caption_weight,

        contrastive_weight=(
            args.contrastive_weight
            if args.contrastive_weight is not None
            else stage.contrastive_weight
        ),

        matching_weight=(
            args.matching_weight
            if args.matching_weight is not None
            else stage.matching_weight
        ),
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
    world_size = distributed["world_size"]

    device = distributed["device"]
    is_main = distributed["is_main"]

    try:
        if world_size != 4:
            raise RuntimeError(
                "Expected four GPU processes."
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
                "Vocabulary size mismatch."
            )

        (
            train_loader,
            val_loader,
            train_sampler,
        ) = build_alignment_loaders(
            coco_root=args.coco_root,

            tokenizer=tokenizer,

            config=config,

            rank=rank,

            world_size=world_size,

            excluded_ids_path=args.exclude_ids,

            train_ids_path=args.train_ids,

            val_ids_path=args.val_ids,

            validation_source=(
                args.validation_source
            ),
        )

        steps_per_epoch = math.ceil(
            len(train_loader)
            / config.accumulation_steps
        )

        total_steps = (
            steps_per_epoch * config.epochs
        )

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
                f"Global batch: "
                f"{config.batch_size * world_size * config.accumulation_steps}"
            )

            print(
                f"Optimizer steps: "
                f"{total_steps:,}"
            )

        model = create_model(
            args=args,

            model_config=model_config,

            stage=stage,

            device=device,

            is_main=is_main,

            resuming=last_path.exists(),
        )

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

            learning_rate=stage.projector_lr,

            weight_decay=config.weight_decay,

            component_lrs={
                "vision": stage.vision_lr,
                "language": stage.language_lr,
                "projector": stage.projector_lr,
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
            "model_size": args.model_size,

            "stage": asdict(stage),

            "config": asdict(config),

            "train_images": len(
                train_loader.dataset
            ),

            "val_images": len(
                val_loader.dataset
            ),

            "validation_source": (
                args.validation_source
            ),

            "tokenizer_hash": file_hash(
                args.tokenizer_dir
                / "tokenizer.json"
            ),

            "exclude_hash": file_hash(
                args.exclude_ids
            ),

            "train_ids_hash": file_hash(
                args.train_ids
            ),

            "val_ids_hash": file_hash(
                args.val_ids
            ),

            "world_size": world_size,
        }

        state = {
            "global_step": 0,
            "epoch": 0,
            "batch_in_epoch": 0,
            "images_seen": 0,
            "best_score": float("-inf"),
            "best_epoch": 0,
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
                expected_stage=stage.name,
            )

            if state["run_signature"] != signature:
                raise RuntimeError(
                    "Alignment run configuration changed."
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
                stage=stage.name,
            )

            runtime.mark_checkpoint()

        # ----------------------------------------------------
        # TRAINING
        # ----------------------------------------------------

        torch.cuda.reset_peak_memory_stats(device)

        log_start = time.monotonic()
        log_images = 0

        while state["epoch"] < config.epochs:
            epoch = state["epoch"]

            train_sampler.set_epoch(epoch)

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
                                "stage": stage.name,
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

                result = train_alignment_update(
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
                            "Repeated unstable gradients."
                        )

                    continue

                state["consecutive_failures"] = 0
                state["global_step"] += 1

                step = state["global_step"]

                processed = (
                    sum(
                        batch["images"].size(0)
                        for batch in batches
                    )
                    * world_size
                )

                state["images_seen"] += processed
                log_images += processed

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
                            f"{stage.name} | "
                            f"Epoch {epoch + 1:02d} | "
                            f"Step {step:06d} | "
                            f"Loss {result['loss']:.4f} | "
                            f"Caption {result['caption_loss']:.4f} | "
                            f"CLIP {result['contrastive_loss']:.4f} | "
                            f"Match {result['matching_loss']:.4f} | "
                            f"Gain {result['image_gain']:+.4f} | "
                            f"Grad {result['grad_norm']:.3f} | "
                            f"Images/s {throughput:.1f}",
                            flush=True,
                        )

                        append_metrics(
                            metrics_path,
                            {
                                "type": "train",
                                "epoch": epoch + 1,
                                "step": step,
                                "images_per_second": (
                                    throughput
                                ),
                                **memory,
                                **result,
                            },
                        )

                    log_images = 0
                    log_start = time.monotonic()

            # ------------------------------------------------
            # VALIDATION
            # ------------------------------------------------

            metrics = evaluate_alignment(
                model=model,
                loader=val_loader,
                device=device,
            )

            score = alignment_score(metrics)

            state["epoch"] += 1
            state["batch_in_epoch"] = 0

            if is_main:
                print("=" * 75)

                print(
                    f"Validation | "
                    f"Matched {metrics['matched_loss']:.4f} | "
                    f"Shuffled {metrics['shuffled_loss']:.4f} | "
                    f"Text only {metrics['text_only_loss']:.4f}"
                )

                print(
                    f"Image gain "
                    f"{metrics['image_gain']:+.4f} | "
                    f"Matching accuracy "
                    f"{metrics['matching_accuracy']:.2%} | "
                    f"Score {score:.4f}",
                    flush=True,
                )

                append_metrics(
                    metrics_path,
                    {
                        "type": "validation",
                        "epoch": state["epoch"],
                        "score": score,
                        **metrics,
                    },
                )

            if score > state["best_score"]:
                state["best_score"] = score

                state["best_epoch"] = (
                    state["epoch"]
                )

                vlm = unwrap_model(model).vlm

                save_model_weights(
                    path=best_path,
                    model=vlm,
                    model_config=model_config,
                    training_state=state,
                    stage=stage.name,
                )

                if is_main:
                    save_json(
                        args.run_dir
                        / "best_metrics.json",
                        {
                            **metrics,
                            "score": score,
                            "epoch": state["epoch"],
                        },
                    )

                    print(
                        f"Saved best VLM at "
                        f"epoch {state['epoch']}",
                        flush=True,
                    )

            save_progress()

            log_start = time.monotonic()
            log_images = 0

        # ----------------------------------------------------
        # FINAL EXPORT
        # ----------------------------------------------------

        vlm = unwrap_model(model).vlm

        save_model_weights(
            path=final_path,
            model=vlm,
            model_config=model_config,
            training_state=state,
            stage=stage.name,
        )

        if is_main:
            save_json(
                status_path,
                {
                    "status": "complete",
                    "stage": stage.name,
                    "epochs": state["epoch"],
                    "best_epoch": state["best_epoch"],
                    "best_score": state["best_score"],
                    "images_seen": state["images_seen"],
                    "steps": state["global_step"],
                },
            )

            print("=" * 65)

            print(
                f"Completed stage: {stage.name}"
            )

            print(
                f"Best epoch: "
                f"{state['best_epoch']}"
            )

            print(
                f"Runtime: "
                f"{runtime.elapsed_hours():.2f} hours"
            )

    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()