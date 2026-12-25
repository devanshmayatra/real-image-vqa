import argparse
import hashlib
import json
import math
import time

from pathlib import Path
from itertools import islice

import torch
import torch.distributed as dist

from configs.model import get_model_config
from configs.training import TRAINING_CONFIG

from models.language import LanguageModel

from datasets.loaders import build_language_loader

from training.distributed import (
    setup_distributed,
    cleanup_distributed,
    wrap_model,
    set_rank_seed,
    gpu_memory_stats,
    synchronize,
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

from training.metrics import TrainingMetrics
from training.runtime import RuntimeController

from training.engine import (
    train_update,
    evaluate_loss,
)


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model-size",
        choices=["300m", "600m", "1b"],
        default="1b",
    )

    parser.add_argument(
        "--data-dir",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--target-tokens",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--seq-len",
        type=int,
        default=2048,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--global-batch-tokens",
        type=int,
        default=524288,
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=3e-4,
    )

    parser.add_argument(
        "--weight-decay",
        type=float,
        default=0.1,
    )

    parser.add_argument(
        "--warmup-ratio",
        type=float,
        default=0.03,
    )

    parser.add_argument(
        "--min-lr-ratio",
        type=float,
        default=0.1,
    )

    parser.add_argument(
        "--max-grad-norm",
        type=float,
        default=1.0,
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
        "--log-every",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--checkpoint-minutes",
        type=float,
        default=30,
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
        "--seed",
        type=int,
        default=42,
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

    for name in (
        "seq_len",
        "batch_size",
        "global_batch_tokens",
        "eval_every",
        "eval_batches",
        "log_every",
        "checkpoint_minutes",
    ):
        if getattr(args, name) <= 0:
            parser.error(f"{name} must be positive.")

    if args.workers < 0:
        parser.error("workers cannot be negative.")

    if (
        args.target_tokens is not None
        and args.target_tokens <= 0
    ):
        parser.error(
            "target-tokens must be positive."
        )

    return args


def save_json(path, payload):
    temporary = path.with_suffix(".json.tmp")

    temporary.write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )

    temporary.replace(path)


def get_manifest_hash(data_dir):
    manifest = data_dir / "manifest.json"

    return hashlib.sha256(
        manifest.read_bytes()
    ).hexdigest()


def main():
    args = parse_args()

    distributed = setup_distributed(
        seed=args.seed,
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
                f"Expected 4 GPUs, received {world_size}."
            )

        config = get_model_config(
            args.model_size
        )

        if args.seq_len > config.max_seq_len:
            raise ValueError(
                "Sequence length exceeds model context."
            )

        target_tokens = (
            args.target_tokens
            if args.target_tokens is not None
            else config.target_tokens
        )

        micro_step_tokens = (
            args.batch_size
            * args.seq_len
            * world_size
        )

        if (
            args.global_batch_tokens
            % micro_step_tokens != 0
        ):
            raise ValueError(
                "Invalid global batch configuration."
            )

        accumulation_steps = (
            args.global_batch_tokens
            // micro_step_tokens
        )

        total_steps = math.ceil(
            target_tokens
            / args.global_batch_tokens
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

        last_path = args.run_dir / "last.pt"

        best_path = args.run_dir / "best.pt"

        final_path = args.run_dir / "final.pt"

        manifest_hash = get_manifest_hash(
            args.data_dir
        )

        # ----------------------------------------------------
        # DATA
        # ----------------------------------------------------

        train_loader, train_sampler = (
            build_language_loader(
                data_dir=args.data_dir,
                split="train",
                seq_len=args.seq_len,
                batch_size=args.batch_size,
                num_workers=args.workers,
                seed=args.seed,
            )
        )

        val_loader, _ = build_language_loader(
            data_dir=args.data_dir,
            split="val",
            seq_len=args.seq_len,
            batch_size=args.batch_size,
            num_workers=args.workers,
            seed=args.seed,
        )

        if len(train_loader) == 0:
            raise RuntimeError(
                "Empty training loader."
            )

        if len(val_loader) == 0:
            raise RuntimeError(
                "Empty validation loader."
            )

        if (
            train_loader.dataset.vocab_size
            != config.vocab_size
        ):
            raise RuntimeError(
                "Tokenizer vocabulary mismatch."
            )

        # ----------------------------------------------------
        # MODEL
        # ----------------------------------------------------

        model = LanguageModel(config).to(device)

        parameter_count = model.parameter_count()

        if is_main:
            config.summary()

            print(
                f"Actual language parameters: "
                f"{parameter_count['total']:,}"
            )

            print(
                f"Trainable parameters: "
                f"{parameter_count['trainable']:,}"
            )

            print(
                f"Training tokens available: "
                f"{train_loader.dataset.total_tokens:,}"
            )

            print(
                f"Target tokens: {target_tokens:,}"
            )

            print(
                f"Optimizer updates: {total_steps:,}"
            )

            print(
                f"Gradient accumulation: "
                f"{accumulation_steps}"
            )

            print(
                f"Global batch tokens: "
                f"{args.global_batch_tokens:,}"
            )

            print(
                f"World size: {world_size}"
            )

            print(
                f"BF16 enabled: "
                f"{torch.cuda.is_bf16_supported()}"
            )

            if (
                target_tokens
                > train_loader.dataset.total_tokens
            ):
                print(
                    "Warning: target exceeds available "
                    "tokens. Training will repeat data."
                )

        model = wrap_model(
            model,
            local_rank=local_rank,
        )

        set_rank_seed(args.seed, rank)

        # ----------------------------------------------------
        # OPTIMIZER
        # ----------------------------------------------------

        optimizer = build_optimizer(
            model=model,
            learning_rate=args.lr,
            weight_decay=args.weight_decay,
            betas=(
                TRAINING_CONFIG.beta1,
                TRAINING_CONFIG.beta2,
            ),
            eps=TRAINING_CONFIG.epsilon,
            use_fused=not args.disable_fused,
        )

        scheduler = WarmupCosineScheduler(
            optimizer=optimizer,
            total_steps=total_steps,
            warmup_ratio=args.warmup_ratio,
            min_lr_ratio=args.min_lr_ratio,
        )

        if is_main:
            print_optimizer_summary(optimizer)

        # ----------------------------------------------------
        # TRAINING STATE
        # ----------------------------------------------------

        run_signature = {
            "model_size": args.model_size,
            "manifest_hash": manifest_hash,
            "target_tokens": target_tokens,
            "seq_len": args.seq_len,
            "batch_size": args.batch_size,
            "global_batch_tokens": (
                args.global_batch_tokens
            ),
            "world_size": world_size,
            "seed": args.seed,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "warmup_ratio": args.warmup_ratio,
            "min_lr_ratio": args.min_lr_ratio,
        }

        state = {
            "global_step": 0,
            "epoch": 0,
            "batch_in_epoch": 0,
            "tokens_seen": 0,
            "best_val_loss": float("inf"),
            "skipped_updates": 0,
            "consecutive_failures": 0,
            "run_signature": run_signature,
        }

        if last_path.exists():
            state = load_training_checkpoint(
                path=last_path,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                expected_stage="language",
            )

            if (
                state["run_signature"]
                != run_signature
            ):
                raise RuntimeError(
                    "Run settings differ from "
                    "saved checkpoint."
                )

        if is_main:
            metrics = TrainingMetrics(
                args.run_dir / "metrics"
            )

            metrics.reset_counter(
                state["tokens_seen"]
            )

            save_json(
                args.run_dir / "run_config.json",
                {
                    "model": config.to_dict(),
                    "training": run_signature,
                },
            )

        def save_progress():
            save_training_checkpoint(
                path=last_path,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                training_state=state,
                model_config=config,
                stage="language",
            )

            runtime.mark_checkpoint()

        # ----------------------------------------------------
        # TRAINING
        # ----------------------------------------------------

        torch.cuda.reset_peak_memory_stats(device)

        loss_window = []
        grad_window = []

        start_tokens = state["tokens_seen"]
        start_time = time.monotonic()

        while state["tokens_seen"] < target_tokens:
            epoch = state["epoch"]

            if train_sampler is not None:
                train_sampler.set_epoch(epoch)

            model.train()

            resume_offset = state["batch_in_epoch"]

            if train_sampler is not None:
                train_sampler.set_start_index(
                    resume_offset * args.batch_size
                )

            if resume_offset and is_main:
                print(
                    f"Resuming at batch {resume_offset:,}",
                    flush=True,
                )

            loader_iterator = iter(train_loader)

            while state["tokens_seen"] < target_tokens:
                status = runtime.status()

                if status["stop"]:
                    if is_main:
                        print(
                            "Time limit approaching. "
                            "Saving progress.",
                            flush=True,
                        )

                    save_progress()

                    if is_main:
                        save_json(
                            args.run_dir / "status.json",
                            {
                                "status": "paused",
                                "step": state["global_step"],
                                "tokens": state["tokens_seen"],
                                "target_tokens": target_tokens,
                            },
                        )

                    return

                if status["checkpoint"]:
                    save_progress()

                batches = list(
                    islice(
                        loader_iterator,
                        accumulation_steps,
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
                        args.max_grad_norm
                    ),
                )

                if not result["success"]:
                    state["skipped_updates"] += 1
                    state["consecutive_failures"] += 1

                    if is_main:
                        print(
                            f"Skipped update | "
                            f"{result['reason']}",
                            flush=True,
                        )

                    if (
                        state["consecutive_failures"]
                        >= TRAINING_CONFIG.max_consecutive_nonfinite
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

                step = state["global_step"]

                loss_window.append(result["loss"])

                grad_window.append(
                    result["grad_norm"]
                )

                validation_loss = None

                should_eval = (
                    step % args.eval_every == 0
                    or state["tokens_seen"]
                    >= target_tokens
                )

                # --------------------------------------------
                # VALIDATION
                # --------------------------------------------

                if should_eval:
                    validation_loss = evaluate_loss(
                        model=model,
                        loader=val_loader,
                        device=device,
                        max_batches=args.eval_batches,
                    )

                    if is_main:
                        perplexity = math.exp(
                            min(validation_loss, 30.0)
                        )

                        print(
                            f"Validation | "
                            f"Step {step:,} | "
                            f"Loss {validation_loss:.4f} | "
                            f"PPL {perplexity:.2f}",
                            flush=True,
                        )

                    if (
                        validation_loss
                        < state["best_val_loss"]
                    ):
                        state["best_val_loss"] = (
                            validation_loss
                        )

                        save_model_weights(
                            path=best_path,
                            model=model,
                            model_config=config,
                            training_state=state,
                            stage="language",
                        )

                # --------------------------------------------
                # LOGGING
                # --------------------------------------------

                should_log = (
                    step == 1
                    or step % args.log_every == 0
                    or should_eval
                )

                if should_log:
                    memory = gpu_memory_stats(
                        device
                    )

                    mean_loss = (
                        sum(loss_window)
                        / len(loss_window)
                    )

                    mean_grad = (
                        sum(grad_window)
                        / len(grad_window)
                    )

                    if is_main:
                        metrics.log(
                            step=step,
                            epoch=epoch,
                            tokens=state["tokens_seen"],
                            train_loss=mean_loss,
                            lr=result["lr"],
                            grad_norm=mean_grad,
                            target_tokens=target_tokens,
                            allocated_gb=(
                                memory["allocated_gb"]
                            ),
                            peak_gb=memory["peak_gb"],
                            val_loss=validation_loss,
                            skipped_updates=(
                                state["skipped_updates"]
                            ),
                        )

                        elapsed = max(
                            time.monotonic() - start_time,
                            1e-8,
                        )

                        session_tokens = (
                            state["tokens_seen"]
                            - start_tokens
                        )

                        average_throughput = (
                            session_tokens / elapsed
                        )

                        estimated_hours = (
                            runtime.estimate_completion(
                                state["tokens_seen"],
                                target_tokens,
                                average_throughput,
                            )
                        )

                        if step % 100 == 0:
                            print(
                                f"Progress "
                                f"{state['tokens_seen'] / target_tokens:.2%}"
                                f" | Average tokens/s "
                                f"{average_throughput:,.0f}"
                                f" | Estimated remaining "
                                f"{estimated_hours:.2f} h"
                                f" | Runtime available "
                                f"{runtime.remaining_hours():.2f} h",
                                flush=True,
                            )

                    loss_window.clear()
                    grad_window.clear()

            if state["tokens_seen"] >= target_tokens:
                break

            state["epoch"] += 1
            state["batch_in_epoch"] = 0

        # ----------------------------------------------------
        # FINAL CHECKPOINT
        # ----------------------------------------------------

        save_progress()

        save_model_weights(
            path=final_path,
            model=model,
            model_config=config,
            training_state=state,
            stage="language",
        )

        if is_main:
            save_json(
                args.run_dir / "status.json",
                {
                    "status": "complete",
                    "step": state["global_step"],
                    "tokens": state["tokens_seen"],
                    "target_tokens": target_tokens,
                    "best_val_loss": (
                        state["best_val_loss"]
                    ),
                    "skipped_updates": (
                        state["skipped_updates"]
                    ),
                },
            )

            print("=" * 65)

            print("Language pretraining completed.")

            print(
                f"Total tokens: "
                f"{state['tokens_seen']:,}"
            )

            print(
                f"Best validation loss: "
                f"{state['best_val_loss']:.4f}"
            )

            print(
                f"Runtime: "
                f"{runtime.elapsed_hours():.2f} hours"
            )

            print("=" * 65)

    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()