import argparse
import hashlib
import json
import math
import time

from pathlib import Path
from itertools import islice
from dataclasses import replace, asdict

import torch

from configs.model import get_model_config
from configs.dpo import DPO_CONFIG

from tokenizer.bpe import VLMTokenizer

from models.vlm import VisualChatVLM

from models.preference import (
    PreferenceModel,
)

from datasets.preference_loaders import (
    build_preference_loaders,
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

from training.runtime import RuntimeController

from training.checkpoint import (
    save_training_checkpoint,
    save_model_weights,
    load_training_checkpoint,
)

from training.transfer import load_weights

from training.dpo_engine import (
    train_dpo_update,
)

from evaluation.preference_metrics import (
    evaluate_preferences,
)


def parse_args():
    parser = argparse.ArgumentParser()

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
        required=True,
    )

    parser.add_argument(
        "--val-images",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=2,
    )

    parser.add_argument(
        "--accumulation-steps",
        type=int,
        default=16,
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=1e-6,
    )

    parser.add_argument(
        "--beta",
        type=float,
        default=0.1,
    )

    parser.add_argument(
        "--sft-weight",
        type=float,
        default=0.0,
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--eval-every",
        type=int,
        default=200,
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
        args.eval_every,
        args.eval_batches,
        args.log_every,
    ) <= 0:
        parser.error(
            "Training counts must be positive."
        )

    if args.beta <= 0 or args.lr <= 0:
        parser.error(
            "Beta and LR must be positive."
        )

    if args.sft_weight < 0:
        parser.error(
            "SFT weight must be nonnegative."
        )

    if args.workers < 0:
        parser.error(
            "Invalid worker count."
        )

    return args


def file_hash(path):
    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(
            lambda: file.read(8 * 1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def save_json(path, data):
    temporary = path.with_suffix(
        ".json.tmp"
    )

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


def build_models(
    model_config,
    checkpoint_path,
    device,
):
    checkpoint = load_weights(
        checkpoint_path
    )

    if (
        checkpoint["model_config"]
        != model_config.to_dict()
    ):
        raise RuntimeError(
            "Architecture mismatch."
        )

    state_dict = checkpoint[
        "model_state_dict"
    ]

    # Trainable policy
    policy_vlm = VisualChatVLM(
        model_config
    )

    policy_vlm.load_state_dict(
        state_dict,
        strict=True,
    )

    policy_vlm.set_training_stage(
        "frozen_vision"
    )

    # Permanently frozen reference
    reference_vlm = VisualChatVLM(
        model_config
    )

    reference_vlm.load_state_dict(
        state_dict,
        strict=True,
    )

    reference_vlm.requires_grad_(False)
    reference_vlm.eval()

    del checkpoint
    del state_dict

    policy = PreferenceModel(
        policy_vlm
    ).to(device)

    reference = PreferenceModel(
        reference_vlm
    ).to(device)

    reference.requires_grad_(False)
    reference.eval()

    return policy, reference


def main():
    args = parse_args()

    config = replace(
        DPO_CONFIG,

        epochs=args.epochs,

        batch_size=args.batch_size,

        accumulation_steps=(
            args.accumulation_steps
        ),

        learning_rate=args.lr,

        beta=args.beta,

        sft_weight=args.sft_weight,

        num_workers=args.workers,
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
                "Expected four GPUs."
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
                "Vocabulary mismatch."
            )

        (
            train_loader,
            val_loader,
            train_sampler,
        ) = build_preference_loaders(
            train_manifest=args.train_manifest,

            val_manifest=args.val_manifest,

            train_image_dir=args.train_images,

            val_image_dir=args.val_images,

            tokenizer=tokenizer,

            config=config,

            rank=rank,

            world_size=world_size,
        )

        steps_per_epoch = math.ceil(
            len(train_loader)
            / config.accumulation_steps
        )

        total_steps = (
            steps_per_epoch * config.epochs
        )

        policy, reference = build_models(
            model_config=model_config,
            checkpoint_path=args.checkpoint,
            device=device,
        )

        if is_main:
            print("=" * 70)

            print("DPO training")

            print(
                f"Training pairs: "
                f"{len(train_loader.dataset):,}"
            )

            print(
                f"Validation pairs: "
                f"{len(val_loader.dataset):,}"
            )

            print(
                f"Global preference batch: "
                f"{config.batch_size * world_size * config.accumulation_steps}"
            )

            print(f"Beta: {config.beta}")

            print(
                f"SFT regularization: "
                f"{config.sft_weight}"
            )

            print(
                f"Optimizer steps: "
                f"{total_steps:,}"
            )

            print("\nPolicy model")
            policy.vlm.print_parameters()

            print("\nReference model")
            reference.vlm.print_parameters()

        policy = wrap_model(
            policy,
            local_rank=local_rank,
        )

        set_rank_seed(
            config.seed,
            rank,
        )

        optimizer = build_optimizer(
            model=policy,

            learning_rate=config.learning_rate,

            weight_decay=config.weight_decay,

            component_lrs={
                "language": config.learning_rate,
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
            "model_size": args.model_size,

            "config": asdict(config),

            "world_size": world_size,

            "reference_hash": file_hash(
                args.checkpoint
            ),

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

            "eval_batches": args.eval_batches,
        }

        state = {
            "epoch": 0,
            "batch_in_epoch": 0,
            "global_step": 0,
            "pairs_seen": 0,
            "best_accuracy": -1.0,
            "best_loss": float("inf"),
            "best_step": 0,
            "last_eval_step": -1,
            "skipped_updates": 0,
            "consecutive_failures": 0,
            "run_signature": signature,
        }

        if last_path.exists():
            state = load_training_checkpoint(
                path=last_path,
                model=policy,
                optimizer=optimizer,
                scheduler=scheduler,
                expected_stage="dpo",
            )

            if state["run_signature"] != signature:
                raise RuntimeError(
                    "DPO configuration changed."
                )

        if is_main:
            save_json(
                args.run_dir / "run_config.json",
                signature,
            )

        def save_progress():
            save_training_checkpoint(
                path=last_path,

                model=policy,

                optimizer=optimizer,

                scheduler=scheduler,

                training_state=state,

                model_config=model_config,

                stage="dpo",
            )

            runtime.mark_checkpoint()

        def validate():
            metrics = evaluate_preferences(
                policy=policy,
                reference=reference,
                loader=val_loader,
                device=device,
                beta=config.beta,
                max_batches=args.eval_batches,
            )

            state["last_eval_step"] = (
                state["global_step"]
            )

            score = (
                metrics["policy_accuracy"],
                -metrics["dpo_loss"],
            )

            previous_score = (
                state["best_accuracy"],
                -state["best_loss"],
            )

            if is_main:
                print("=" * 70)

                print(
                    f"Validation | "
                    f"DPO loss "
                    f"{metrics['dpo_loss']:.4f} | "
                    f"Policy "
                    f"{metrics['policy_accuracy']:.2%} | "
                    f"Reference "
                    f"{metrics['reference_accuracy']:.2%}"
                )

                print(
                    f"Reward accuracy "
                    f"{metrics['reward_accuracy']:.2%} | "
                    f"Margin "
                    f"{metrics['reward_margin']:+.4f} | "
                    f"Gain "
                    f"{metrics['accuracy_gain']:+.2%}",
                    flush=True,
                )

                append_metrics(
                    metrics_path,
                    {
                        "type": "validation",
                        "step": state["global_step"],
                        **metrics,
                    },
                )

            if score > previous_score:
                state["best_accuracy"] = (
                    metrics["policy_accuracy"]
                )

                state["best_loss"] = (
                    metrics["dpo_loss"]
                )

                state["best_step"] = (
                    state["global_step"]
                )

                raw_vlm = unwrap_model(
                    policy
                ).vlm

                save_model_weights(
                    path=best_path,
                    model=raw_vlm,
                    model_config=model_config,
                    training_state=state,
                    stage="dpo",
                )

                if is_main:
                    save_json(
                        args.run_dir
                        / "best_metrics.json",
                        metrics,
                    )

                    print(
                        f"Saved best DPO model at "
                        f"step {state['global_step']}",
                        flush=True,
                    )

        # ----------------------------------------------------
        # TRAINING
        # ----------------------------------------------------

        torch.cuda.reset_peak_memory_stats(
            device
        )

        started = time.monotonic()
        window_pairs = 0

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

                result = train_dpo_update(
                    policy=policy,

                    reference=reference,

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

                processed_pairs = (
                    sum(
                        batch["images"].size(0)
                        for batch in batches
                    )
                    * world_size
                )

                state["pairs_seen"] += (
                    processed_pairs
                )

                window_pairs += processed_pairs

                if (
                    step == 1
                    or step % args.log_every == 0
                ):
                    elapsed = max(
                        time.monotonic() - started,
                        1e-8,
                    )

                    throughput = (
                        window_pairs / elapsed
                    )

                    memory = gpu_memory_stats(
                        device
                    )

                    if is_main:
                        print(
                            f"DPO | "
                            f"Epoch {epoch + 1:02d} | "
                            f"Step {step:06d} | "
                            f"Loss {result['dpo_loss']:.4f} | "
                            f"Reward Acc "
                            f"{result['reward_accuracy']:.2%} | "
                            f"Margin "
                            f"{result['reward_margin']:+.4f} | "
                            f"Grad "
                            f"{result['grad_norm']:.3f} | "
                            f"Pairs/s {throughput:.2f} | "
                            f"VRAM "
                            f"{memory['allocated_gb']:.2f} GB",
                            flush=True,
                        )

                        append_metrics(
                            metrics_path,
                            {
                                "type": "train",

                                "epoch": epoch + 1,

                                "step": step,

                                "pairs_per_second": (
                                    throughput
                                ),

                                "pairs_seen": state[
                                    "pairs_seen"
                                ],

                                **result,
                                **memory,
                            },
                        )

                    started = time.monotonic()
                    window_pairs = 0

                if step % args.eval_every == 0:
                    validate()
                    save_progress()

                    started = time.monotonic()
                    window_pairs = 0

            if (
                state["last_eval_step"]
                != state["global_step"]
            ):
                validate()

            state["epoch"] += 1
            state["batch_in_epoch"] = 0

            save_progress()

            started = time.monotonic()
            window_pairs = 0

        # ----------------------------------------------------
        # FINAL EXPORT
        # ----------------------------------------------------

        save_model_weights(
            path=final_path,

            model=unwrap_model(policy).vlm,

            model_config=model_config,

            training_state=state,

            stage="dpo",
        )

        if is_main:
            save_json(
                status_path,
                {
                    "status": "complete",

                    "stage": "dpo",

                    "epochs": state["epoch"],

                    "steps": state["global_step"],

                    "best_accuracy": (
                        state["best_accuracy"]
                    ),

                    "best_loss": state["best_loss"],

                    "best_step": state["best_step"],

                    "pairs_seen": state["pairs_seen"],
                },
            )

            print("=" * 70)

            print(
                "Preference optimization completed."
            )

            print(
                f"Best preference accuracy: "
                f"{state['best_accuracy']:.2%}"
            )

            print(
                f"Total runtime: "
                f"{runtime.elapsed_hours():.2f} hours"
            )

    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()