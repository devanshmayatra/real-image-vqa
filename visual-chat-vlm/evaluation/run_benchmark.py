import argparse
import json
import os
import time

from pathlib import Path

import torch
import torch.distributed as dist

from torch.utils.data import DataLoader

from configs.vqa import VQA_CONFIG

from models.vlm import VisualChatVLM

from training.train_instruction import (
    get_model_config,
)

from training.transfer import load_weights

from tokenizer.bpe import VLMTokenizer

from datasets.vqa import (
    VQADataset,
    VQACollator,
)

from datasets.vision_loaders import (
    DistributedEvaluationSampler,
)

from evaluation.generate_vqa import (
    evaluate_vqa_generation,
)

from evaluation.export_vqa_predictions import (
    export_predictions,
)


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--model-size",
        choices=["300m", "600m", "1b"],
        default="1b",
    )

    parser.add_argument(
        "--image-dir",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path(
            "data/manifests/vqav2_benchmark.jsonl"
        ),
    )

    parser.add_argument(
        "--tokenizer-dir",
        type=Path,
        default=Path("artifacts/tokenizer"),
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=32,
    )

    parser.add_argument(
        "--disable-cudnn",
        action="store_true",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    if args.disable_cudnn:
        torch.backends.cudnn.enabled = False

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required.")

    world_size = int(
        os.environ.get("WORLD_SIZE", "1")
    )

    local_rank = int(
        os.environ.get("LOCAL_RANK", "0")
    )

    torch.cuda.set_device(local_rank)

    device = torch.device(
        "cuda",
        local_rank,
    )

    if world_size > 1:
        dist.init_process_group(
            backend="nccl"
        )

    rank = (
        dist.get_rank()
        if dist.is_initialized()
        else 0
    )

    is_main = rank == 0

    try:
        tokenizer = VLMTokenizer.load(
            args.tokenizer_dir
        )

        model_config = get_model_config(
            args.model_size
        )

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

        if (
            tokenizer.vocab_size
            != model_config.vocab_size
        ):
            raise RuntimeError(
                "Tokenizer vocabulary mismatch."
            )

        model = VisualChatVLM(model_config)

        model.load_state_dict(
            checkpoint["model_state_dict"],
            strict=True,
        )

        checkpoint_stage = checkpoint.get(
            "stage",
            "unknown",
        )

        del checkpoint

        model.requires_grad_(False)

        model = model.to(device)

        model.eval()

        parameters = sum(
            p.numel()
            for p in model.parameters()
        )

        if is_main:
            print("=" * 60)
            print("VISUAL CHAT VLM BENCHMARK")
            print("=" * 60)
            print(f"Checkpoint: {args.checkpoint}")
            print(f"Stage: {checkpoint_stage}")
            print(f"Parameters: {parameters:,}")
            print("Trainable parameters: 0")
            print(f"GPUs: {world_size}")
            print("Inference precision: BF16 autocast")

        dataset = VQADataset(
            manifest=args.manifest,
            image_dir=args.image_dir,
            tokenizer=tokenizer,
            config=VQA_CONFIG,
            training=False,
        )

        sampler = DistributedEvaluationSampler(
            dataset=dataset,
            rank=rank,
            world_size=world_size,
        )

        options = {
            "batch_size": args.batch_size,
            "sampler": sampler,
            "num_workers": args.workers,
            "pin_memory": True,
            "drop_last": False,
            "collate_fn": VQACollator(
                tokenizer.pad_id
            ),
        }

        if args.workers > 0:
            options["prefetch_factor"] = 2

        loader = DataLoader(dataset, **options)

        if is_main:
            print(f"Questions: {len(dataset):,}")
            print(f"Batch per GPU: {args.batch_size}")
            print("Starting generation...", flush=True)

        if dist.is_initialized():
            dist.barrier()

        torch.cuda.synchronize(device)

        torch.cuda.reset_peak_memory_stats(
            device
        )

        start = time.perf_counter()

        results = evaluate_vqa_generation(
            model=model,
            loader=loader,
            tokenizer=tokenizer,
            device=device,
            max_new_tokens=args.max_new_tokens,
            max_questions=None,
        )

        torch.cuda.synchronize(device)

        elapsed = time.perf_counter() - start

        peak_memory = (
            torch.cuda.max_memory_allocated(device)
            / 2**30
        )

        performance = torch.tensor(
            [elapsed, peak_memory],
            dtype=torch.float64,
            device=device,
        )

        if dist.is_initialized():
            dist.all_reduce(
                performance,
                op=dist.ReduceOp.MAX,
            )

        if is_main:
            elapsed = performance[0].item()
            peak_memory = performance[1].item()

            metrics = results["metrics"]
            predictions = results["predictions"]

            output = args.output_dir

            output.mkdir(
                parents=True,
                exist_ok=True,
            )

            validation = export_predictions(
                predictions=predictions,
                benchmark_path=args.manifest,
                output_path=(
                    output / "vqav2_predictions.json"
                ),
            )

            report = {
                "model_size": args.model_size,
                "checkpoint": str(args.checkpoint),
                "stage": checkpoint_stage,
                "parameters": parameters,
                "world_size": world_size,
                "questions": len(predictions),
                "elapsed_seconds": elapsed,
                "questions_per_second": (
                    len(predictions) / elapsed
                ),
                "peak_allocated_gpu_gib": peak_memory,
                "generation": {
                    "temperature": 0.0,
                    "max_new_tokens": args.max_new_tokens,
                },
                "prediction_validation": validation,
                "scoring": "internal_vqa_consensus",
                "metrics": metrics,
            }

            report_path = output / "benchmark.json"

            temporary = output / "benchmark.json.tmp"

            temporary.write_text(
                json.dumps(report, indent=2)
            )

            temporary.replace(report_path)

            print("=" * 60)
            print("BENCHMARK RESULTS")
            print("=" * 60)

            for key in (
                "overall",
                "vqav2/answer/yes/no",
                "vqav2/answer/number",
                "vqav2/answer/other",
            ):
                if key in metrics:
                    value = metrics[key]

                    print(
                        f"{key:25s} "
                        f"{value['accuracy']:.2%} | "
                        f"{value['count']:,} questions"
                    )

            print(
                f"Peak allocated GPU memory: "
                f"{peak_memory:.2f} GiB"
            )

            print(
                f"Throughput: "
                f"{len(predictions)/elapsed:.2f} questions/s"
            )

            print(f"Elapsed: {elapsed/60:.2f} minutes")
            print(f"Report: {report_path}")

    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
