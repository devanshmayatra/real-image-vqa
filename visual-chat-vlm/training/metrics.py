import csv
import json
import math
import time

from pathlib import Path


class TrainingMetrics:
    def __init__(self, output_dir):
        self.output_dir = Path(output_dir)

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.json_path = (
            self.output_dir / "metrics.jsonl"
        )

        self.csv_path = (
            self.output_dir / "metrics.csv"
        )

        self.start_time = time.monotonic()

        self.last_time = self.start_time
        self.last_tokens = 0

    def reset_counter(self, tokens):
        self.last_tokens = tokens
        self.last_time = time.monotonic()

    def throughput(self, tokens):
        current_time = time.monotonic()

        elapsed = max(
            current_time - self.last_time,
            1e-8,
        )

        processed = tokens - self.last_tokens

        tokens_per_second = processed / elapsed

        self.last_tokens = tokens
        self.last_time = current_time

        return tokens_per_second

    def log(
        self,
        step,
        epoch,
        tokens,
        train_loss,
        lr,
        grad_norm,
        target_tokens,
        allocated_gb,
        peak_gb,
        val_loss=None,
        skipped_updates=0,
    ):
        throughput = self.throughput(tokens)

        remaining_tokens = max(
            0,
            target_tokens - tokens,
        )

        eta_hours = (
            remaining_tokens
            / max(throughput, 1e-8)
            / 3600
        )

        elapsed_hours = (
            time.monotonic() - self.start_time
        ) / 3600

        record = {
            "step": step,
            "epoch": epoch,
            "tokens": tokens,
            "train_loss": float(train_loss),
            "val_loss": (
                float(val_loss)
                if val_loss is not None
                else None
            ),
            "perplexity": math.exp(
                min(float(train_loss), 30.0)
            ),
            "learning_rate": float(lr),
            "gradient_norm": float(grad_norm),
            "tokens_per_second": throughput,
            "allocated_gb": allocated_gb,
            "peak_gb": peak_gb,
            "skipped_updates": skipped_updates,
            "elapsed_hours": elapsed_hours,
            "eta_hours": eta_hours,
        }

        with open(
            self.json_path,
            "a",
            encoding="utf-8",
        ) as file:
            file.write(
                json.dumps(record) + "\n"
            )

        write_header = (
            not self.csv_path.exists()
            or self.csv_path.stat().st_size == 0
        )

        with open(
            self.csv_path,
            "a",
            newline="",
            encoding="utf-8",
        ) as file:
            writer = csv.DictWriter(
                file,
                fieldnames=record.keys(),
            )

            if write_header:
                writer.writeheader()

            writer.writerow(record)

        message = (
            f"Step {step:06d} | "
            f"Loss {train_loss:.4f} | "
            f"LR {lr:.2e} | "
            f"Grad {grad_norm:.3f} | "
            f"Tokens/s {throughput:,.0f} | "
            f"VRAM {allocated_gb:.1f} GB | "
            f"ETA {eta_hours:.2f} h"
        )

        if val_loss is not None:
            message += f" | Val {val_loss:.4f}"

        print(message, flush=True)

        return record