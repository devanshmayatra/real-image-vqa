import os
import time
import signal

import torch
import torch.distributed as dist


class RuntimeController:
    def __init__(
        self,
        device,
        max_hours=None,
        checkpoint_minutes=30,
        safety_minutes=15,
        deadline_unix=None,
    ):
        self.device = device

        self.start_time = time.time()

        self.last_checkpoint = self.start_time

        self.checkpoint_seconds = (
            checkpoint_minutes * 60
        )

        self.safety_seconds = safety_minutes * 60

        self.stop_requested = False

        deadlines = []

        if max_hours is not None:
            if max_hours <= 0:
                raise ValueError(
                    "max_hours must be positive."
                )

            deadlines.append(
                self.start_time + max_hours * 3600
            )

        if deadline_unix is not None:
            deadlines.append(float(deadline_unix))

        slurm_end = os.environ.get(
            "SLURM_JOB_END_TIME"
        )

        if slurm_end:
            deadlines.append(float(slurm_end))

        self.deadline = (
            min(deadlines)
            if deadlines else None
        )

        signal.signal(
            signal.SIGTERM,
            self._request_stop,
        )

        signal.signal(
            signal.SIGUSR1,
            self._request_stop,
        )

    def _request_stop(self, signum, frame):
        self.stop_requested = True

    def remaining_seconds(self):
        if self.deadline is None:
            return float("inf")

        return max(
            0.0,
            self.deadline - time.time(),
        )

    def remaining_hours(self):
        return self.remaining_seconds() / 3600

    def elapsed_hours(self):
        return (
            time.time() - self.start_time
        ) / 3600

    def status(self):
        now = time.time()

        should_stop = (
            self.stop_requested
            or self.remaining_seconds()
            <= self.safety_seconds
        )

        should_checkpoint = (
            now - self.last_checkpoint
            >= self.checkpoint_seconds
        )

        flags = torch.tensor(
            [
                int(should_stop),
                int(should_checkpoint),
            ],
            device=self.device,
            dtype=torch.int32,
        )

        if dist.is_initialized():
            dist.all_reduce(
                flags,
                op=dist.ReduceOp.MAX,
            )

        return {
            "stop": bool(flags[0].item()),
            "checkpoint": bool(flags[1].item()),
        }

    def mark_checkpoint(self):
        self.last_checkpoint = time.time()

    def estimate_completion(
        self,
        processed_tokens,
        target_tokens,
        tokens_per_second,
    ):
        remaining_tokens = max(
            0,
            target_tokens - processed_tokens,
        )

        if tokens_per_second <= 0:
            return float("inf")

        return (
            remaining_tokens
            / tokens_per_second
            / 3600
        )