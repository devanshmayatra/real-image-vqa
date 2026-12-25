import bisect
import json

from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch

from torch.utils.data import Dataset


class LanguageDataset(Dataset):
    def __init__(
        self,
        data_dir,
        split="train",
        seq_len=2048,
        max_open_shards=8,
    ):
        self.data_dir = Path(data_dir)

        self.split = split
        self.seq_len = seq_len
        self.max_open_shards = max_open_shards

        if seq_len <= 0 or max_open_shards <= 0:
            raise ValueError(
                "Invalid dataset configuration."
            )

        manifest_path = (
            self.data_dir / "manifest.json"
        )

        with open(
            manifest_path,
            "r",
            encoding="utf-8",
        ) as file:
            self.manifest = json.load(file)

        split_info = self.manifest[split]

        self.shards = split_info["shards"]
        self.total_tokens = split_info["total_tokens"]

        self.vocab_size = self.manifest["vocab_size"]

        self.offsets = [0]

        for item in self.shards:
            self.offsets.append(
                self.offsets[-1] + item["tokens"]
            )

        self.num_sequences = max(
            0,
            (self.total_tokens - 1) // seq_len,
        )

        self._cache = OrderedDict()

        if self.num_sequences == 0:
            raise ValueError(
                f"Insufficient tokens in {split}."
            )

    def __len__(self):
        return self.num_sequences

    def __getstate__(self):
        state = self.__dict__.copy()

        state["_cache"] = OrderedDict()

        return state

    def _open_shard(self, index):
        if index in self._cache:
            self._cache.move_to_end(index)

            return self._cache[index]

        shard = self.shards[index]

        path = self.data_dir / shard["file"]

        expected_bytes = shard["tokens"] * 2

        if path.stat().st_size != expected_bytes:
            raise RuntimeError(
                f"Invalid shard size: {path}"
            )

        array = np.memmap(
            path,
            dtype="<u2",
            mode="r",
            shape=(shard["tokens"],),
        )

        self._cache[index] = array

        if len(self._cache) > self.max_open_shards:
            self._cache.popitem(last=False)

        return array

    def _read_tokens(self, start, length):
        result = np.empty(
            length,
            dtype=np.int64,
        )

        written = 0

        while written < length:
            index = bisect.bisect_right(
                self.offsets,
                start,
            ) - 1

            shard = self._open_shard(index)

            local_start = (
                start - self.offsets[index]
            )

            available = len(shard) - local_start

            count = min(
                available,
                length - written,
            )

            result[
                written:written + count
            ] = shard[
                local_start:local_start + count
            ]

            written += count
            start += count

        return result

    def __getitem__(self, index):
        if index < 0 or index >= self.num_sequences:
            raise IndexError(index)

        start = index * self.seq_len

        tokens = self._read_tokens(
            start,
            self.seq_len + 1,
        )

        tokens = torch.from_numpy(tokens)

        return {
            "input_ids": tokens[:-1],
            "targets": tokens[1:],
        }