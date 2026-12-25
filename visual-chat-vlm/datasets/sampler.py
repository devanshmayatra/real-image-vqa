from torch.utils.data import Sampler

import torch


class ResumableDistributedSampler(Sampler):
    def __init__(
        self,
        dataset,
        rank,
        world_size,
        seed=42,
        shuffle=True,
        block_size=4096,
    ):
        self.dataset = dataset
        self.rank = rank
        self.world_size = world_size
        self.seed = seed
        self.shuffle = shuffle
        self.block_size = block_size

        self.epoch = 0
        self.start_index = 0

        self.num_samples = (
            len(dataset) // world_size
        )

        self.total_size = (
            self.num_samples * world_size
        )

    def set_epoch(self, epoch):
        self.epoch = epoch
        self.start_index = 0

    def set_start_index(self, index):
        if not 0 <= index <= self.num_samples:
            raise ValueError(
                "Invalid sampler start index."
            )

        self.start_index = index

    def __len__(self):
        return self.num_samples - self.start_index

    def __iter__(self):
        generator = torch.Generator()

        generator.manual_seed(
            self.seed + self.epoch
        )

        block_starts = list(
            range(
                0,
                self.total_size,
                self.block_size,
            )
        )

        if self.shuffle:
            order = torch.randperm(
                len(block_starts),
                generator=generator,
            ).tolist()

            block_starts = [
                block_starts[index]
                for index in order
            ]

        consumed = 0

        for start in block_starts:
            end = min(
                start + self.block_size,
                self.total_size,
            )

            first = (
                start
                + (self.rank - start)
                % self.world_size
            )

            indices = list(
                range(
                    first,
                    end,
                    self.world_size,
                )
            )

            if self.shuffle:
                order = torch.randperm(
                    len(indices),
                    generator=generator,
                ).tolist()

                indices = [
                    indices[index]
                    for index in order
                ]

            if (
                consumed + len(indices)
                <= self.start_index
            ):
                consumed += len(indices)
                continue

            offset = max(
                0,
                self.start_index - consumed,
            )

            yield from indices[offset:]

            consumed += len(indices)