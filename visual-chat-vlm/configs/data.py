from dataclasses import dataclass
from pathlib import Path

import os


@dataclass(frozen=True)
class DataConfig:
    # Reproducibility
    seed: int = 42

    # Tokenizer
    vocab_size: int = 32768
    tokenizer_training_bytes: int = 500_000_000
    tokenizer_threads: int = 8

    # Language pretraining
    target_train_tokens: int = 17_618_135_040
    target_val_tokens: int = 5_000_000

    # Binary storage
    shard_tokens: int = 100_000_000
    storage_dtype: str = "uint16"

    # Text preparation
    batch_size: int = 512
    validation_fraction: float = 0.001

    # Dataset source
    text_repository: str = (
        "HuggingFaceFW/fineweb-edu"
    )

    text_subset: str = "sample/100BT"

    # Image training
    image_size: int = 224
    high_resolution: int = 336
    patch_size: int = 16

    # Transfer settings
    transfer_buffer_gb: int = 4
    transfer_timeout_seconds: int = 3600

    @property
    def root(self):
        return Path(
            os.environ.get(
                "VLM_DATA_ROOT",
                "data",
            )
        ).expanduser()

    @property
    def raw_text_dir(self):
        return self.root / "raw_text"

    @property
    def tokenized_dir(self):
        return self.root / "tokenized"

    @property
    def tokenizer_dir(self):
        return Path("artifacts/tokenizer")

    @property
    def archive_dir(self):
        return Path(
            os.environ.get(
                "VLM_ARCHIVE_ROOT",
                str(self.root / "archive"),
            )
        ).expanduser()

    @property
    def scratch_dir(self):
        return Path(
            os.environ.get(
                "VLM_SCRATCH_ROOT",
                str(self.root / "staging"),
            )
        ).expanduser()

    @property
    def local_dir(self):
        return Path(
            os.environ.get(
                "VLM_LOCAL_ROOT",
                str(self.root / "local"),
            )
        ).expanduser()


DATA_CONFIG = DataConfig()