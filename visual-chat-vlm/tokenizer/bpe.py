import json
from pathlib import Path

from tokenizers import Tokenizer
from tokenizers import models
from tokenizers import trainers
from tokenizers import pre_tokenizers
from tokenizers import decoders


SPECIAL_TOKENS = [
    "<pad>",
    "<bos>",
    "<eos>",
    "<unk>",
    "<image>",
    "<image_start>",
    "<image_end>",
    "<system>",
    "<user>",
    "<assistant>",
    "<turn_end>",
    "<box>",
    "<mask>",
    "<ref>",
    "<answer>",
    "<document>",
]


class VLMTokenizer:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

        self.special_ids = {
            token: tokenizer.token_to_id(token)
            for token in SPECIAL_TOKENS
        }

        if any(
            value is None
            for value in self.special_ids.values()
        ):
            raise ValueError(
                "Missing required special tokens."
            )

        self.pad_id = self.special_ids["<pad>"]
        self.bos_id = self.special_ids["<bos>"]
        self.eos_id = self.special_ids["<eos>"]
        self.unk_id = self.special_ids["<unk>"]

        self.image_id = self.special_ids["<image>"]
        self.user_id = self.special_ids["<user>"]
        self.assistant_id = self.special_ids["<assistant>"]
        self.system_id = self.special_ids["<system>"]
        self.turn_end_id = self.special_ids["<turn_end>"]

    @classmethod
    def train(
        cls,
        iterator,
        vocab_size=32768,
        min_frequency=2,
    ):
        tokenizer = Tokenizer(
            models.BPE(
                unk_token="<unk>",
            )
        )

        tokenizer.pre_tokenizer = (
            pre_tokenizers.ByteLevel(
                add_prefix_space=False,
                use_regex=True,
            )
        )

        tokenizer.decoder = decoders.ByteLevel()

        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            special_tokens=SPECIAL_TOKENS,
            initial_alphabet=(
                pre_tokenizers.ByteLevel.alphabet()
            ),
            show_progress=True,
            max_token_length=64,
        )

        tokenizer.train_from_iterator(
            iterator,
            trainer=trainer,
        )

        actual_size = tokenizer.get_vocab_size()

        if actual_size != vocab_size:
            raise RuntimeError(
                f"Expected vocabulary {vocab_size}, "
                f"received {actual_size}."
            )

        return cls(tokenizer)

    @property
    def vocab_size(self):
        return self.tokenizer.get_vocab_size()

    def __len__(self):
        return self.vocab_size

    def token_to_id(self, token):
        return self.tokenizer.token_to_id(token)

    def id_to_token(self, token_id):
        return self.tokenizer.id_to_token(
            int(token_id)
        )

    def encode(
        self,
        text,
        add_bos=False,
        add_eos=False,
    ):
        ids = self.tokenizer.encode(
            text,
            add_special_tokens=False,
        ).ids

        if add_bos:
            ids = [self.bos_id] + ids

        if add_eos:
            ids = ids + [self.eos_id]

        return ids

    def encode_batch(
        self,
        texts,
        add_bos=False,
        add_eos=False,
    ):
        encoded = self.tokenizer.encode_batch(
            texts,
            add_special_tokens=False,
        )

        result = []

        for item in encoded:
            ids = item.ids

            if add_bos:
                ids = [self.bos_id] + ids

            if add_eos:
                ids = ids + [self.eos_id]

            result.append(ids)

        return result

    def decode(
        self,
        ids,
        skip_special_tokens=True,
    ):
        if hasattr(ids, "tolist"):
            ids = ids.tolist()

        return self.tokenizer.decode(
            ids,
            skip_special_tokens=skip_special_tokens,
        )

    def save(self, directory):
        directory = Path(directory)

        directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.tokenizer.save(
            str(directory / "tokenizer.json")
        )

        metadata = {
            "vocab_size": self.vocab_size,
            "special_tokens": self.special_ids,
            "type": "byte_level_bpe",
        }

        with open(
            directory / "tokenizer_config.json",
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                metadata,
                file,
                indent=2,
            )

    @classmethod
    def load(cls, directory):
        directory = Path(directory)

        tokenizer = Tokenizer.from_file(
            str(directory / "tokenizer.json")
        )

        return cls(tokenizer)