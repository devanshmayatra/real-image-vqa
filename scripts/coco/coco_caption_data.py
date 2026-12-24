import json
import re
from functools import lru_cache
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset
from torchvision.transforms.functional import to_tensor


CAPTION_EOS_ID = 256
CAPTION_PAD_ID = 257
CAPTION_PROMPT = "Describe the image.\n"


class CaptionTokenizer:
    def __init__(self, merges):
        self.merges = merges
        self.piece_to_id = {bytes([value]): value for value in range(256)}

        next_id = 258
        for left, right in self.merges:
            piece = left + right
            if piece not in self.piece_to_id:
                self.piece_to_id[piece] = next_id
                next_id += 1

        self.id_to_piece = {index: piece for piece, index in self.piece_to_id.items()}
        self.vocab_size = next_id

    @classmethod
    def load(cls, path):
        state = json.loads(Path(path).read_text(encoding="utf-8"))
        merges = [
            (bytes.fromhex(left), bytes.fromhex(right))
            for left, right in state["merges"]
        ]
        return cls(merges)

    @lru_cache(maxsize=32768)
    def _encode_chunk(self, chunk):
        pieces = [bytes([value]) for value in chunk.encode("utf-8")]
        for left, right in self.merges:
            if len(pieces) < 2:
                break

            merged = []
            index = 0
            while index < len(pieces):
                if (
                    index + 1 < len(pieces)
                    and pieces[index] == left
                    and pieces[index + 1] == right
                ):
                    merged.append(left + right)
                    index += 2
                else:
                    merged.append(pieces[index])
                    index += 1
            pieces = merged

        return tuple(self.piece_to_id[piece] for piece in pieces)

    def encode(self, text):
        return [
            token
            for chunk in re.findall(r"\s+|\S+", text)
            for token in self._encode_chunk(chunk)
        ]

    def decode(self, ids):
        pieces = []
        for token in ids:
            if token == CAPTION_EOS_ID:
                break
            if token != CAPTION_PAD_ID:
                pieces.append(self.id_to_piece[token])
        return b"".join(pieces).decode("utf-8", errors="replace")


class CocoCaptionDataset(Dataset):
    def __init__(self, image_root, manifest_path, image_size=224):
        self.image_root = Path(image_root)
        self.image_size = image_size
        manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        self.images = {row["id"]: row["file_name"] for row in manifest["images"]}
        self.annotations = manifest["annotations"]

    def __len__(self):
        return len(self.annotations)

    def __getitem__(self, index):
        annotation = self.annotations[index]
        filename = self.images[annotation["image_id"]]

        with Image.open(self.image_root / filename) as source:
            image = ImageOps.pad(
                source.convert("RGB"),
                (self.image_size, self.image_size),
                method=Image.Resampling.BILINEAR,
                color=(0, 0, 0),
            )

        return {"image": to_tensor(image), "caption": annotation["caption"]}


def collate_coco_captions(examples, tokenizer):
    prompt = tokenizer.encode(CAPTION_PROMPT)
    inputs, targets = [], []

    for example in examples:
        reply = tokenizer.encode(example["caption"]) + [CAPTION_EOS_ID]
        inputs.append(torch.tensor((prompt + reply)[:-1], dtype=torch.long))
        targets.append(torch.tensor(
            ([-100] * len(prompt) + reply)[1:],
            dtype=torch.long,
        ))

    return {
        "images": torch.stack([example["image"] for example in examples]),
        "input_ids": pad_sequence(inputs, batch_first=True, padding_value=CAPTION_PAD_ID),
        "targets": pad_sequence(targets, batch_first=True, padding_value=-100),
    }