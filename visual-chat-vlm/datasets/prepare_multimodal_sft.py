import argparse
import json
import random

from collections import defaultdict
from pathlib import Path

from tokenizer.bpe import VLMTokenizer


def load_ids(path):
    data = json.loads(path.read_text())

    if isinstance(data, dict):
        data = data["image_ids"]

    return {int(x) for x in data}


def conversation_length(messages, tokenizer):
    return sum(
        len(tokenizer.encode(message["content"])) + 2
        for message in messages
    )


def load_captions(path):
    data = json.loads(path.read_text())

    captions = defaultdict(list)

    for annotation in data["annotations"]:
        image_id = int(annotation["image_id"])

        caption = annotation["caption"].strip()

        if caption:
            captions[image_id].append(caption)

    return captions


def load_questions(path, allowed):
    questions = defaultdict(list)

    with path.open(encoding="utf-8") as file:
        for line in file:
            record = json.loads(line)

            image_id = int(
                Path(record["image"]).stem
            )

            if image_id not in allowed:
                continue

            question = str(record["question"]).strip()
            answer = str(record["answer"]).strip()

            if question and answer:
                questions[image_id].append(
                    (question, answer)
                )

    return questions


def build_split(
    split,
    image_ids,
    captions,
    questions,
    tokenizer,
    output,
    max_length,
    seed,
):
    rng = random.Random(seed)

    prompts = [
        "Describe this image.",
        "What is happening in this photograph?",
        "What do you see in this image?",
        "Give a short description of this picture.",
        "Describe the scene.",
        "Write a caption for this image.",
    ]

    temporary = output.with_suffix(".jsonl.tmp")

    written = 0
    turns = 0

    with temporary.open(
        "w",
        encoding="utf-8",
    ) as file:

        for image_id in sorted(image_ids):
            if not captions.get(image_id):
                continue

            if not questions.get(image_id):
                continue

            messages = [
                {
                    "role": "user",
                    "content": rng.choice(prompts),
                },
                {
                    "role": "assistant",
                    "content": rng.choice(
                        captions[image_id]
                    ),
                },
            ]

            if conversation_length(
                messages, tokenizer
            ) > max_length:
                continue

            qa_pairs = list(
                dict.fromkeys(questions[image_id])
            )

            rng.shuffle(qa_pairs)

            used = set()

            for question, answer in qa_pairs:
                key = question.lower()

                if key in used:
                    continue

                extra = [
                    {
                        "role": "user",
                        "content": question,
                    },
                    {
                        "role": "assistant",
                        "content": answer,
                    },
                ]

                candidate = messages + extra

                if conversation_length(
                    candidate,
                    tokenizer,
                ) > max_length:
                    continue

                messages = candidate

                used.add(key)

                if len(used) >= 3:
                    break

            if not used:
                continue

            record = {
                "image_id": image_id,
                "image": f"{image_id:012d}.jpg",
                "messages": messages,
                "source": "coco_vqav2_conversation",
            }

            file.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                ) + "\n"
            )

            written += 1
            turns += len(messages) // 2

            if written % 10000 == 0:
                print(
                    f"{split}: {written:,} conversations",
                    flush=True,
                )

    if written == 0:
        raise RuntimeError(
            f"No conversations generated for {split}."
        )

    temporary.replace(output)

    print("=" * 60)
    print(f"Split: {split}")
    print(f"Conversations: {written:,}")
    print(f"Assistant turns: {turns:,}")
    print(f"Average turns: {turns / written:.2f}")
    print(f"Output: {output}")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--coco-root",
        type=Path,
        default=Path("data/coco"),
    )

    parser.add_argument(
        "--manifest-dir",
        type=Path,
        default=Path("data/manifests"),
    )

    parser.add_argument(
        "--split-dir",
        type=Path,
        default=Path("splits"),
    )

    parser.add_argument(
        "--tokenizer-dir",
        type=Path,
        default=Path("artifacts/tokenizer"),
    )

    parser.add_argument(
        "--max-length",
        type=int,
        default=1024,
    )

    args = parser.parse_args()

    tokenizer = VLMTokenizer.load(
        args.tokenizer_dir
    )

    train_ids = load_ids(
        args.split_dir / "coco_train_ids.json"
    )

    dev_ids = load_ids(
        args.split_dir / "coco_dev_ids.json"
    )

    holdout = load_ids(
        args.split_dir / "vqav2_holdout_ids.json"
    )

    if train_ids & dev_ids:
        raise RuntimeError(
            "Training and development overlap."
        )

    if (train_ids | dev_ids) & holdout:
        raise RuntimeError(
            "Benchmark contamination detected."
        )

    print("Loading COCO captions...", flush=True)

    captions = load_captions(
        args.coco_root
        / "annotations"
        / "captions_train2017.json"
    )

    for split, ids, seed in (
        ("train", train_ids, 42),
        ("dev", dev_ids, 43),
    ):
        print(
            f"Loading {split} questions...",
            flush=True,
        )

        questions = load_questions(
            args.manifest_dir
            / f"vqav2_{split}.jsonl",
            ids,
        )

        build_split(
            split=split,
            image_ids=ids,
            captions=captions,
            questions=questions,
            tokenizer=tokenizer,
            output=(
                args.manifest_dir
                / f"multimodal_sft_{split}.jsonl"
            ),
            max_length=args.max_length,
            seed=seed,
        )


if __name__ == "__main__":
    main()
