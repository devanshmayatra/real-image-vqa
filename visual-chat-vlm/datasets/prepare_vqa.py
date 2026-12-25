import argparse
import json

from collections import Counter
from pathlib import Path


def read_ids(path):
    if path is None:
        return set()

    data = json.loads(
        Path(path).read_text(
            encoding="utf-8"
        )
    )

    if isinstance(data, dict):
        data = data["image_ids"]

    return {
        str(value)
        for value in data
    }


def prepare_vqav2(
    questions_path,
    annotations_path,
    excluded_ids,
    included_ids=None,
):
    with open(
        questions_path,
        "r",
        encoding="utf-8",
    ) as file:
        questions = json.load(file)["questions"]

    question_map = {
        item["question_id"]: item
        for item in questions
    }

    del questions

    with open(
        annotations_path,
        "r",
        encoding="utf-8",
    ) as file:
        annotations = json.load(file)[
            "annotations"
        ]

    for annotation in annotations:
        image_id = annotation["image_id"]

        if str(image_id) in excluded_ids:
            continue

        if (
            included_ids is not None
            and str(image_id) not in included_ids
        ):
            continue

        question_id = annotation["question_id"]

        question = question_map[question_id]

        if question["image_id"] != image_id:
            raise ValueError(
                "Question and image ID mismatch."
            )

        answers = [
            item["answer"].strip()
            for item in annotation["answers"]
        ]

        if len(answers) != 10:
            raise ValueError(
                f"Invalid reference count: "
                f"{question_id}"
            )

        answer = annotation.get(
            "multiple_choice_answer"
        )

        if not answer:
            answer = Counter(
                answers
            ).most_common(1)[0][0]

        yield {
            "source": "vqav2",

            "image_id": image_id,

            "image": f"{image_id:012d}.jpg",

            "question_id": question_id,

            "question": question[
                "question"
            ].strip(),

            "answer": answer.strip(),

            "answers": answers,

            "answer_type": annotation.get(
                "answer_type",
                "other",
            ),

            "question_type": annotation.get(
                "question_type",
                "other",
            ),
        }


def prepare_gqa(
    questions_path,
    excluded_ids,
    included_ids=None,
):
    import ijson

    with open(questions_path, "rb") as file:
        for question_id, item in ijson.kvitems(
            file,
            "",
        ):
            image_id = str(item["imageId"])

            if image_id in excluded_ids:
                continue

            if (
                included_ids is not None
                and image_id not in included_ids
            ):
                continue

            answer = item.get("answer")

            if not answer:
                continue

            types = item.get(
                "types",
                {},
            )

            yield {
                "source": "gqa",

                "image_id": image_id,

                "image": f"{image_id}.jpg",

                "question_id": question_id,

                "question": item[
                    "question"
                ].strip(),

                "answer": answer.strip(),

                "answers": [
                    answer.strip()
                ],

                "full_answer": item.get(
                    "fullAnswer",
                    "",
                ),

                "answer_type": types.get(
                    "structural",
                    "other",
                ),

                "question_type": types.get(
                    "semantic",
                    "other",
                ),

                "detailed_type": types.get(
                    "detailed",
                    "other",
                ),

                "operations": [
                    operation.get(
                        "operation",
                        "",
                    )
                    for operation in item.get(
                        "semantic",
                        [],
                    )
                ],
            }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--source",
        choices=["vqav2", "gqa"],
        required=True,
    )

    parser.add_argument(
        "--questions",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--annotations",
        type=Path,
    )

    parser.add_argument(
        "--exclude-ids",
        type=Path,
    )

    parser.add_argument(
        "--include-ids",
        type=Path,
    )

    parser.add_argument(
        "--output",
        type=Path,
        required=True,
    )

    args = parser.parse_args()

    excluded = read_ids(
        args.exclude_ids
    )

    included = (
        read_ids(args.include_ids)
        if args.include_ids is not None
        else None
    )

    if args.source == "vqav2":
        if args.annotations is None:
            parser.error(
                "VQAv2 annotations are required."
            )

        records = prepare_vqav2(
            args.questions,
            args.annotations,
            excluded,
            included,
        )

    else:
        records = prepare_gqa(
            args.questions,
            excluded,
            included,
        )

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = args.output.with_suffix(
        ".jsonl.tmp"
    )

    count = 0
    image_ids = set()

    answer_types = Counter()

    with open(
        temporary,
        "w",
        encoding="utf-8",
    ) as file:
        for record in records:
            file.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                )
                + "\n"
            )

            count += 1

            image_ids.add(
                record["image_id"]
            )

            answer_types[
                record["answer_type"]
            ] += 1

            if count % 100000 == 0:
                print(
                    f"Processed {count:,} questions",
                    flush=True,
                )

    if count == 0:
        raise RuntimeError(
            "No questions selected."
        )

    temporary.replace(args.output)

    print("=" * 60)

    print(f"Source: {args.source}")
    print(f"Questions: {count:,}")
    print(f"Images: {len(image_ids):,}")

    print(
        f"Answer types: "
        f"{dict(answer_types)}"
    )

    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()