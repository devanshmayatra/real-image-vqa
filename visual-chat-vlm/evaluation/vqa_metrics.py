import re

from collections import defaultdict


NUMBER_MAP = {
    "none": "0",
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
}


ARTICLES = {
    "a",
    "an",
    "the",
}


def normalize_answer(answer):
    answer = str(answer).lower().strip()

    answer = answer.replace("\n", " ")
    answer = answer.replace("\t", " ")

    # Remove numeric thousands separators.
    answer = re.sub(
        r"(?<=\d),(?=\d)",
        "",
        answer,
    )

    # Preserve decimal points between digits.
    answer = re.sub(
        r"(?<!\d)\.|\.(?!\d)",
        "",
        answer,
    )

    answer = re.sub(
        r"[;\/\[\]\"{}()=+\\_<>@`,?!:\-]",
        " ",
        answer,
    )

    words = []

    for word in answer.split():
        word = NUMBER_MAP.get(word, word)

        if word not in ARTICLES:
            words.append(word)

    return " ".join(words)


def vqa_consensus_accuracy(
    prediction,
    references,
):
    if len(references) != 10:
        raise ValueError(
            "VQAv2 requires ten human answers."
        )

    prediction = normalize_answer(prediction)

    references = [
        normalize_answer(answer)
        for answer in references
    ]

    matches = sum(
        answer == prediction
        for answer in references
    )

    scores = []

    for reference in references:
        other_matches = (
            matches
            - int(reference == prediction)
        )

        score = min(
            1.0,
            other_matches / 3.0,
        )

        scores.append(score)

    return sum(scores) / len(scores)


def gqa_accuracy(prediction, reference):
    return float(
        prediction.strip() == reference.strip()
    )


def score_answer(
    prediction,
    record,
):
    source = record["source"]

    if source == "vqav2":
        return vqa_consensus_accuracy(
            prediction,
            record["answers"],
        )

    if source == "gqa":
        return gqa_accuracy(
            prediction,
            record["answer"],
        )

    raise ValueError(
        f"Unknown VQA source: {source}"
    )


class VQAMetrics:
    def __init__(self):
        self.scores = defaultdict(list)

    def update(
        self,
        prediction,
        record,
    ):
        score = score_answer(
            prediction,
            record,
        )

        source = record["source"]

        category = record.get(
            "answer_type",
            "other",
        )

        question_type = record.get(
            "question_type",
            "other",
        )

        self.scores["overall"].append(score)

        self.scores[source].append(score)

        self.scores[
            f"{source}/answer/{category}"
        ].append(score)

        self.scores[
            f"{source}/question/{question_type}"
        ].append(score)

        return score

    def compute(self):
        return {
            name: {
                "accuracy": sum(values) / len(values),
                "count": len(values),
            }
            for name, values in self.scores.items()
            if values
        }