from collections import defaultdict

import torch
import torch.distributed as dist

from training.distributed import unwrap_model

from evaluation.vqa_metrics import (
    VQAMetrics,
)

from tokenizer.chat_template import (
    ChatTemplate,
)


@torch.inference_mode()
def evaluate_vqa_generation(
    model,
    loader,
    tokenizer,
    device,
    max_new_tokens=32,
    max_questions=None,
):
    raw_model = unwrap_model(model)

    was_training = model.training

    model.eval()

    template = ChatTemplate(tokenizer)

    metrics = VQAMetrics()

    predictions = []

    processed = 0

    world_size = (
        dist.get_world_size()
        if dist.is_initialized()
        else 1
    )

    rank = (
        dist.get_rank()
        if dist.is_initialized()
        else 0
    )

    local_limit = None

    if max_questions is not None:
        local_limit = len(
            range(
                rank,
                max_questions,
                world_size,
            )
        )

    for batch in loader:
        if (
            local_limit is not None
            and processed >= local_limit
        ):
            break

        groups = defaultdict(list)

        batch_count = len(
            batch["prompt_ids"]
        )

        if local_limit is not None:
            batch_count = min(
                batch_count,
                local_limit - processed,
            )

        for index in range(batch_count):
            prompt = batch["prompt_ids"][index]

            groups[len(prompt)].append(index)

        for prompt_length, indices in groups.items():
            input_ids = torch.stack([
                batch["prompt_ids"][index]
                for index in indices
            ]).to(device)

            images = batch["images"][
                indices
            ].to(
                device,
                non_blocking=True,
            )

            with torch.autocast(
                device_type="cuda",
                dtype=torch.bfloat16,
            ):
                generated = raw_model.generate(
                    input_ids=input_ids,
                    images=images,
                    max_new_tokens=max_new_tokens,
                    temperature=0.0,
                    eos_token_id=tokenizer.eos_id,
                )

            replies = generated[
                :,
                prompt_length:
            ]

            for index, reply in zip(
                indices,
                replies,
            ):
                answer = template.decode_reply(
                    reply
                )

                record = batch["records"][index]

                score = metrics.update(
                    answer,
                    record,
                )

                predictions.append({
                    "question_id": record[
                        "question_id"
                    ],

                    "image_id": record[
                        "image_id"
                    ],

                    "source": record["source"],

                    "answer": answer,

                    "score": score,
                })

                processed += 1

    if dist.is_initialized():
        gathered = [
            None
            for _ in range(world_size)
        ]

        dist.all_gather_object(
            gathered,
            (
                dict(metrics.scores),
                predictions,
            ),
        )

        combined = VQAMetrics()

        predictions = []

        for scores, results in gathered:
            for key, values in scores.items():
                combined.scores[key].extend(
                    values
                )

            predictions.extend(results)

        metrics = combined

    model.train(was_training)

    if not predictions:
        raise RuntimeError(
            "No VQA predictions generated."
        )

    return {
        "metrics": metrics.compute(),
        "predictions": predictions,
    }