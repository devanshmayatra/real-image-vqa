class ChatTemplate:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

        self.role_ids = {
            "system": tokenizer.system_id,
            "user": tokenizer.user_id,
            "assistant": tokenizer.assistant_id,
        }

    def encode_content(self, text):
        if not isinstance(text, str):
            raise TypeError(
                "Message content must be a string."
            )

        # Prevent raw message content from introducing
        # reserved conversation control tokens.
        for token in self.tokenizer.special_ids:
            if token in text:
                text = text.replace(
                    token,
                    token.replace("<", "＜").replace(
                        ">", "＞"
                    ),
                )

        return self.tokenizer.encode(text)

    def validate_messages(
        self,
        messages,
        training=True,
    ):
        if not messages:
            raise ValueError(
                "Conversation cannot be empty."
            )

        expected_role = "user"

        for index, message in enumerate(messages):
            role = message["role"]
            content = message["content"]

            if role not in self.role_ids:
                raise ValueError(
                    f"Unsupported role: {role}"
                )

            if (
                not isinstance(content, str)
                or not content.strip()
            ):
                raise ValueError(
                    "Empty message content."
                )

            if role == "system":
                if index != 0:
                    raise ValueError(
                        "System message must appear first."
                    )

                continue

            if role != expected_role:
                raise ValueError(
                    f"Expected {expected_role}, got {role}"
                )

            expected_role = (
                "assistant"
                if role == "user"
                else "user"
            )

        final_role = messages[-1]["role"]

        if training and final_role != "assistant":
            raise ValueError(
                "Training conversation must end "
                "with an assistant reply."
            )

        if not training and final_role != "user":
            raise ValueError(
                "Generation prompt must end "
                "with a user message."
            )

    def encode_training(
        self,
        messages,
        max_length,
    ):
        self.validate_messages(
            messages,
            training=True,
        )

        ids = [self.tokenizer.bos_id]
        labels = [-100]

        for index, message in enumerate(messages):
            role = message["role"]

            content_ids = self.encode_content(
                message["content"]
            )

            role_id = self.role_ids[role]

            ids.append(role_id)
            labels.append(-100)

            ids.extend(content_ids)

            if role == "assistant":
                labels.extend(content_ids)

            else:
                labels.extend(
                    [-100] * len(content_ids)
                )

            final_message = (
                index == len(messages) - 1
            )

            boundary = (
                self.tokenizer.eos_id
                if final_message
                else self.tokenizer.turn_end_id
            )

            ids.append(boundary)

            labels.append(
                boundary
                if role == "assistant"
                else -100
            )

        input_ids = ids[:-1]
        targets = labels[1:]

        if len(input_ids) > max_length:
            raise ValueError(
                f"Conversation requires "
                f"{len(input_ids)} tokens. "
                f"Maximum is {max_length}."
            )

        if not any(
            token != -100
            for token in targets
        ):
            raise ValueError(
                "No supervised assistant tokens."
            )

        return {
            "input_ids": input_ids,
            "targets": targets,
        }

    def encode_prompt(
        self,
        messages,
        max_length=None,
    ):
        self.validate_messages(
            messages,
            training=False,
        )

        ids = [self.tokenizer.bos_id]

        for message in messages:
            role = message["role"]

            ids.append(
                self.role_ids[role]
            )

            ids.extend(
                self.encode_content(
                    message["content"]
                )
            )

            ids.append(
                self.tokenizer.turn_end_id
            )

        ids.append(
            self.tokenizer.assistant_id
        )

        if (
            max_length is not None
            and len(ids) > max_length
        ):
            raise ValueError(
                "Prompt exceeds context budget."
            )

        return ids

    def decode_reply(self, ids):
        if hasattr(ids, "tolist"):
            ids = ids.tolist()

        reply = []

        stop_ids = {
            self.tokenizer.eos_id,
            self.tokenizer.turn_end_id,
            self.tokenizer.user_id,
            self.tokenizer.system_id,
            self.tokenizer.assistant_id,
        }

        for token in ids:
            if token in stop_ids:
                break

            reply.append(token)

        return self.tokenizer.decode(
            reply,
            skip_special_tokens=True,
        ).strip()