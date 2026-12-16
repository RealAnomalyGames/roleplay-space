
import json
import torch
from torch.utils.data import Dataset

from tokenizer import RoleplayTokenizer


def make_prompt(example):
    character = example.get("character", {})

    history = example.get("conversation", [])

    lines = [
        "ROLEPLAY SPACE",
        "CHARACTER: " + character.get("name", "Unknown"),
        "DESCRIPTION: " + character.get("description", ""),
        "MODE: " + example.get("mode", "immersive"),
        "",
        "CONVERSATION:"
    ]

    for message in history[:-1]:
        role = message.get("role", "user").upper()
        text = message.get("text", "")

        if role == "ASSISTANT":
            segments = message.get("segments", [])
            text = json.dumps(segments, ensure_ascii=False)

        lines.append(role + ": " + text)

    lines.append("ASSISTANT:")
    return "\n".join(lines)


def make_response(example):
    message = example["conversation"][-1]

    segments = message.get("segments")

    if segments is None:
        segments = [
            {
                "type": "dialogue",
                "text": message.get("text", "")
            }
        ]

    return json.dumps(
        {"segments": segments},
        ensure_ascii=False
    )


class RoleplayDataset(Dataset):
    def __init__(self, path, tokenizer=None, max_seq_len=512):
        self.tokenizer = tokenizer or RoleplayTokenizer()
        self.max_seq_len = max_seq_len
        self.samples = []

        with open(path, "r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, 1):
                if not line.strip():
                    continue

                try:
                    example = json.loads(line)

                    if len(example.get("conversation", [])) < 2:
                        continue

                    prompt = make_prompt(example)
                    response = make_response(example)

                    prompt_tokens = self.tokenizer.encode(
                        prompt,
                        add_special_tokens=True
                    )

                    response_tokens = self.tokenizer.encode(
                        response,
                        add_special_tokens=False
                    ) + [self.tokenizer.EOS]

                    available = self.max_seq_len - len(prompt_tokens)

                    if available <= 1:
                        continue

                    response_tokens = response_tokens[:available]

                    input_tokens = (
                        prompt_tokens + response_tokens
                    )

                    labels = (
                        [-100] * len(prompt_tokens)
                        + response_tokens
                    )

                    if len(input_tokens) < 2:
                        continue

                    self.samples.append((input_tokens, labels))

                except (ValueError, KeyError, TypeError) as error:
                    raise ValueError(
                        f"Invalid training example on line "
                        f"{line_number}: {error}"
                    ) from error

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        tokens, labels = self.samples[index]

        return (
            torch.tensor(tokens, dtype=torch.long),
            torch.tensor(labels, dtype=torch.long)
        )


def collate_batch(batch):
    max_length = max(len(item[0]) for item in batch)

    inputs = []
    labels = []

    for tokens, targets in batch:
        padding = max_length - len(tokens)

        inputs.append(
            torch.cat([
                tokens,
                torch.zeros(padding, dtype=torch.long)
            ])
        )

        labels.append(
            torch.cat([
                targets,
                torch.full((padding,), -100, dtype=torch.long)
            ])
        )

    return torch.stack(inputs), torch.stack(labels)
