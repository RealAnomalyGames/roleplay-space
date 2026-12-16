
import json
import argparse
from pathlib import Path


def validate_example(example):
    if not isinstance(example, dict):
        return False

    character = example.get("character")
    conversation = example.get("conversation")
    mode = example.get("mode")

    if not isinstance(character, dict):
        return False

    if not isinstance(conversation, list) or len(conversation) < 2:
        return False

    if mode not in ("strict", "immersive"):
        return False

    if not character.get("name"):
        return False

    if not isinstance(character.get("description", ""), str):
        return False

    for message in conversation:
        if message.get("role") not in ("user", "assistant"):
            return False

        if message["role"] == "user":
            if not isinstance(message.get("text"), str):
                return False

        elif message["role"] == "assistant":
            segments = message.get("segments")

            if not isinstance(segments, list) or not segments:
                return False

            for segment in segments:
                if segment.get("type") not in ("dialogue", "narration"):
                    return False

                if not isinstance(segment.get("text"), str):
                    return False

    return conversation[-1]["role"] == "assistant"


def prepare(source, destination):
    source = Path(source)
    destination = Path(destination)

    accepted = 0
    rejected = 0

    destination.parent.mkdir(parents=True, exist_ok=True)

    with source.open("r", encoding="utf-8") as input_file:
        with destination.open("w", encoding="utf-8") as output_file:
            for line_number, line in enumerate(input_file, 1):
                if not line.strip():
                    continue

                try:
                    example = json.loads(line)

                    if not validate_example(example):
                        rejected += 1
                        continue

                    output_file.write(
                        json.dumps(example, ensure_ascii=False) + "\n"
                    )

                    accepted += 1

                except json.JSONDecodeError:
                    rejected += 1

    print(f"Accepted examples: {accepted}")
    print(f"Rejected examples: {rejected}")
    print(f"Prepared dataset: {destination}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        default="data/training.jsonl"
    )

    parser.add_argument(
        "--output",
        default="data/prepared.jsonl"
    )

    args = parser.parse_args()

    prepare(args.input, args.output)
