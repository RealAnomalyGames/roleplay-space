
import argparse
import json
from pathlib import Path

import torch

from config import ModelConfig
from tokenizer import RoleplayTokenizer
from transformer import RoleplayModel
from dataset import make_prompt


class RoleplayInference:
    def __init__(self, checkpoint_path):
        checkpoint_path = Path(checkpoint_path)

        self.device = (
            "cuda" if torch.cuda.is_available()
            else "mps" if (
                hasattr(torch.backends, "mps")
                and torch.backends.mps.is_available()
            )
            else "cpu"
        )

        checkpoint = torch.load(
            checkpoint_path,
            map_location=self.device,
            weights_only=False
        )

        self.config = ModelConfig(**checkpoint["config"])

        self.tokenizer = RoleplayTokenizer.load(
            checkpoint_path.parent / "tokenizer.json"
        )

        self.model = RoleplayModel(self.config).to(self.device)

        self.model.load_state_dict(checkpoint["model_state"])
        self.model.eval()

    def generate(
        self,
        character,
        mode,
        conversation,
        max_new_tokens=256,
        temperature=0.8,
        top_k=40
    ):
        example = {
            "character": character,
            "mode": mode,
            "conversation": conversation + [
                {
                    "role": "assistant",
                    "segments": []
                }
            ]
        }

        prompt = make_prompt(example)

        tokens = self.tokenizer.encode(prompt)

        input_ids = torch.tensor(
            [tokens],
            dtype=torch.long,
            device=self.device
        )

        output = self.model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k
        )

        generated_tokens = output[0, len(tokens):].tolist()

        raw_response = self.tokenizer.decode(generated_tokens)

        return self.parse_response(raw_response)

    @staticmethod
    def parse_response(raw_response):
        raw_response = raw_response.strip()

        start = raw_response.find("{")
        end = raw_response.rfind("}")

        if start == -1 or end <= start:
            return {
                "segments": [],
                "raw": raw_response,
                "valid": False
            }

        try:
            result = json.loads(raw_response[start:end + 1])
            segments = result.get("segments")

            if not isinstance(segments, list):
                raise ValueError("Missing segments.")

            for segment in segments:
                if segment.get("type") not in (
                    "dialogue",
                    "narration"
                ):
                    raise ValueError("Invalid segment type.")

                if not isinstance(segment.get("text"), str):
                    raise ValueError("Invalid segment text.")

            return {
                "segments": segments,
                "raw": raw_response,
                "valid": True
            }

        except (json.JSONDecodeError, ValueError, AttributeError):
            return {
                "segments": [],
                "raw": raw_response,
                "valid": False
            }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--checkpoint",
        default="checkpoints/roleplay-space-model.pt"
    )

    parser.add_argument(
        "--character",
        default="Mira"
    )

    parser.add_argument(
        "--message",
        default="Hey! How have you been?"
    )

    parser.add_argument(
        "--mode",
        choices=["strict", "immersive"],
        default="immersive"
    )

    args = parser.parse_args()

    engine = RoleplayInference(args.checkpoint)

    response = engine.generate(
        character={
            "name": args.character,
            "description": "A friendly, slightly sarcastic character."
        },
        mode=args.mode,
        conversation=[
            {
                "role": "user",
                "text": args.message
            }
        ]
    )

    print(json.dumps(response, indent=2, ensure_ascii=False))
