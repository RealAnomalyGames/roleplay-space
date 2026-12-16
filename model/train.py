
import argparse
import json
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split

from config import ModelConfig
from tokenizer import RoleplayTokenizer
from transformer import RoleplayModel
from dataset import RoleplayDataset, collate_batch


def train(args):
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    config = ModelConfig(
        max_seq_len=args.context,
        d_model=args.width,
        num_heads=args.heads,
        num_layers=args.layers,
        batch_size=args.batch_size,
        epochs=args.epochs,
        learning_rate=args.learning_rate
    )

    device = config.resolve_device()

    print("Roleplay Space Model Training")
    print("Device:", device)

    tokenizer = RoleplayTokenizer()

    dataset = RoleplayDataset(
        args.dataset,
        tokenizer,
        config.max_seq_len
    )

    if len(dataset) < 2:
        raise RuntimeError(
            "At least two valid training examples are required."
        )

    validation_size = max(1, int(len(dataset) * 0.1))
    training_size = len(dataset) - validation_size

    training_set, validation_set = random_split(
        dataset,
        [training_size, validation_size],
        generator=torch.Generator().manual_seed(args.seed)
    )

    training_loader = DataLoader(
        training_set,
        batch_size=config.batch_size,
        shuffle=True,
        collate_fn=collate_batch
    )

    validation_loader = DataLoader(
        validation_set,
        batch_size=config.batch_size,
        shuffle=False,
        collate_fn=collate_batch
    )

    model = RoleplayModel(config).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=0.01
    )

    checkpoint_dir = Path(args.output)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    tokenizer.save(checkpoint_dir / "tokenizer.json")

    print("Parameters:", sum(
        parameter.numel()
        for parameter in model.parameters()
    ))

    for epoch in range(config.epochs):
        model.train()
        total_loss = 0.0

        for inputs, labels in training_loader:
            inputs = inputs.to(device)
            labels = labels.to(device)

            optimizer.zero_grad(set_to_none=True)

            logits = model(inputs)

            loss = F.cross_entropy(
                logits[:, :-1, :].reshape(
                    -1, config.vocab_size
                ),
                labels[:, 1:].reshape(-1),
                ignore_index=-100
            )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                1.0
            )

            optimizer.step()

            total_loss += loss.item()

        average_loss = total_loss / max(1, len(training_loader))

        model.eval()
        validation_loss = 0.0

        with torch.no_grad():
            for inputs, labels in validation_loader:
                inputs = inputs.to(device)
                labels = labels.to(device)

                logits = model(inputs)

                loss = F.cross_entropy(
                    logits[:, :-1, :].reshape(
                        -1, config.vocab_size
                    ),
                    labels[:, 1:].reshape(-1),
                    ignore_index=-100
                )

                validation_loss += loss.item()

        validation_loss /= max(1, len(validation_loader))

        print(
            f"Epoch {epoch + 1}/{config.epochs} "
            f"| Training loss: {average_loss:.4f} "
            f"| Validation loss: {validation_loss:.4f}"
        )

        checkpoint = {
            "model_state": model.state_dict(),
            "config": config.__dict__,
            "epoch": epoch + 1,
            "training_loss": average_loss,
            "validation_loss": validation_loss
        }

        torch.save(
            checkpoint,
            checkpoint_dir / "latest.pt"
        )

    torch.save(
        checkpoint,
        checkpoint_dir / "roleplay-space-model.pt"
    )

    with open(
        checkpoint_dir / "model_info.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump({
            "name": "Roleplay Space Model",
            "version": "0.1.0",
            "architecture": "Decoder-only Transformer",
            "training": "From random initialization",
            "epochs": config.epochs,
            "training_examples": training_size,
            "validation_examples": validation_size
        }, file, indent=2)

    print("Training complete.")
    print("Saved model:", checkpoint_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        default="data/prepared.jsonl"
    )

    parser.add_argument(
        "--output",
        default="checkpoints"
    )

    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--context", type=int, default=512)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--layers", type=int, default=6)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)

    train(parser.parse_args())
