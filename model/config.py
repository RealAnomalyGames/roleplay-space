
from dataclasses import dataclass


@dataclass
class ModelConfig:
    vocab_size: int = 259
    max_seq_len: int = 512

    d_model: int = 256
    num_heads: int = 4
    num_layers: int = 6
    dropout: float = 0.1

    learning_rate: float = 3e-4
    batch_size: int = 8
    epochs: int = 20

    device: str = "auto"

    @property
    def head_dim(self):
        return self.d_model // self.num_heads

    def resolve_device(self):
        import torch

        if self.device != "auto":
            return self.device

        if torch.cuda.is_available():
            return "cuda"

        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"

        return "cpu"
