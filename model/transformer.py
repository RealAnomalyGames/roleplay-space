
import torch
import torch.nn as nn
from torch.nn import functional as F


class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.num_heads = config.num_heads
        self.head_dim = config.head_dim

        self.qkv = nn.Linear(config.d_model, config.d_model * 3)
        self.projection = nn.Linear(config.d_model, config.d_model)

        self.dropout = nn.Dropout(config.dropout)

        self.register_buffer(
            "mask",
            torch.tril(
                torch.ones(config.max_seq_len, config.max_seq_len)
            ).view(1, 1, config.max_seq_len, config.max_seq_len)
        )

    def forward(self, x):
        batch, length, channels = x.shape

        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)

        q = q.view(
            batch, length, self.num_heads, self.head_dim
        ).transpose(1, 2)

        k = k.view(
            batch, length, self.num_heads, self.head_dim
        ).transpose(1, 2)

        v = v.view(
            batch, length, self.num_heads, self.head_dim
        ).transpose(1, 2)

        scores = (q @ k.transpose(-2, -1)) / (self.head_dim ** 0.5)

        scores = scores.masked_fill(
            self.mask[:, :, :length, :length] == 0,
            float("-inf")
        )

        weights = F.softmax(scores, dim=-1)
        weights = self.dropout(weights)

        output = weights @ v

        output = output.transpose(1, 2).contiguous()
        output = output.view(batch, length, channels)

        return self.projection(output)


class FeedForward(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(config.d_model, config.d_model * 4),
            nn.GELU(),
            nn.Linear(config.d_model * 4, config.d_model),
            nn.Dropout(config.dropout)
        )

    def forward(self, x):
        return self.network(x)


class TransformerBlock(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.norm1 = nn.LayerNorm(config.d_model)
        self.attention = CausalSelfAttention(config)

        self.norm2 = nn.LayerNorm(config.d_model)
        self.feed_forward = FeedForward(config)

    def forward(self, x):
        x = x + self.attention(self.norm1(x))
        x = x + self.feed_forward(self.norm2(x))
        return x


class RoleplayModel(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.config = config

        self.token_embedding = nn.Embedding(
            config.vocab_size,
            config.d_model
        )

        self.position_embedding = nn.Embedding(
            config.max_seq_len,
            config.d_model
        )

        self.blocks = nn.Sequential(*[
            TransformerBlock(config)
            for _ in range(config.num_layers)
        ])

        self.final_norm = nn.LayerNorm(config.d_model)

        self.output = nn.Linear(
            config.d_model,
            config.vocab_size,
            bias=False
        )

        self.output.weight = self.token_embedding.weight

        self.apply(self._initialize_weights)

    def _initialize_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

            if module.bias is not None:
                nn.init.zeros_(module.bias)

        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, input_ids):
        batch, length = input_ids.shape

        if length > self.config.max_seq_len:
            raise ValueError("Input exceeds maximum sequence length.")

        positions = torch.arange(
            length,
            device=input_ids.device
        )

        x = (
            self.token_embedding(input_ids)
            + self.position_embedding(positions)
        )

        x = self.blocks(x)
        x = self.final_norm(x)

        return self.output(x)

    @torch.no_grad()
    def generate(
        self,
        input_ids,
        max_new_tokens=256,
        temperature=0.8,
        top_k=40
    ):
        self.eval()

        for _ in range(max_new_tokens):
            context = input_ids[:, -self.config.max_seq_len:]

            logits = self(context)
            logits = logits[:, -1, :]

            if temperature <= 0:
                raise ValueError("Temperature must be greater than zero.")

            logits = logits / temperature

            if top_k is not None:
                values, _ = torch.topk(
                    logits,
                    min(top_k, logits.size(-1))
                )

                threshold = values[:, [-1]]
                logits[logits < threshold] = float("-inf")

            probabilities = F.softmax(logits, dim=-1)

            next_token = torch.multinomial(
                probabilities,
                num_samples=1
            )

            input_ids = torch.cat(
                (input_ids, next_token),
                dim=1
            )

            if next_token.item() == 2:
                break

        return input_ids
