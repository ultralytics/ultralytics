# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved

from __future__ import annotations

from collections import OrderedDict
from typing import Callable

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint


class ResidualAttentionBlock(nn.Module):
    """Transformer block with multi-head attention, layer normalization, and MLP feed-forward network."""

    def __init__(self, d_model: int, n_head: int, mlp_ratio: float = 4.0):
        """Initialize residual attention block with configurable dimensions."""
        super().__init__()
        # Attention
        self.attn = nn.MultiheadAttention(d_model, n_head, batch_first=True)

        # LayerNorm
        self.ln_1 = nn.LayerNorm(d_model)
        self.ln_2 = nn.LayerNorm(d_model)

        # MLP
        mlp_width = int(d_model * mlp_ratio)
        self.mlp = nn.Sequential(
            OrderedDict(
                [
                    ("c_fc", nn.Linear(d_model, mlp_width)),
                    ("gelu", nn.GELU()),
                    ("c_proj", nn.Linear(mlp_width, d_model)),
                ]
            )
        )

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        """Apply masked residual self-attention and MLP with pre-layer normalization."""
        q = self.ln_1(x)
        x = x + self.attn(q, q, q, need_weights=False, attn_mask=attn_mask.to(q.dtype))[0]
        return x + self.mlp(self.ln_2(x))


class Transformer(nn.Module):
    """Stack of residual attention blocks forming a transformer encoder with optional gradient checkpointing."""

    def __init__(
        self,
        width: int,
        layers: int,
        heads: int,
        use_act_checkpoint: bool = False,
    ):
        """Initialize transformer with configurable depth, width, and optional checkpointing."""
        super().__init__()
        self.width = width
        self.layers = layers
        self.grad_checkpointing = use_act_checkpoint
        self.resblocks = nn.ModuleList([ResidualAttentionBlock(width, heads) for _ in range(layers)])

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        """Process input through all transformer blocks with optional gradient checkpointing during training."""
        for r in self.resblocks:
            if self.grad_checkpointing and self.training:
                x = checkpoint(r, x, attn_mask, use_reentrant=False)
            else:
                x = r(x, attn_mask=attn_mask)
        return x


class TextTransformer(nn.Module):
    """Text transformer encoder with causal masking."""

    def __init__(
        self,
        context_length: int = 77,
        vocab_size: int = 49408,
        width: int = 512,
        heads: int = 8,
        layers: int = 12,
        output_dim: int = 512,
        use_act_checkpoint: bool = False,
    ):
        """Initialize text transformer with embedding layers and transformer blocks."""
        super().__init__()
        self.num_pos = self.context_length = context_length
        self.vocab_size = vocab_size
        self.width = width
        self.output_dim = output_dim
        self.heads = heads

        self.token_embedding = nn.Embedding(self.vocab_size, width)
        self.positional_embedding = nn.Parameter(torch.empty(self.num_pos, width))
        self.transformer = Transformer(
            width=width,
            layers=layers,
            heads=heads,
            use_act_checkpoint=use_act_checkpoint,
        )
        self.ln_final = nn.LayerNorm(width)
        self.register_buffer("attn_mask", self.build_causal_mask(), persistent=False)
        # Unused pooled-output projection, kept so the model matches the pretrained checkpoint keys
        self.text_projection = nn.Parameter(torch.empty(width, output_dim))

    def build_causal_mask(self) -> torch.Tensor:
        """Create a causal attention mask to prevent attention to future tokens."""
        # lazily create causal attention mask, with full attention between the tokens
        # pytorch uses additive attention mask; fill with -inf
        mask = torch.empty(self.num_pos, self.num_pos)
        mask.fill_(float("-inf"))
        mask.triu_(1)  # zero out the lower diagonal
        return mask

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode token embeddings with shape (batch_size, seq_len, width) into token features of the same shape."""
        seq_len = x.shape[1]
        x = x + self.positional_embedding[:seq_len]
        return self.ln_final(self.transformer(x, attn_mask=self.attn_mask[:seq_len, :seq_len]))


class VETextEncoder(nn.Module):
    """Text encoder for Vision Encoder (VE) models, combining a text transformer and a linear resizer."""

    def __init__(
        self,
        d_model: int,
        tokenizer: Callable,
        width: int = 1024,
        heads: int = 16,
        layers: int = 24,
        context_length: int = 32,
        vocab_size: int = 49408,
        use_act_checkpoint: bool = True,
    ):
        """Initialize VE text encoder with a text transformer and a linear resizer to match decoder dimensions."""
        super().__init__()
        self.context_length = context_length
        self.tokenizer = tokenizer

        self.encoder = TextTransformer(
            context_length=self.context_length,
            vocab_size=vocab_size,
            width=width,
            heads=heads,
            layers=layers,
            use_act_checkpoint=use_act_checkpoint,
        )
        self.resizer = nn.Linear(self.encoder.width, d_model)

    def forward(self, text: list[str]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Tokenize and encode text prompts, resizing the features to match decoder dimensions.

        Args:
            text (list[str]): Raw text prompts.

        Returns:
            text_attention_mask (torch.Tensor): Padding mask with shape (B, seq_len), True for padding tokens.
            text_memory_resized (torch.Tensor): Encoded text features with shape (seq_len, B, d_model).
            inputs_embeds (torch.Tensor): Token embeddings with shape (seq_len, B, width).
        """
        tokenized = self.tokenizer(text, context_length=self.context_length).to(self.resizer.weight.device)
        inputs_embeds = self.encoder.token_embedding(tokenized)  # [b, seq_len, width]
        text_memory = self.encoder(inputs_embeds).transpose(0, 1)  # pytorch's attention expects sequence first
        return tokenized == 0, self.resizer(text_memory), inputs_embeds.transpose(0, 1)
