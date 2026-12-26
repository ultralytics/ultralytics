# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved
# Based on https://github.com/IDEA-Research/GroundingDINO
from __future__ import annotations

import torch
from torch import nn

from ultralytics.nn.modules.utils import _get_clones

from ..modules.memory_attention import MemoryAttentionLayer


class TransformerEncoderLayer(MemoryAttentionLayer):
    """Pre-norm transformer encoder layer that performs self-attention followed by cross-attention.

    This layer was previously called TransformerDecoderLayer but was renamed to better reflect its role in the
    architecture. It processes input sequences through self-attention and then cross-attention with another input
    (typically image features), with optional positional encoding at different stages of the attention mechanism.
    """

    def __init__(
        self,
        d_model: int,
        dim_feedforward: int,
        dropout: float,
        pos_enc_at_attn: bool,
        pos_enc_at_cross_attn_keys: bool,
        pos_enc_at_cross_attn_queries: bool,
        self_attention: nn.Module | None = None,
        cross_attention: nn.Module | None = None,
    ):
        """Initialize a transformer encoder layer.

        Args:
            d_model (int): Model dimension/hidden size.
            dim_feedforward (int): Dimension of the feedforward network.
            dropout (float): Dropout probability.
            pos_enc_at_attn (bool): Whether to add positional encodings at self-attention.
            pos_enc_at_cross_attn_keys (bool): Whether to add positional encodings to keys in cross-attention.
            pos_enc_at_cross_attn_queries (bool): Whether to add positional encodings to queries in cross-attention.
            self_attention (nn.Module | None): Self-attention module. If None, a default 8-head, 256-dim
                nn.MultiheadAttention is used.
            cross_attention (nn.Module | None): Cross-attention module for attending to prompt/memory features. If None,
                a default 8-head, 256-dim nn.MultiheadAttention is used.
        """
        super().__init__(
            d_model=d_model,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            pos_enc_at_attn=pos_enc_at_attn,
            pos_enc_at_cross_attn_keys=pos_enc_at_cross_attn_keys,
            pos_enc_at_cross_attn_queries=pos_enc_at_cross_attn_queries,
            self_attn=self_attention or nn.MultiheadAttention(num_heads=8, dropout=0.1, embed_dim=256),
            cross_attn=cross_attention or nn.MultiheadAttention(num_heads=8, dropout=0.1, embed_dim=256),
        )

    def forward(
        self,
        tgt: torch.Tensor,
        memory: torch.Tensor,
        tgt_key_padding_mask: torch.Tensor | None = None,
        memory_key_padding_mask: torch.Tensor | None = None,
        pos: torch.Tensor | None = None,
        query_pos: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Forward pass for the transformer encoder layer.

        Args:
            tgt (torch.Tensor): Input tensor to be processed.
            memory (torch.Tensor): Memory tensor (e.g., prompt features) for cross-attention.
            tgt_key_padding_mask (torch.Tensor | None): Key padding mask for self-attention.
            memory_key_padding_mask (torch.Tensor | None): Key padding mask for cross-attention.
            pos (torch.Tensor | None): Positional encoding for memory.
            query_pos (torch.Tensor | None): Positional encoding for query.

        Returns:
            (torch.Tensor): Processed tensor after self-attention, cross-attention, and feedforward network.
        """
        tgt2 = self.norm1(tgt).contiguous()
        q = k = tgt2 + query_pos if self.pos_enc_at_attn else tgt2
        tgt2 = self.self_attn(q, k, value=tgt2, key_padding_mask=tgt_key_padding_mask, need_weights=False)[0]
        tgt = tgt + self.dropout1(tgt2)
        tgt2 = self.norm2(tgt)
        memory = memory.to(tgt2.dtype).contiguous()
        tgt2 = self.cross_attn_image(
            query=tgt2 + query_pos if self.pos_enc_at_cross_attn_queries else tgt2,
            key=memory + pos if self.pos_enc_at_cross_attn_keys else memory,
            value=memory,
            key_padding_mask=memory_key_padding_mask,
            need_weights=False,
        )[0]
        tgt = tgt + self.dropout2(tgt2)
        tgt2 = self.linear2(self.dropout(self.activation(self.linear1(self.norm3(tgt)))))
        return tgt + self.dropout3(tgt2)


class TransformerEncoderFusion(nn.Module):
    """Transformer encoder that fuses prompt features into single-level image features.

    Args:
        layer (nn.Module): The batch-first encoder layer to be stacked multiple times.
        num_layers (int): Number of encoder layers to stack.
    """

    def __init__(self, layer: nn.Module, num_layers: int):
        """Initialize the transformer encoder with text-image fusion."""
        super().__init__()
        self.layers = _get_clones(layer, num_layers)

    def forward(
        self,
        src: torch.Tensor,
        src_pos: torch.Tensor,
        prompt: torch.Tensor,
        prompt_key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Fuse image features with prompt features through the transformer encoder.

        Args:
            src (torch.Tensor): Image features with shape (H*W, bs, d_model).
            src_pos (torch.Tensor): Positional embeddings matching src.
            prompt (torch.Tensor): Prompt features with shape (seq_len, bs, d_model).
            prompt_key_padding_mask (torch.Tensor | None): Padding mask for prompt with shape (bs, seq_len), where True
                marks padding.

        Returns:
            (torch.Tensor): Fused image features with shape (H*W, bs, d_model).
        """
        output, src_pos, prompt = (x.transpose(0, 1) for x in (src, src_pos, prompt))  # seq-first to batch-first
        for layer in self.layers:
            output = layer(output, prompt, memory_key_padding_mask=prompt_key_padding_mask, query_pos=src_pos)
        return output.transpose(0, 1)
