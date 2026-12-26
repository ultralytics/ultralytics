# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved
"""Transformer decoder for SAM3 with iterative box refinement and a presence token."""

from __future__ import annotations

import torch
from torch import nn

from ultralytics.nn.modules.transformer import MLP
from ultralytics.nn.modules.utils import _get_clones, inverse_sigmoid
from ultralytics.utils.ops import xywh2xyxy

from .model_misc import gen_sineembed_for_position


class TransformerDecoderLayer(nn.Module):
    """TransformerDecoderLayer is made up of self-attn, text and image cross-attn, and feedforward network (FFN)."""

    def __init__(
        self,
        d_model: int,
        dim_feedforward: int,
        dropout: float,
        cross_attention: nn.Module,
        n_heads: int,
    ):
        """Initialize the TransformerDecoderLayer."""
        super().__init__()
        # cross attention
        self.cross_attn = cross_attention
        self.dropout1 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)

        # cross attention text
        self.ca_text = nn.MultiheadAttention(d_model, n_heads, dropout=dropout)
        self.catext_dropout = nn.Dropout(dropout)
        self.catext_norm = nn.LayerNorm(d_model)

        # self attention
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)

        # ffn
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.activation = nn.ReLU()
        self.dropout3 = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.dropout4 = nn.Dropout(dropout)
        self.norm3 = nn.LayerNorm(d_model)

    def forward(
        self,
        tgt: torch.Tensor,
        tgt_query_pos: torch.Tensor,
        presence_token: torch.Tensor,
        memory_text: torch.Tensor,
        text_attention_mask: torch.Tensor,
        memory: torch.Tensor,
        memory_pos: torch.Tensor,
        cross_attn_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply self-attention, text cross-attention, image cross-attention, and the FFN to the queries.

        Args:
            tgt (torch.Tensor): Queries with shape (nq, bs, d_model).
            tgt_query_pos (torch.Tensor): Positional encoding of the queries with shape (nq, bs, d_model).
            presence_token (torch.Tensor): Presence token with shape (1, bs, d_model).
            memory_text (torch.Tensor): Prompt features with shape (num_token, bs, d_model).
            text_attention_mask (torch.Tensor): Prompt padding mask with shape (bs, num_token), True for padding.
            memory (torch.Tensor): Image features with shape (hw, bs, d_model).
            memory_pos (torch.Tensor): Positional encoding matching memory.
            cross_attn_mask (torch.Tensor): Image cross-attention bias with shape (bs*n_heads, nq, hw).

        Returns:
            tgt (torch.Tensor): Updated queries with shape (nq, bs, d_model).
            presence_token (torch.Tensor): Updated presence token with shape (1, bs, d_model).
        """
        # The presence token joins the queries with no positional encoding and an unbiased view of the image
        tgt = torch.cat([presence_token, tgt], dim=0)
        tgt_query_pos = torch.cat([torch.zeros_like(presence_token), tgt_query_pos], dim=0).to(tgt.dtype)
        cross_attn_mask = torch.cat([torch.zeros_like(cross_attn_mask[:, :1]), cross_attn_mask], dim=1)

        # Self attention
        q = k = tgt + tgt_query_pos
        tgt = self.norm2(tgt + self.dropout2(self.self_attn(q, k, tgt, need_weights=False)[0]))

        # Cross attention to text
        memory_text = memory_text.to(tgt.dtype)
        tgt2 = self.ca_text(
            tgt + tgt_query_pos, memory_text, memory_text, key_padding_mask=text_attention_mask, need_weights=False
        )[0]
        tgt = self.catext_norm(tgt + self.catext_dropout(tgt2))

        # Cross attention to image
        tgt2 = self.cross_attn(
            tgt + tgt_query_pos, memory + memory_pos, memory, attn_mask=cross_attn_mask, need_weights=False
        )[0]
        tgt = self.norm1(tgt + self.dropout1(tgt2)).to(memory.dtype)

        # ffn
        tgt = self.norm3(tgt + self.dropout4(self.linear2(self.dropout3(self.activation(self.linear1(tgt))))))
        return tgt[1:], tgt[:1]


class TransformerDecoder(nn.Module):
    """Transformer decoder with iterative box refinement, log-scale box-relative position bias and a presence token."""

    def __init__(self, d_model: int, layer: nn.Module, num_layers: int, num_queries: int):
        """Initialize the TransformerDecoder."""
        super().__init__()
        self.d_model = d_model
        self.layers = _get_clones(layer, num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.query_embed = nn.Embedding(num_queries, d_model)
        self.reference_points = nn.Embedding(num_queries, 4)
        self.ref_point_head = MLP(2 * d_model, d_model, d_model, 2)

        self.bbox_embed = MLP(d_model, d_model, 4, 3)
        nn.init.constant_(self.bbox_embed.layers[-1].weight.data, 0)
        nn.init.constant_(self.bbox_embed.layers[-1].bias.data, 0)

        nheads = layer.cross_attn.num_heads
        self.boxRPB_embed_x = MLP(2, d_model, nheads, 2)
        self.boxRPB_embed_y = MLP(2, d_model, nheads, 2)

        self.presence_token = nn.Embedding(1, d_model)
        self.presence_token_head = MLP(d_model, d_model, 1, 3)
        self.presence_token_out_norm = nn.LayerNorm(d_model)

    def _get_rpb_matrix(self, reference_boxes: torch.Tensor, feat_size: tuple[int, int]) -> torch.Tensor:
        """Get the log-scale box-relative position bias with shape (bs*n_heads, num_queries, H*W)."""
        H, W = feat_size
        boxes_xyxy = xywh2xyxy(reference_boxes).transpose(0, 1)[:, :, None]  # bs, num_queries, 1, 4
        coords_h = torch.arange(H, device=reference_boxes.device, dtype=reference_boxes.dtype) / H
        coords_w = torch.arange(W, device=reference_boxes.device, dtype=reference_boxes.dtype) / W

        def log_scale(deltas: torch.Tensor) -> torch.Tensor:
            """Compress deltas, normalized to (-8, 8), to a signed log scale."""
            deltas = deltas * 8
            return torch.sign(deltas) * torch.log2(torch.abs(deltas) + 1.0) / 3.0  # log2(8)

        deltas_x = self.boxRPB_embed_x(log_scale(coords_w[:, None] - boxes_xyxy[..., 0::2]))  # bs, nq, W, n_heads
        deltas_y = self.boxRPB_embed_y(log_scale(coords_h[:, None] - boxes_xyxy[..., 1::2]))  # bs, nq, H, n_heads
        bias = deltas_y.unsqueeze(3) + deltas_x.unsqueeze(2)  # bs, nq, H, W, n_heads
        return bias.flatten(2, 3).permute(0, 3, 1, 2).flatten(0, 1)

    def forward(
        self,
        memory: torch.Tensor,
        pos: torch.Tensor,
        feat_size: tuple[int, int],
        memory_text: torch.Tensor,
        text_attention_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Decode the object queries against image and prompt features with iterative box refinement.

        Args:
            memory (torch.Tensor): Image features with shape (H*W, bs, d_model).
            pos (torch.Tensor): Positional encoding matching memory.
            feat_size (tuple[int, int]): Spatial size (H, W) of memory.
            memory_text (torch.Tensor): Prompt features with shape (num_token, bs, d_model).
            text_attention_mask (torch.Tensor): Prompt padding mask with shape (bs, num_token), True for padding.

        Returns:
            queries (torch.Tensor): Normalized query features with shape (bs, nq, d_model).
            boxes (torch.Tensor): Refined boxes in normalized (cx, cy, w, h) format with shape (bs, nq, 4).
            presence_logits (torch.Tensor): Presence logits with shape (bs, 1).
        """
        bs = memory.shape[1]
        output = self.query_embed.weight.unsqueeze(1).repeat(1, bs, 1)
        presence = self.presence_token.weight[None].expand(1, bs, -1)
        boxes = self.reference_points.weight.unsqueeze(1).repeat(1, bs, 1).sigmoid()
        for i, layer in enumerate(self.layers):
            if i:
                boxes = boxes.detach()
            output, presence = layer(
                tgt=output,
                tgt_query_pos=self.ref_point_head(gen_sineembed_for_position(boxes, self.d_model)),
                presence_token=presence,
                memory_text=memory_text,
                text_attention_mask=text_attention_mask,
                memory=memory,
                memory_pos=pos,
                cross_attn_mask=self._get_rpb_matrix(boxes, feat_size),
            )
            queries = self.norm(output)
            boxes = (inverse_sigmoid(boxes) + self.bbox_embed(queries)).sigmoid()

        presence_logits = self.presence_token_head(self.presence_token_out_norm(presence)).squeeze(-1)
        return queries.transpose(0, 1), boxes.transpose(0, 1), presence_logits.clamp(-10.0, 10.0).transpose(0, 1)
