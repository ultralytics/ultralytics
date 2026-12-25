# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from ultralytics.nn.modules.transformer import MLP


class MaskPredictor(nn.Module):
    """Predicts masks from object queries and pixel embeddings."""

    def __init__(self, hidden_dim, mask_dim):
        """Initialize the MaskPredictor."""
        super().__init__()
        self.mask_embed = MLP(hidden_dim, hidden_dim, mask_dim, 3)

    def forward(self, obj_queries, pixel_embed):
        """Predict masks from object queries and pixel embeddings."""
        return torch.einsum("bqc,bchw->bqhw", self.mask_embed(obj_queries), pixel_embed)


class PixelDecoder(nn.Module):
    """Pixel decoder module that upsamples backbone features."""

    def __init__(
        self,
        hidden_dim,
        num_upsampling_stages,
        interpolation_mode="nearest",
        compile_mode=None,
    ):
        """Initialize the PixelDecoder."""
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_upsampling_stages = num_upsampling_stages
        self.interpolation_mode = interpolation_mode
        conv_layers = []
        norms = []
        for _ in range(num_upsampling_stages):
            conv_layers.append(nn.Conv2d(self.hidden_dim, self.hidden_dim, 3, 1, 1))
            norms.append(nn.GroupNorm(8, self.hidden_dim))

        self.conv_layers = nn.ModuleList(conv_layers)
        self.norms = nn.ModuleList(norms)
        self.out_dim = self.conv_layers[-1].out_channels
        if compile_mode is not None:
            self.forward = torch.compile(self.forward, mode=compile_mode, dynamic=True, fullgraph=True)
            # Needed to make checkpointing happy. But we don't know if the module is checkpointed, so we disable it by default.
            torch._dynamo.config.optimize_ddp = False

    def forward(self, backbone_feats: list[torch.Tensor]):
        """Forward pass of the PixelDecoder."""
        prev_fpn = backbone_feats[-1]
        fpn_feats = backbone_feats[:-1]
        for layer_idx, bb_feat in enumerate(fpn_feats[::-1]):
            curr_fpn = bb_feat
            prev_fpn = curr_fpn + F.interpolate(prev_fpn, size=curr_fpn.shape[-2:], mode=self.interpolation_mode)
            prev_fpn = self.conv_layers[layer_idx](prev_fpn)
            prev_fpn = F.relu(self.norms[layer_idx](prev_fpn))

        return prev_fpn


class UniversalSegmentationHead(nn.Module):
    """Segmentation head that predicts both semantic and instance segmentation masks."""

    def __init__(self, hidden_dim: int, pixel_decoder: nn.Module, cross_attend_prompt: nn.Module):
        """Initialize the UniversalSegmentationHead."""
        super().__init__()
        self.pixel_decoder = pixel_decoder
        self.mask_predictor = MaskPredictor(hidden_dim, mask_dim=hidden_dim)
        self.cross_attend_prompt = cross_attend_prompt
        self.cross_attn_norm = nn.LayerNorm(hidden_dim)
        self.semantic_seg_head = nn.Conv2d(pixel_decoder.out_dim, 1, kernel_size=1)
        self.instance_seg_head = nn.Conv2d(pixel_decoder.out_dim, hidden_dim, kernel_size=1)

    def forward(
        self,
        backbone_feats: list[torch.Tensor],
        obj_queries: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        prompt: torch.Tensor,
        prompt_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Forward pass of the UniversalSegmentationHead.

        Args:
            backbone_feats (list[torch.Tensor]): Multi-level image features, each with shape (bs, C, H, W).
            obj_queries (torch.Tensor): Decoded queries with shape (bs, nq, hidden_dim).
            encoder_hidden_states (torch.Tensor): Encoded last-level image features with shape (H*W, bs, hidden_dim).
            prompt (torch.Tensor): Prompt features with shape (num_token, bs, hidden_dim).
            prompt_mask (torch.Tensor): Prompt padding mask with shape (bs, num_token), True for padding.

        Returns:
            (dict[str, torch.Tensor]): Instance logits "pred_masks" and semantic logits "semantic_seg".
        """
        tgt2 = self.cross_attn_norm(encoder_hidden_states)
        prompt = prompt.to(tgt2.dtype)
        tgt2 = self.cross_attend_prompt(tgt2, prompt, prompt, key_padding_mask=prompt_mask, need_weights=False)[0]
        encoder_hidden_states = tgt2 + encoder_hidden_states

        # Replace the last backbone level with its encoded features before upsampling
        encoder_visual_embed = encoder_hidden_states.permute(1, 2, 0).reshape(-1, *backbone_feats[-1].shape[1:])
        pixel_embed = self.pixel_decoder([*backbone_feats[:-1], encoder_visual_embed])
        return {
            "pred_masks": self.mask_predictor(obj_queries, self.instance_seg_head(pixel_embed)),
            "semantic_seg": self.semantic_seg_head(pixel_embed),
        }
