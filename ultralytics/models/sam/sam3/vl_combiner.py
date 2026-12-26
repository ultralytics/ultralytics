# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved

"""Provides utility to combine a vision backbone with a language backbone."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel

from .necks import Sam3DualViTDetNeck


class SAM3VLBackbone(nn.Module):
    """Vision-language backbone that combines a vision backbone and a language backbone without fusion.

    As such it is more of a convenience wrapper to handle the two backbones together.
    """

    def __init__(self, visual: Sam3DualViTDetNeck, text, scalp=0):
        """Initialize the backbone combiner.

        Args:
            visual (Sam3DualViTDetNeck): The vision backbone to use.
            text (nn.Module): The text encoder to use.
            scalp (int): Number of trailing (lowest-resolution) feature levels to drop from the backbone output.
        """
        super().__init__()
        self.vision_backbone = visual
        self.language_backbone = text
        self.scalp = scalp

    def _forward_neck(self, x: torch.Tensor, convs: nn.ModuleList) -> dict[str, torch.Tensor | list[torch.Tensor]]:
        """Run one neck on the trunk output, skipping its `scalp` lowest-resolution levels."""
        features, pos = self.vision_backbone.sam_forward_feature_levels(x, list(convs)[: len(convs) - self.scalp])
        return {"vision_features": features[-1], "vision_pos_enc": pos, "backbone_fpn": features}

    def forward_image(self, samples: torch.Tensor, sam2: bool = False):
        """Forward pass of the vision backbone to get SAM3 features, plus "sam2_backbone_out" features if sam2=True."""
        x = self.vision_backbone.trunk(samples)[-1]  # simpleFPN
        output = self._forward_neck(x, self.vision_backbone.convs)
        if sam2:
            output["sam2_backbone_out"] = self._forward_neck(x, self.vision_backbone.sam2_convs)
        return output

    def forward_image_sam2(self, samples: torch.Tensor):
        """Forward pass of the vision backbone to get SAM2 features only."""
        return self._forward_neck(self.vision_backbone.trunk(samples)[-1], self.vision_backbone.sam2_convs)

    def forward_text(self, captions: list[str]) -> dict[str, torch.Tensor]:
        """Encode captions into language features, masks, and token embeddings."""
        with sdpa_kernel([SDPBackend.MATH, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.FLASH_ATTENTION]):
            text_attention_mask, text_memory, text_embeds = self.language_backbone(captions)
        return {
            "language_features": text_memory,
            "language_mask": text_attention_mask,
            "language_embeds": text_embeds,  # Text embeddings before forward to the encoder
        }

    def set_imgsz(self, imgsz: list[int] | None = None):
        """Set the image size for the vision backbone."""
        imgsz = imgsz if imgsz is not None else [1008, 1008]
        self.vision_backbone.set_imgsz(imgsz)
