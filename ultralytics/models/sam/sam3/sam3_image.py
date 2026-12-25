# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved

from __future__ import annotations

import torch

from ultralytics.utils.ops import xywh2xyxy

from ..modules.sam import SAM2Model
from .geometry_encoders import Prompt
from .vl_combiner import SAM3VLBackbone


class SAM3SemanticModel(torch.nn.Module):
    """SAM3 model for semantic segmentation with vision-language backbone."""

    mask_threshold: float = 0.0
    # Max text prompts per grounding pass; each prompt is a batch item, so VRAM scales linearly with the count
    max_text_batch: int = 16

    def __init__(
        self,
        backbone: SAM3VLBackbone,
        transformer,
        input_geometry_encoder,
        dot_prod_scoring,
        segmentation_head=None,
    ):
        """Initialize the SAM3SemanticModel."""
        super().__init__()
        self.backbone = backbone
        self.geometry_encoder = input_geometry_encoder
        self.transformer = transformer
        self.num_feature_levels = 1  # read by SAM2Model._prepare_backbone_features
        self.segmentation_head = segmentation_head
        self.dot_prod_scoring = dot_prod_scoring

        self.text_embeddings = {}
        self.names = []

    def forward_grounding(
        self, backbone_out: dict[str, torch.Tensor], text_ids: torch.Tensor, geometric_prompt: Prompt | None = None
    ):
        """Run grounding (detection + segmentation) on backbone features for the given text prompts.

        Args:
            backbone_out (dict[str, torch.Tensor]): Image backbone outputs with "backbone_fpn" and "vision_pos_enc".
            text_ids (torch.Tensor): Indices of the text prompts (from set_classes) to ground, one per batch item.
            geometric_prompt (Prompt | None): Optional box prompts, batched to match text_ids.

        Returns:
            (dict): Outputs including "pred_logits", "pred_boxes" (normalized CxCyWH), "pred_boxes_xyxy",
                "presence_logit_dec", and, when a segmentation head is present, "pred_masks" and "semantic_seg".
        """
        if len(text_ids) > self.max_text_batch and (
            geometric_prompt is None or geometric_prompt.box_embeddings.shape[0] == 0
        ):
            # Chunk text prompts to bound peak VRAM; prompts are independent batch items so results concatenate
            # exactly. An empty geometric prompt carries no boxes, so slicing its batch dim preserves numerics.
            outs = []
            for i in range(0, len(text_ids), self.max_text_batch):
                prompt = None
                if geometric_prompt is not None:
                    prompt = Prompt(
                        box_embeddings=geometric_prompt.box_embeddings[:, i : i + self.max_text_batch],
                        box_mask=geometric_prompt.box_mask[i : i + self.max_text_batch],
                        box_labels=geometric_prompt.box_labels[:, i : i + self.max_text_batch],
                    )
                outs.append(self.forward_grounding(backbone_out, text_ids[i : i + self.max_text_batch], prompt))
            return {
                k: torch.cat([o[k] for o in outs]) if isinstance(v, torch.Tensor) else v for k, v in outs[0].items()
            }
        backbone_out, img_feats, img_pos_embeds, vis_feat_sizes = SAM2Model._prepare_backbone_features(
            self, backbone_out, batch=len(text_ids)
        )
        backbone_out.update({k: v for k, v in self.text_embeddings.items()})
        # index text features (note that regardless of early or late fusion, the batch size of
        # `prompt` is always the number of *prompts* in the encoder)
        prompt = backbone_out["language_features"][:, text_ids]
        prompt_mask = backbone_out["language_mask"][text_ids]
        if geometric_prompt is not None:
            with torch.profiler.record_function("SAM3Image._encode_prompt"):
                geo_prompt, geo_mask = self.geometry_encoder(
                    geo_prompt=geometric_prompt,
                    img_feats=img_feats,
                    img_sizes=vis_feat_sizes,
                    img_pos_embeds=img_pos_embeds,
                )
            prompt = torch.cat([prompt, geo_prompt], dim=0)
            prompt_mask = torch.cat([prompt_mask, geo_mask], dim=1)

        # Run the encoder
        with torch.profiler.record_function("SAM3Image._run_encoder"):
            memory = self.transformer.encoder(img_feats[-1], img_pos_embeds[-1], prompt, prompt_mask)

        # Run the decoder
        with torch.profiler.record_function("SAM3Image._run_decoder"):
            queries, boxes, presence_logits = self.transformer.decoder(
                memory, img_pos_embeds[-1], vis_feat_sizes[-1], prompt, prompt_mask
            )
            out = {
                "backbone_out": backbone_out,
                "presence_logit_dec": presence_logits,
                "pred_logits": self.dot_prod_scoring(queries, prompt, prompt_mask),
                "pred_boxes": boxes,
                "pred_boxes_xyxy": xywh2xyxy(boxes),
            }

        # Run segmentation heads
        if self.segmentation_head is not None:
            with torch.profiler.record_function("SAM3Image._run_segmentation_heads"):
                out.update(self.segmentation_head(backbone_out["backbone_fpn"], queries, memory, prompt, prompt_mask))
        return out

    def set_classes(self, text: list[str]):
        """Set the text embeddings for the given class names."""
        self.text_embeddings = self.backbone.forward_text(text)
        self.names = text

    def set_imgsz(self, imgsz: tuple[int, int]):
        """Set the image size for the model."""
        self.backbone.set_imgsz(imgsz)
