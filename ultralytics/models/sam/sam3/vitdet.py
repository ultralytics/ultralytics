# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved

"""ViTDet backbone adapted from Detectron2.

This module implements a Vision Transformer (ViT) backbone for object detection.

Rope embedding code adopted from:
1. https://github.com/meta-llama/codellama/blob/main/llama/model.py
2. https://github.com/naver-ai/rope-vit
3. https://github.com/lucidrains/rotary-embedding-torch
"""

from __future__ import annotations

from functools import partial
from typing import Callable

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils import checkpoint

from ultralytics.models.sam.modules.blocks import PatchEmbed
from ultralytics.models.sam.modules.utils import (
    apply_rotary_enc,
    compute_axial_cis,
    get_abs_pos,
    window_partition,
    window_unpartition,
)
from ultralytics.utils.checks import check_requirements


class Attention(nn.Module):
    """Multi-head Attention block with 2d-rope."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        input_size: tuple[int, int],
        rope_pt_size: tuple[int, int],
        qkv_bias: bool = True,
        rope_theta: float = 10000.0,
        rope_interp: bool = False,
    ):
        """Initialize the attention block.

        Args:
            dim (int): Number of input channels.
            num_heads (int): Number of attention heads.
            input_size (tuple[int, int]): Input resolution for calculating the rope size.
            rope_pt_size (tuple[int, int]): Size of rope in previous stage of training, needed for interpolation.
            qkv_bias (bool): If True, add a learnable bias to query, key, value.
            rope_theta (float): Control frequencies of rope.
            rope_interp (bool): Whether to interpolate (or extrapolate) rope to match input size.
        """
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)
        self.rope_theta = rope_theta
        self.rope_pt_size = rope_pt_size
        self.rope_interp = rope_interp
        self._setup_rope_freqs(input_size)

    def _setup_rope_freqs(self, input_size: tuple[int, int]) -> None:
        """Set up 2d-rope frequencies."""
        freqs_cis = compute_axial_cis(
            dim=self.head_dim,
            theta=self.rope_theta,
            end_x=input_size[0],
            end_y=input_size[1],
            scale_pos=self.rope_pt_size[0] / input_size[0] if self.rope_interp else 1.0,
        )
        self.freqs_cis = freqs_cis.to(self.qkv.weight.device)

    def _apply(self, fn, *args, **kwargs):
        """Keep complex RoPE frequencies on the module device without casting their dtype."""
        super()._apply(fn, *args, **kwargs)
        self.freqs_cis = self.freqs_cis.to(self.qkv.weight.device)
        return self

    def forward(self, x: Tensor) -> Tensor:
        """Forward pass of attention block."""
        B, H, W, _ = x.shape
        # q, k, v with shape (B, nHead, H*W, C)
        q, k, v = self.qkv(x).reshape(B, H * W, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4).unbind(0)
        q, k = apply_rotary_enc(q, k, freqs_cis=self.freqs_cis)
        x = F.scaled_dot_product_attention(q, k, v)
        return self.proj(x.permute(0, 2, 1, 3).reshape(B, H, W, -1))


class Block(nn.Module):
    """Transformer block with support for window attention."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        drop_path: float = 0.0,
        norm_layer: Callable[..., nn.Module] = nn.LayerNorm,
        act_layer: Callable[..., nn.Module] = nn.GELU,
        window_size: int = 0,
        input_size: tuple[int, int] | None = None,
        rope_pt_size: tuple[int, int] | None = None,
        rope_interp: bool = False,
        dropout: float = 0.0,
    ):
        """Initialize the transformer block.

        Args:
            dim (int): Number of input channels.
            num_heads (int): Number of attention heads in each ViT block.
            mlp_ratio (float): Ratio of mlp hidden dim to embedding dim.
            qkv_bias (bool): If True, add a learnable bias to query, key, value.
            drop_path (float): Stochastic depth rate.
            norm_layer (Callable): Normalization layer constructor.
            act_layer (Callable): Activation layer constructor.
            window_size (int): Window size for window attention blocks. If it equals 0, then not use window attention.
            input_size (tuple[int, int] | None): Input resolution for calculating the rope size.
            rope_pt_size (tuple[int, int] | None): Size of rope in previous stage of training, needed for interpolation
                or tiling.
            rope_interp (bool): Whether to interpolate (or extrapolate) rope to match target input size, expected to
                specify source size as rope_pt_size.
            dropout (float): Dropout rate.
        """
        super().__init__()

        check_requirements("timm")
        from timm.layers import DropPath, Mlp

        self.norm1 = norm_layer(dim)
        self.attn = Attention(
            dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            input_size=input_size if window_size == 0 else (window_size, window_size),
            rope_pt_size=rope_pt_size,
            rope_interp=rope_interp,
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

        self.norm2 = norm_layer(dim)
        self.mlp = Mlp(
            in_features=dim,
            hidden_features=int(dim * mlp_ratio),
            act_layer=act_layer,
            drop=(dropout, 0.0),
        )
        self.dropout = nn.Dropout(dropout)
        self.window_size = window_size

    def forward(self, x: Tensor) -> Tensor:
        """Forward pass of the transformer block."""
        shortcut = x
        x = self.norm1(x)
        # Window partition
        if self.window_size > 0:
            H, W = x.shape[1], x.shape[2]
            x, pad_hw = window_partition(x, self.window_size)

        x = self.attn(x)
        # Reverse window partition
        if self.window_size > 0:
            x = window_unpartition(x, self.window_size, pad_hw, (H, W))

        x = shortcut + self.dropout(self.drop_path(x))
        x = x + self.dropout(self.drop_path(self.mlp(self.norm2(x))))

        return x


class ViT(nn.Module):
    """Vision Transformer (ViT) backbone from ViTDet.

    Implements the backbone from "Exploring Plain Vision Transformer Backbones for Object Detection",
    https://arxiv.org/abs/2203.16527.
    """

    def __init__(
        self,
        img_size: int = 1024,
        patch_size: int = 16,
        in_chans: int = 3,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        drop_path_rate: float = 0.0,
        norm_layer: Callable[..., nn.Module] | str = "LayerNorm",
        act_layer: Callable[..., nn.Module] = nn.GELU,
        window_size: int = 14,
        global_att_blocks: tuple[int, ...] = (2, 5, 8, 11),
        rope_pt_size: int | None = None,
        use_interp_rope: bool = False,
        pretrain_img_size: int = 224,
        dropout: float = 0.0,
        ln_pre: bool = False,
        bias_patch_embed: bool = True,
        compile_mode: str | None = None,
        use_act_checkpoint: bool = True,
    ):
        """Initialize the ViT backbone.

        Args:
            img_size (int): Input image size. Only relevant for rope.
            patch_size (int): Patch size.
            in_chans (int): Number of input image channels.
            embed_dim (int): Patch embedding dimension.
            depth (int): Depth of ViT.
            num_heads (int): Number of attention heads in each ViT block.
            mlp_ratio (float): Ratio of mlp hidden dim to embedding dim.
            qkv_bias (bool): If True, add a learnable bias to query, key, value.
            drop_path_rate (float): Stochastic depth rate.
            norm_layer (Callable | str): Normalization layer constructor or name.
            act_layer (Callable): Activation layer constructor.
            window_size (int): Window size for window attention blocks.
            global_att_blocks (tuple[int, ...]): Indexes for blocks using global attention (other blocks use window
                attention).
            rope_pt_size (int | None): Size of rope in previous stage of training, needed for interpolation or tiling.
                Defaults to window_size if None.
            use_interp_rope (bool): Whether to interpolate (or extrapolate) rope to match target input size, expected to
                specify source size as rope_pt_size.
            pretrain_img_size (int): Input image size for pretraining models.
            dropout (float): Dropout rate. Applied in residual blocks of attn, mlp and inside the mlp.
            ln_pre (bool): If True, apply layer norm before transformer blocks.
            bias_patch_embed (bool): If True, use bias in conv for patch embed.
            compile_mode (str | None): Mode to compile the forward, or None to disable.
            use_act_checkpoint (bool): If True, use activation checkpointing.
        """
        super().__init__()
        if isinstance(norm_layer, str):
            norm_layer = partial(getattr(nn, norm_layer), eps=1e-5)

        self.patch_embed = PatchEmbed(
            kernel_size=(patch_size, patch_size),
            stride=(patch_size, patch_size),
            in_chans=in_chans,
            embed_dim=embed_dim,
            bias=bias_patch_embed,
        )

        # Absolute positional embedding with pretrain image size, including the pretrained class token position
        self.pos_embed = nn.Parameter(torch.zeros(1, (pretrain_img_size // patch_size) ** 2 + 1, embed_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        # stochastic depth decay rule
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]

        self.patch_size = patch_size
        self.window_size = window_size
        self.blocks = nn.ModuleList()
        for i in range(depth):
            block = Block(
                dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                drop_path=dpr[i],
                norm_layer=norm_layer,
                act_layer=act_layer,
                window_size=0 if i in global_att_blocks else window_size,
                input_size=(img_size // patch_size, img_size // patch_size),
                rope_pt_size=((window_size, window_size) if rope_pt_size is None else (rope_pt_size, rope_pt_size)),
                rope_interp=use_interp_rope,
                dropout=dropout,
            )
            self.blocks.append(block)

        self.use_act_checkpoint = use_act_checkpoint
        self.channel_list = [embed_dim]
        self.ln_pre = norm_layer(embed_dim) if ln_pre else nn.Identity()

        self.apply(self._init_weights)

        if compile_mode is not None:
            self.forward = torch.compile(self.forward, mode=compile_mode, fullgraph=True)
            if self.use_act_checkpoint and self.training:
                torch._dynamo.config.optimize_ddp = False

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        """Initialize the weights."""
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Run the ViT forward pass and return its (B, C, H, W) feature map in a list."""
        x = self.patch_embed(x)

        x = x + get_abs_pos(self.pos_embed, x.shape[1:3])
        x = self.ln_pre(x)

        for blk in self.blocks:
            if self.use_act_checkpoint and self.training:
                x = checkpoint.checkpoint(blk, x, use_reentrant=False)
            else:
                x = blk(x)
        return [x.permute(0, 3, 1, 2)]

    def set_imgsz(self, imgsz: list[int] | None = None):
        """Set up rope freqs of global attention blocks for a new input image size."""
        imgsz = imgsz if imgsz is not None else [1008, 1008]
        for block in self.blocks:
            if block.window_size != 0:
                continue
            block.attn._setup_rope_freqs(input_size=(imgsz[0] // self.patch_size, imgsz[1] // self.patch_size))
