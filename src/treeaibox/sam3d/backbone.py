"""
sam2_3d_backbone.py
===================

Surgical 2D -> 3D adaptation of the SAM 2.1 image encoder (Hiera trunk + FPN
neck), mirroring exactly what was done to turn the 2D SegFormer into the 3D
`vox3DSegFormer`.  The 2D ops are replaced by their volumetric counterparts:

    nn.Conv2d            -> nn.Conv3d
    nn.MaxPool2d         -> nn.MaxPool3d
    2D window partition  -> 3D window partition
    F.interpolate(bicubic/bilinear) -> F.interpolate(trilinear)
    (B, H, W, C) tokens  -> (B, D, H, W, C) tokens

The attention (`scaled_dot_product_attention`), the MLP and the LayerNorms are
dimension-agnostic: they operate on a flat token sequence, so they are reused
verbatim - only the number of tokens changes (D*H*W instead of H*W).

This is the encoder the TreeAIBox models were trained with (training file
`sam2_3d_backbone.py`), without the loader that warm-starts it from the 2D
SAM 2.1 checkpoint: the trained TreeAIBox checkpoints carry every weight.

Reference: Hiera (https://arxiv.org/abs/2306.00989), SAM 2 image encoder.
"""

from functools import partial
from typing import List, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint


# ---------------------------------------------------------------------------
# Small helpers kept local, so this module needs torch only.
# ---------------------------------------------------------------------------
def to_3tuple(x):
    if isinstance(x, (tuple, list)):
        assert len(x) == 3
        return tuple(x)
    return (x, x, x)


def trunc_normal_(tensor, mean=0.0, std=1.0, a=-2.0, b=2.0):
    return nn.init.trunc_normal_(tensor, mean=mean, std=std, a=a, b=b)


def drop_path(x, drop_prob: float = 0.0, training: bool = False):
    if drop_prob == 0.0 or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()
    return x.div(keep_prob) * random_tensor


class DropPath(nn.Module):
    def __init__(self, drop_prob=0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training)


class MLP(nn.Module):
    """SAM2's MLP (2 linear layers) - named `.layers` so the pretrained
    state-dict keys (`mlp.layers.0`, `mlp.layers.1`) map 1:1."""

    def __init__(self, in_dim, hidden_dim, out_dim, num_layers=2, activation=nn.GELU):
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(
            nn.Linear(n, k) for n, k in zip([in_dim] + h, h + [out_dim])
        )
        self.act = activation()

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = self.act(layer(x)) if i < self.num_layers - 1 else layer(x)
        return x


# ---------------------------------------------------------------------------
# 3D windowing (port of sam2/modeling/backbones/utils.py)
# ---------------------------------------------------------------------------
def window_partition_3d(x, window_size):
    """(B, D, H, W, C) -> (B*nwin, ws, ws, ws, C), padded if needed."""
    B, D, H, W, C = x.shape
    pad_d = (window_size - D % window_size) % window_size
    pad_h = (window_size - H % window_size) % window_size
    pad_w = (window_size - W % window_size) % window_size
    if pad_d or pad_h or pad_w:
        # F.pad order is last-dim-first: (C, W, H, D)
        x = F.pad(x, (0, 0, 0, pad_w, 0, pad_h, 0, pad_d))
    Dp, Hp, Wp = D + pad_d, H + pad_h, W + pad_w
    x = x.view(
        B,
        Dp // window_size, window_size,
        Hp // window_size, window_size,
        Wp // window_size, window_size,
        C,
    )
    windows = x.permute(0, 1, 3, 5, 2, 4, 6, 7).reshape(
        -1, window_size, window_size, window_size, C
    )
    return windows, (Dp, Hp, Wp)


def window_unpartition_3d(windows, window_size, pad_dhw, dhw):
    Dp, Hp, Wp = pad_dhw
    D, H, W = dhw
    B = windows.shape[0] // (
        Dp * Hp * Wp // window_size // window_size // window_size
    )
    x = windows.view(
        B,
        Dp // window_size, Hp // window_size, Wp // window_size,
        window_size, window_size, window_size,
        -1,
    )
    x = x.permute(0, 1, 4, 2, 5, 3, 6, 7).reshape(B, Dp, Hp, Wp, -1)
    if Dp > D or Hp > H or Wp > W:
        x = x[:, :D, :H, :W, :].contiguous()
    return x


class PatchEmbed3D(nn.Module):
    """Volumetric patch embedding (Conv3d). Named `.proj` to match SAM2."""

    def __init__(self, kernel_size=(7, 7, 7), stride=(2, 2, 2),
                 padding=(3, 3, 3), in_chans=1, embed_dim=112):
        super().__init__()
        self.proj = nn.Conv3d(in_chans, embed_dim, kernel_size=kernel_size,
                              stride=stride, padding=padding)

    def forward(self, x):
        x = self.proj(x)            # (B, C, D, H, W)
        x = x.permute(0, 2, 3, 4, 1)  # (B, D, H, W, C)
        return x


# ---------------------------------------------------------------------------
# 3D Hiera blocks (port of sam2/modeling/backbones/hieradet.py)
# ---------------------------------------------------------------------------
def do_pool_3d(x, pool):
    if pool is None:
        return x
    x = x.permute(0, 4, 1, 2, 3)  # (B, D, H, W, C) -> (B, C, D, H, W)
    x = pool(x)
    x = x.permute(0, 2, 3, 4, 1)  # back to channels-last
    return x


class MultiScaleAttention3D(nn.Module):
    def __init__(self, dim, dim_out, num_heads, q_pool=None):
        super().__init__()
        self.dim = dim
        self.dim_out = dim_out
        self.num_heads = num_heads
        self.q_pool = q_pool
        self.qkv = nn.Linear(dim, dim_out * 3)
        self.proj = nn.Linear(dim_out, dim_out)

    def forward(self, x):
        B, D, H, W, _ = x.shape
        N = D * H * W
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, -1)
        q, k, v = torch.unbind(qkv, 2)  # each (B, N, nH, hd)

        if self.q_pool:  # downsample queries at a stage transition
            q = do_pool_3d(q.reshape(B, D, H, W, -1), self.q_pool)
            D, H, W = q.shape[1:4]
            q = q.reshape(B, D * H * W, self.num_heads, -1)

        x = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        )
        x = x.transpose(1, 2).reshape(B, D, H, W, -1)
        x = self.proj(x)
        return x


class MultiScaleBlock3D(nn.Module):
    def __init__(self, dim, dim_out, num_heads, mlp_ratio=4.0, drop_path=0.0,
                 norm_layer="LayerNorm", q_stride=None, act_layer=nn.GELU,
                 window_size=0):
        super().__init__()
        if isinstance(norm_layer, str):
            norm_layer = partial(getattr(nn, norm_layer), eps=1e-6)

        self.dim = dim
        self.dim_out = dim_out
        self.norm1 = norm_layer(dim)
        self.window_size = window_size

        self.pool, self.q_stride = None, q_stride
        if self.q_stride:
            self.pool = nn.MaxPool3d(kernel_size=q_stride, stride=q_stride,
                                     ceil_mode=False)

        self.attn = MultiScaleAttention3D(dim, dim_out, num_heads=num_heads,
                                          q_pool=self.pool)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = norm_layer(dim_out)
        self.mlp = MLP(dim_out, int(dim_out * mlp_ratio), dim_out, num_layers=2,
                       activation=act_layer)
        if dim != dim_out:
            self.proj = nn.Linear(dim, dim_out)

    def forward(self, x):
        shortcut = x  # (B, D, H, W, C)
        x = self.norm1(x)

        if self.dim != self.dim_out:
            shortcut = do_pool_3d(self.proj(x), self.pool)

        window_size = self.window_size
        if window_size > 0:
            D, H, W = x.shape[1], x.shape[2], x.shape[3]
            x, pad_dhw = window_partition_3d(x, window_size)

        x = self.attn(x)
        if self.q_stride:
            window_size = self.window_size // self.q_stride[0]
            D, H, W = shortcut.shape[1:4]
            pad_d = (window_size - D % window_size) % window_size
            pad_h = (window_size - H % window_size) % window_size
            pad_w = (window_size - W % window_size) % window_size
            pad_dhw = (D + pad_d, H + pad_h, W + pad_w)

        if self.window_size > 0:
            x = window_unpartition_3d(x, window_size, pad_dhw, (D, H, W))

        x = shortcut + self.drop_path(x)
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class Hiera3D(nn.Module):
    """3D port of the Hiera trunk. Submodule names match the 2D SAM2 trunk so
    pretrained weights load by key (with inflation for conv / pos-embed)."""

    def __init__(
        self,
        embed_dim=112,
        num_heads=2,
        in_chans=1,
        drop_path_rate=0.0,
        q_pool=3,
        q_stride=(2, 2, 2),
        stages=(2, 3, 16, 3),
        dim_mul=2.0,
        head_mul=2.0,
        window_pos_embed_bkg_spatial_size=(14, 14, 14),
        window_spec=(8, 4, 14, 7),
        global_att_blocks=(12, 16, 20),
        patch_stride=2,
        return_interm_layers=True,
        use_checkpoint=False,
    ):
        super().__init__()
        assert len(stages) == len(window_spec)
        self.window_spec = window_spec
        self.use_checkpoint = use_checkpoint
        depth = sum(stages)
        self.q_stride = q_stride
        self.stage_ends = [sum(stages[:i]) - 1 for i in range(1, len(stages) + 1)]
        assert 0 <= q_pool <= len(self.stage_ends[:-1])
        self.q_pool_blocks = [x + 1 for x in self.stage_ends[:-1]][:q_pool]
        self.return_interm_layers = return_interm_layers

        s = patch_stride
        self.patch_embed = PatchEmbed3D(
            kernel_size=(7, 7, 7), stride=(s, s, s), padding=(3, 3, 3),
            in_chans=in_chans, embed_dim=embed_dim,
        )
        self.global_att_blocks = global_att_blocks

        self.window_pos_embed_bkg_spatial_size = window_pos_embed_bkg_spatial_size
        self.pos_embed = nn.Parameter(
            torch.zeros(1, embed_dim, *window_pos_embed_bkg_spatial_size)
        )
        self.pos_embed_window = nn.Parameter(
            torch.zeros(1, embed_dim, window_spec[0], window_spec[0], window_spec[0])
        )

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        cur_stage = 1
        self.blocks = nn.ModuleList()
        for i in range(depth):
            dim_out = embed_dim
            window_size = self.window_spec[cur_stage - 1]
            if self.global_att_blocks is not None:
                window_size = 0 if i in self.global_att_blocks else window_size
            if i - 1 in self.stage_ends:
                dim_out = int(embed_dim * dim_mul)
                num_heads = int(num_heads * head_mul)
                cur_stage += 1
            block = MultiScaleBlock3D(
                dim=embed_dim, dim_out=dim_out, num_heads=num_heads,
                drop_path=dpr[i],
                q_stride=self.q_stride if i in self.q_pool_blocks else None,
                window_size=window_size,
            )
            embed_dim = dim_out
            self.blocks.append(block)

        self.channel_list = (
            [self.blocks[i].dim_out for i in self.stage_ends[::-1]]
            if return_interm_layers else [self.blocks[-1].dim_out]
        )
        trunc_normal_(self.pos_embed, std=0.02)
        trunc_normal_(self.pos_embed_window, std=0.02)

    def _get_pos_embed(self, dhw):
        d, h, w = dhw
        window_embed = self.pos_embed_window
        pos_embed = F.interpolate(self.pos_embed, size=(d, h, w), mode="trilinear",
                                  align_corners=False)
        pos_embed = pos_embed + window_embed.tile(
            [x // y for x, y in zip(pos_embed.shape, window_embed.shape)]
        )
        pos_embed = pos_embed.permute(0, 2, 3, 4, 1)  # -> channels last
        return pos_embed

    def forward(self, x):
        x = self.patch_embed(x)            # (B, D, H, W, C)
        x = x + self._get_pos_embed(x.shape[1:4])
        outputs = []
        for i, blk in enumerate(self.blocks):
            if self.use_checkpoint and self.training:
                x = torch.utils.checkpoint.checkpoint(blk, x, use_reentrant=False)
            else:
                x = blk(x)
            if (i == self.stage_ends[-1]) or (
                i in self.stage_ends and self.return_interm_layers
            ):
                outputs.append(x.permute(0, 4, 1, 2, 3))  # (B, C, D, H, W)
        return outputs


class FpnNeck3D(nn.Module):
    """3D port of SAM2's FpnNeck (Conv3d 1x1x1 laterals + trilinear top-down)."""

    def __init__(self, d_model, backbone_channel_list, kernel_size=1, stride=1,
                 padding=0, fpn_interp_model="trilinear", fuse_type="sum",
                 fpn_top_down_levels=None):
        super().__init__()
        self.convs = nn.ModuleList()
        self.backbone_channel_list = backbone_channel_list
        self.d_model = d_model
        for dim in backbone_channel_list:
            current = nn.Sequential()
            current.add_module("conv", nn.Conv3d(dim, d_model, kernel_size=kernel_size,
                                                 stride=stride, padding=padding))
            self.convs.append(current)
        self.fpn_interp_model = fpn_interp_model
        assert fuse_type in ["sum", "avg"]
        self.fuse_type = fuse_type
        if fpn_top_down_levels is None:
            fpn_top_down_levels = range(len(self.convs))
        self.fpn_top_down_levels = list(fpn_top_down_levels)

    def forward(self, xs):
        out = [None] * len(self.convs)
        assert len(xs) == len(self.convs)
        prev_features = None
        n = len(self.convs) - 1
        for i in range(n, -1, -1):
            x = xs[i]
            lateral_features = self.convs[n - i](x)
            if i in self.fpn_top_down_levels and prev_features is not None:
                top_down_features = F.interpolate(
                    prev_features.to(dtype=torch.float32),
                    scale_factor=2.0, mode=self.fpn_interp_model,
                    align_corners=(None if self.fpn_interp_model == "nearest" else False),
                    antialias=False,
                )
                prev_features = lateral_features + top_down_features
                if self.fuse_type == "avg":
                    prev_features = prev_features / 2
            else:
                prev_features = lateral_features
            out[i] = prev_features
        return out


class Sam2ImageEncoder3D(nn.Module):
    """Trunk + neck. Returns a list of FPN features [high-res ... low-res],
    each with `d_model` channels - the only thing the decoder needs."""

    def __init__(self, trunk: Hiera3D, neck: FpnNeck3D, scalp=0):
        super().__init__()
        self.trunk = trunk
        self.neck = neck
        self.scalp = scalp
        assert trunk.channel_list == neck.backbone_channel_list, (
            f"Channel mismatch trunk {trunk.channel_list} vs neck "
            f"{neck.backbone_channel_list}"
        )

    def forward(self, x):
        features = self.neck(self.trunk(x))
        if self.scalp > 0:
            features = features[: -self.scalp]
        return features  # list, index 0 = highest resolution


# ---------------------------------------------------------------------------
# Variant configs (only b+ checkpoint is shipped, but t/s/l are here too)
# ---------------------------------------------------------------------------
HIERA_VARIANTS = {
    "t":  dict(embed_dim=96,  num_heads=1, stages=(1, 2, 7, 2),  global_att_blocks=(5, 7, 9),   window_spec=(8, 4, 14, 7)),
    "s":  dict(embed_dim=96,  num_heads=1, stages=(1, 2, 11, 2), global_att_blocks=(7, 10, 13), window_spec=(8, 4, 14, 7)),
    "b+": dict(embed_dim=112, num_heads=2, stages=(2, 3, 16, 3), global_att_blocks=(12, 16, 20), window_spec=(8, 4, 14, 7)),
    "l":  dict(embed_dim=144, num_heads=2, stages=(2, 6, 36, 4), global_att_blocks=(23, 33, 43), window_spec=(8, 4, 16, 8)),
}


def build_sam2_image_encoder_3d(variant="b+", in_chans=1, patch_stride=2,
                                drop_path_rate=0.0, scalp=0, use_checkpoint=False):
    cfg = HIERA_VARIANTS[variant]
    trunk = Hiera3D(
        embed_dim=cfg["embed_dim"], num_heads=cfg["num_heads"], in_chans=in_chans,
        stages=cfg["stages"], global_att_blocks=cfg["global_att_blocks"],
        window_spec=cfg["window_spec"], patch_stride=patch_stride,
        drop_path_rate=drop_path_rate, return_interm_layers=True,
        use_checkpoint=use_checkpoint,
    )
    backbone_channel_list = trunk.channel_list[:]  # [low-res-ch ... high-res-ch]
    neck = FpnNeck3D(d_model=256, backbone_channel_list=backbone_channel_list,
                     fpn_interp_model="trilinear", fpn_top_down_levels=[2, 3])
    return Sam2ImageEncoder3D(trunk, neck, scalp=scalp)
