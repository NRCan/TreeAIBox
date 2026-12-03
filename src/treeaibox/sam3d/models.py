"""Networks of the SAM 2.1-based 3-D models.

Every model is the same encoder (the SAM 2.1 Hiera image encoder inflated to
3-D, see backbone.py) and decoder, followed by one of three heads. Layer names
match the trained checkpoints, which are loaded strictly: a checkpoint that
does not fit the network it is given is an error, not a silent partial load.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbone import build_sam2_image_encoder_3d


def _gn(c, max_groups=8):
    """GroupNorm with a divisor-safe group count."""
    g = max_groups
    while g > 1 and c % g != 0:
        g //= 2
    return nn.GroupNorm(g, c)


class UperNetDecoder3D(nn.Module):
    """Lightweight 3D UperNet-style fusion of the 4 FPN levels (all d_model ch)
    into a single high-resolution feature map at decoder_dim channels."""

    def __init__(self, in_channels=256, num_levels=4, decoder_dim=128, drop_rate=0.0):
        super().__init__()
        self.num_levels = num_levels
        self.lateral = nn.ModuleList([
            nn.Sequential(nn.Conv3d(in_channels, decoder_dim, 1, bias=False),
                          _gn(decoder_dim), nn.GELU())
            for _ in range(num_levels)
        ])
        self.fuse = nn.Sequential(
            nn.Conv3d(decoder_dim * num_levels, decoder_dim, 3, padding=1, bias=False),
            _gn(decoder_dim), nn.GELU(), nn.Dropout3d(drop_rate),
        )

    def forward(self, feats):
        # feats: list [high-res ... low-res], each (B, in_channels, d, h, w)
        target_size = feats[0].shape[2:]
        ups = []
        for i in range(self.num_levels):
            x = self.lateral[i](feats[i])
            if x.shape[2:] != target_size:
                x = F.interpolate(x, size=target_size, mode="trilinear",
                                  align_corners=False)
            ups.append(x)
        return self.fuse(torch.cat(ups, dim=1))   # (B, decoder_dim, d0, h0, w0)


class _Net(nn.Module):
    """Encoder + decoder. Input: (B, in_chans, z, y, x) voxel block."""

    def __init__(self, in_chans, decoder_dim, variant, patch_stride):
        super().__init__()
        self.backbone = build_sam2_image_encoder_3d(variant=variant, in_chans=in_chans,
                                                    patch_stride=patch_stride)
        self.decoder = UperNetDecoder3D(in_channels=self.backbone.neck.d_model,
                                        num_levels=len(self.backbone.trunk.channel_list),
                                        decoder_dim=decoder_dim)
        self.decoder_dim = decoder_dim

    def features(self, x):
        return self.decoder(self.backbone(x))

    def _head3d(self, out_ch):
        return nn.Sequential(
            nn.Conv3d(self.decoder_dim, self.decoder_dim // 2, 3, padding=1, bias=False),
            _gn(self.decoder_dim // 2), nn.GELU(),
            nn.Conv3d(self.decoder_dim // 2, out_ch, 1),
        )


class SemanticNet(_Net):
    """Per-voxel class scores (TreeFilter, StemCls, BranchCls).
    Classes: 0 = empty voxel, 1 = other, 2 = the target class."""

    def __init__(self, num_classes=3, decoder_dim=128, variant="b+", patch_stride=2):
        super().__init__(1, decoder_dim, variant, patch_stride)
        self.sem_head = self._head3d(num_classes)

    def forward(self, x):
        logits = self.sem_head(self.features(x))
        return F.interpolate(logits, size=x.shape[2:], mode="trilinear", align_corners=False).float()


class PlanNet(_Net):
    """Class scores on the X-Y plane (TreeLoc): the decoder features are
    max-pooled over height, so a column of voxels becomes one cell.
    Classes: 0 = background, 1 = a tree location."""

    def __init__(self, num_classes=2, decoder_dim=128, variant="b+", patch_stride=2):
        super().__init__(1, decoder_dim, variant, patch_stride)
        self.head2d = nn.Sequential(
            nn.Conv2d(decoder_dim, decoder_dim // 2, 3, padding=1, bias=False),
            _gn(decoder_dim // 2), nn.GELU(),
            nn.Conv2d(decoder_dim // 2, decoder_dim // 4, 3, padding=1, bias=False),
            _gn(decoder_dim // 4), nn.GELU(),
            nn.Conv2d(decoder_dim // 4, num_classes, 1),
        )
        # Loss weights from training. Stored in the checkpoints, unused here.
        self.register_buffer("class_weights", torch.ones(num_classes))

    def forward(self, x):
        plan = self.features(x).max(dim=2)[0]
        return F.interpolate(self.head2d(plan), size=x.shape[3:], mode="bilinear", align_corners=False)


class EmbedNet(_Net):
    """A vector per voxel (CrownOff, TreeOff): an embedding that is similar
    within a tree, or the offset from the voxel to its tree's location.
    Input channels: occupancy, then the stem and tree-location priors the
    model was trained with."""

    def __init__(self, in_chans, embed_dim, normalize=False, decoder_dim=128, variant="b+", patch_stride=2):
        super().__init__(in_chans, decoder_dim, variant, patch_stride)
        self.embed_dim = embed_dim
        self.normalize = normalize
        self.embed_head = self._head3d(embed_dim)

    def forward(self, x):
        vectors = F.interpolate(self.embed_head(self.features(x)), size=x.shape[2:],
                                mode="trilinear", align_corners=False).float()
        if self.normalize:
            vectors = F.normalize(vectors, dim=1, eps=1e-6)
        return vectors


def load(net, weights_path, device):
    """Load trained weights into `net` (strictly) and put it on `device`, ready for inference."""
    state = torch.load(weights_path, map_location="cpu", weights_only=True)
    state.pop("max_accu", None)   # the validation score the checkpoint was saved at
    net.load_state_dict(state, strict=True)
    return net.to(device).eval()
