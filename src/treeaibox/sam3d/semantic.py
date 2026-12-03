"""Point-wise classification with a SemanticNet: TreeFilter, StemCls, BranchCls.

The cloud is cut into overlapping blocks, each block is classified voxel by
voxel, and every point takes the answer of the block whose centre is nearest.
"""
import numpy as np
import torch

from .blocks import overlapping_block_groups
from .grid import at_voxels, block_tensor, inference


def segment(points, settings, net, device, progress=lambda percent: None):
    """Label every point: 1 = other, 2 = the model's target class.

    points:   (N, 3) coordinates.
    settings: the model's JSON. "tiling" is "xy" (blocks tile the ground plane;
              each block classifies the slab above its lowest point, and points
              above that slab are the target class) or "xyz" (blocks tile space;
              points no block reaches are "other").
    """
    res = np.array(settings["voxel_resolution_in_meter"])
    shape = np.array(settings["voxel_number_in_block"])
    xyz = points - np.min(points, axis=0)
    dims = 2 if settings["tiling"] == "xy" else 3

    voxels = np.floor(xyz[:, :dims] / res[:dims]).astype(np.int32)
    groups, centres = overlapping_block_groups(voxels, shape[:dims], settings["overlap_ratio"])
    centres = centres * res[:dims]

    labels = np.full(len(xyz), 2 if dims == 2 else 1, np.int32)
    best_d2 = np.full(len(xyz), np.inf)
    half_height = res[2] * shape[2] * 0.5
    with inference(device):
        for k, group in enumerate(groups):
            block = xyz[group]
            centre_z = np.min(block[:, 2]) + half_height - 0.001
            slab = np.abs(block[:, 2] - centre_z) < half_height
            block, members = block[slab], group[slab]
            ijk = np.floor((block - np.min(block, axis=0)) / res)
            inside = np.all((ijk < shape) & (ijk >= 0), axis=1)
            block, members = block[inside], members[inside]
            lin, inverse = np.unique(np.ravel_multi_index(ijk[inside].astype(np.int32).T, shape),
                                     return_inverse=True)

            scores = net(block_tensor(lin, [None], shape).to(device))
            voxel_class = torch.argmax(at_voxels(scores, lin, shape), dim=1).cpu().numpy()
            voxel_class[voxel_class == 0] = 1          # "empty" on an occupied voxel counts as other
            point_class = voxel_class[inverse]

            d2 = np.sum((block[:, :dims] - centres[k]) ** 2, axis=1)
            closer = d2 < best_d2[members]
            labels[members[closer]] = point_class[closer]
            best_d2[members[closer]] = d2[closer]
            progress(int(100 * (k + 1) / len(groups)))
    return labels
