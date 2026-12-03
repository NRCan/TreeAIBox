"""Tree locations with a PlanNet: TreeLoc.

Each block gives a map of the ground plane with the cells that hold a tree
location. The maps are stitched, each connected patch becomes one location,
and the location is snapped to a real point of the cloud.
"""
import numpy as np
import numpy_indexed as npi
import torch
from scipy.spatial import cKDTree
from skimage import measure
from skimage.filters import gaussian

from .grid import block_tensor, inference


def _stitch(patches, block_mins, cloud_min, res, shape):
    """Per-block (ix, iy) class maps -> one image of the plot (row 0 is +Y)."""
    cmin = cloud_min[:2]
    cmax = np.max(np.array(block_mins)[:, :2], axis=0) + res[:2] * shape[:2]
    image = np.zeros((np.floor((cmax - cmin) / res[:2]).astype(np.int32) + 1)[[1, 0]])
    for patch, block_min in zip(patches, block_mins):
        row, col = np.floor(np.array([cmax[1] - block_min[1], block_min[0] - cmin[0]]) / res[[1, 0]]).astype(np.int32)
        image[row - shape[0] + 1:row + 1, col:col + shape[1]] = np.transpose(np.flip(patch, 1))
    return image


def _patch_centres(image, cloud_min, res):
    """Centroid of every connected patch of the map, in cloud X-Y coordinates."""
    regions = measure.regionprops(measure.label(image > 0, background=-1))
    centres = np.array([region.centroid for region in regions])
    if len(centres) == 0:
        return np.empty((0, 2))
    return np.transpose([centres[:, 1] * res[0] + cloud_min[0],
                         (image.shape[0] - centres[:, 0]) * res[1] + cloud_min[1]])


def locate(points, settings, net, device, progress=lambda percent: None):
    """Tree locations, one (x, y, z) row per tree, each an actual point of `points`.

    points:   (N, 3) coordinates of the points the model expects: stem points for
              a model that finds tree bases, vegetation points for one that finds
              tree tops.
    settings: the model's JSON. "anchor" is "base" or "top"; "search_radius" (m)
              is how far from a patch centre the snap point may be.
    """
    res = np.array(settings["voxel_resolution_in_meter"])
    shape = np.array(settings["voxel_number_in_block"])
    cloud_min = np.min(points, axis=0)
    tile = np.floor((points[:, :2] - cloud_min[:2]) / res[:2] / shape[:2]).astype(np.int32)
    _, groups = npi.group_by(tile, np.arange(len(tile)))

    patches, block_mins = [], []
    with inference(device):
        for k, group in enumerate(groups):
            block = points[group]
            block_min = np.min(block, axis=0)
            ijk = np.floor((block - block_min) / res)
            inside = np.all((ijk < shape) & (ijk >= 0), axis=1)
            lin = np.unique(np.ravel_multi_index(ijk[inside].astype(np.int32).T, tuple(shape)))
            scores = torch.swapaxes(net(block_tensor(lin, [None], shape).to(device)), 2, -1)   # (1, C, ix, iy)
            patches.append(np.argmax(scores[0].float().cpu().numpy(), axis=0))
            block_mins.append(block_min)
            progress(int(100 * (k + 1) / len(groups)))

    centres = _patch_centres(gaussian(_stitch(patches, block_mins, cloud_min, res, shape), 0.2), cloud_min, res)
    if len(centres) == 0:
        return np.empty((0, 3))
    pick = np.argmax if settings["anchor"] == "top" else np.argmin
    nearby = cKDTree(points[:, :2]).query_ball_point(centres, settings["search_radius"])
    snapped = [points[near[pick(points[near, 2])]] for near in nearby if len(near) > 0]
    return np.array(snapped).reshape(-1, 3)
