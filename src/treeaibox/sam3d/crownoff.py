"""Individual trees with an EmbedNet: CrownOff and TreeOff.

The tree locations from TreeLoc are the seeds, one tree id per location. Each
block gives a vector per voxel, and the voxels are attached to the seeds in one
of two ways:

  "embed"   the vectors are an embedding; a voxel joins the seed it can reach
            most cheaply through neighbouring voxels, where crossing between
            voxels with different embeddings is expensive. Stem voxels are
            seeds too, each for the tree whose location is nearest.
  "offset"  the vectors point from the voxel to its tree's location; a voxel
            joins the seed nearest to where its vector points.

Blocks overlap; a point takes the answer of the block whose centre is nearest.
"""
import numpy as np
import numpy_groupies as npg
from scipy.spatial import cKDTree

from .blocks import overlapping_block_groups
from .grid import at_voxels, block_tensor, inference
from .instances import apply_geo_seeds, recover_instances_geodesic_embed_3d, seeds_to_block_ijk


def _location_channel(seeds, block_min, occupied, shape, res, radius):
    """1 for the occupied voxels within `radius` (m, in X-Y) of a tree location, else 0:
    the tree-location input the networks were trained with. (The training scripts'
    own apply mode leaves it empty; with it, TreeOff scores 0.20 to 0.47 mIoU higher
    on labelled plots and CrownOff the same.)"""
    channel = np.zeros(len(occupied), np.float32)
    cells = np.floor((seeds[:, :2] - block_min[:2]) / res[:2])
    cells = cells[np.all((cells >= 0) & (cells < shape[:2]), axis=1)]
    if len(cells):
        distance, _ = cKDTree(cells).query(occupied[:, :2])
        channel = (distance <= max(1.0, radius / res[0])).astype(np.float32)
    return channel


def segment_trees(points, stems, locations, settings, net, device, progress=lambda percent: None):
    """Tree id for every point: 1..K, or 0 where no tree location could claim it.

    points:    (N, 3) coordinates of the tree (vegetation) points.
    stems:     (N,) truthy where the point is a stem point; ignored by models
               trained without a stem input.
    locations: (K, 3) tree locations from TreeLoc, in the same coordinates.
    settings:  the model's JSON.
    """
    res = np.array(settings["voxel_resolution_in_meter"])
    shape = np.array(settings["voxel_number_in_block"])
    cloud_min = np.min(points, axis=0)
    xyz = points - cloud_min
    seeds = np.asarray(locations, np.float64).reshape(-1, 3) - cloud_min
    stem_flag = np.asarray(stems, np.float32) if settings["stem_prior"] else np.zeros(len(xyz), np.float32)

    groups, centres = overlapping_block_groups(np.floor(xyz / res).astype(np.int32), shape, settings["overlap_ratio"])
    centres = centres * res
    trees = np.zeros(len(xyz), np.int32)
    best_d2 = np.full(len(xyz), np.inf)
    with inference(device):
        for k, group in enumerate(groups):
            progress(int(100 * k / len(groups)))
            block = xyz[group]
            block_min = np.min(block, axis=0)
            ijk = np.floor((block - block_min) / res)
            inside = np.all((ijk < shape) & (ijk >= 0), axis=1)
            block, members = block[inside], group[inside]
            lin, inverse = np.unique(np.ravel_multi_index(ijk[inside].astype(np.int32).T, shape), return_inverse=True)
            occupied = np.array(np.unravel_index(lin, tuple(shape))).T
            stem_voxel = npg.aggregate(inverse, stem_flag[members], func="max", fill_value=0).astype(np.float32)

            seed_voxels, seed_rows = seeds_to_block_ijk(seeds, block_min, occupied, shape, res, settings["anchor"])
            if len(seed_voxels) == 0:
                continue                                   # no tree location in this block

            channels = [None]
            if settings["stem_prior"]:
                channels.append(stem_voxel)
            channels.append(_location_channel(seeds, block_min, occupied, shape, res, settings["location_radius"]))
            vectors = at_voxels(net(block_tensor(lin, channels, shape).to(device)), lin, shape).cpu().float().numpy()

            seed_ijk, seed_tree = apply_geo_seeds(occupied, stem_voxel, seed_voxels, seed_rows)
            if settings["recovery"] == "embed":
                voxel_tree, _ = recover_instances_geodesic_embed_3d(
                    occupied, vectors, seed_ijk, seed_tree, res,
                    k=settings["geo_k"], max_2d=settings["geo_max2d"], max_3d=settings["geo_max3d"],
                    alpha=settings["geo_alpha"], delta_v=settings["delta_v"], delta_d=settings["delta_d"],
                    min_instance_voxels=settings["min_instance_voxels"])
            else:
                target = occupied.astype(np.float64) + vectors
                voxel_tree = np.asarray(seed_tree)[cKDTree(np.asarray(seed_ijk, np.float64)).query(target)[1]]
            point_tree = np.asarray(voxel_tree, np.int64)[inverse]

            d2 = np.sum((block - centres[k]) ** 2, axis=1)
            closer = (point_tree > 0) & (d2 < best_d2[members])
            trees[members[closer]] = point_tree[closer]
            best_d2[members[closer]] = d2[closer]
    progress(100)

    used = np.unique(trees[trees > 0])                      # renumber to 1..M without gaps
    if len(used):
        compact = np.zeros(int(used.max()) + 1, np.int32)
        compact[used] = np.arange(1, len(used) + 1)
        trees[trees > 0] = compact[trees[trees > 0]]
    return trees
