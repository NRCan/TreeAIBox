"""Every step of TreeAIBox as a function of arrays.

The CloudCompare window and the `treeaibox` command both run a step by calling
its function here; they differ only in where the cloud comes from and where
the result goes.

A step is called as step(cloud, ..., progress=report), where `report` takes a
percentage. It reads a `Cloud` and returns a dict of what it made:

    "fields"     {name: (N,) values}   one value per point of the cloud
    "locations"  (K, 3)                tree locations
    "dtm"        (M, 3)                terrain points
    "files"      [path, ...]           files the step wrote
    "branches"   [(n, 3), ...]         centre line of each stem, then of each branch
    "stems"      int                   how many of "branches" are stems, one per tree

Per-point fields: in treefilter, stemcls and branchcls 1 = other and 2 = the
class (a step selects the class with "> 1"); stemoff, itc and treeoff are tree
ids, 0 = none.
"""
import json
from pathlib import Path

import numpy as np

from . import sam3d
from .sam3d import MissingInput

PKG = Path(__file__).parent
# Every model, in the order the window lists them: the SAM 2-based ones, then the SegFormer ones.
MODELS = list(sam3d.SETTINGS) + json.loads((PKG / "model_zoo.json").read_text())

# What makes each field a step cannot do without.
MADE_BY = {"treefilter": "the tree filter", "stemcls": "the stem classification",
           "stemoff": "the stem clustering", "init_segs": "the QSM initial segmentation",
           "treeloc_conf": "TreeLoc with an ALS SegFormer model",
           "treeloc_radius": "TreeLoc with an ALS SegFormer model"}
# Every per-point field a step reads (the ones above, and those a step uses when present).
INPUT_FIELDS = (*MADE_BY, "branchcls", "treeoff", "itc")


def _quiet(percent):
    pass


class Cloud:
    """What a step reads: coordinates, per-point fields and the tree locations."""

    def __init__(self, points, field=lambda name: None, locations=None):
        self.points = points          # (N, 3)
        self.field = field            # field(name) -> (N,) values, or None when the cloud has no such field
        self.locations = locations    # (K, 3), or None

    def need(self, name):
        """The values of a field the step cannot do without."""
        values = self.field(name)
        if values is None:
            raise MissingInput(f"the cloud has no '{name}' field: run {MADE_BY[name]} first")
        return np.asarray(values)

    def marked(self, name):
        """True where field `name` holds the class (a value above 1); None if the cloud has no such field."""
        values = self.field(name)
        return None if values is None else np.asarray(values).astype(np.int32) > 1

    def need_locations(self):
        if self.locations is None or len(self.locations) == 0:
            raise MissingInput("the cloud has no tree locations: run TreeLoc first")
        return self.locations


def _on_cloud(values, chosen, count, dtype=np.int32):
    """Values computed for the chosen points, as a field of the whole cloud (0 elsewhere)."""
    if chosen is None:
        return values
    whole = np.zeros(count, dtype=dtype)
    whole[chosen] = values
    return whole


# ---- models ---------------------------------------------------------------------
def models(prefix, *parts):
    """The models whose name starts with `prefix` and holds every part (sensor, module, ...) as `_part_`."""
    return [name for name in MODELS if name.startswith(prefix) and all(f"_{part}_" in name for part in parts)]


def describe(name):
    """(step, sensor) of a model. A SAM 2-based model says so in its settings; a
    SegFormer model only in its name: `treeisonet_<sensor>_<scene>_<step>_...`,
    `treefiltering_<sensor>_...`, `woodcls_<component>_<sensor>_...`, `urbanfiltering_<sensor>_...`."""
    if name in sam3d.SETTINGS:
        return sam3d.SETTINGS[name]["task"], sam3d.SETTINGS[name]["sensor"]
    module, *rest = name.split("_")
    if module == "treeisonet":
        return rest[2], rest[0]
    if module == "woodcls":
        return rest[0] + "cls", rest[1]
    return {"treefiltering": "treefilter", "urbanfiltering": "urbanfilter"}[module], rest[0]


def _segformer_config(name):
    return PKG / ("treeisonet" if name.startswith("treeisonet_") else "filter") / f"{name}.json"


def block_extent(name):
    """(3,) size in metres of the block a model works on."""
    if name in sam3d.SETTINGS:
        model = sam3d.SETTINGS[name]
    else:
        model = json.loads(_segformer_config(name).read_text())["model"]
    return np.array(model["voxel_resolution_in_meter"]) * np.array(model["voxel_number_in_block"])


def run_model(cloud, name, weights_dir, device, progress=_quiet,
              cutoff=0.3, confidence=0.3, min_radius=0.2, max_gap=0.3, nms=0.5, voxel=(0.0, 0.0)):
    """Run model `name` on a cloud. What the model needs is checked before its
    weights (`<weights_dir>/<name>.pth`) are looked for.

    The settings after `progress` belong to the SegFormer TreeLoc and TreeOff models:
      cutoff      TLS / UAV TreeLoc: height ratio (0-1) below which stem points are used
      confidence, min_radius, max_gap, nms
                  ALS TreeLoc: how tree tops are picked from the confidence and radius it predicts
      voxel       ALS TreeLoc and TreeOff: (horizontal, vertical) voxel size in metres, (0, 0) for the model's own
    """
    task, sensor = describe(name)
    points = cloud.points
    if name in sam3d.SETTINGS:
        found = sam3d.apply(name, weights_dir, device, points, cloud.field, cloud.locations, progress)
        return {"locations": found} if task == "treeloc" else {"fields": {sam3d.FIELD[task]: found}}

    # Everything the model reads, before any heavy work
    tree = stems = stem_ids = locations = None
    if task in ("treeloc", "treeoff", "crownoff"):
        tree = cloud.marked("treefilter")
    if task == "treeloc" and sensor != "als":
        stems = cloud.need("stemcls").astype(np.int32) > 1
    if task == "treeoff":
        locations = cloud.need_locations()
    if task == "crownoff":
        stem_ids = cloud.need("stemoff").astype(np.int32)
    weights = Path(weights_dir) / f"{name}.pth"
    if not weights.is_file():
        raise FileNotFoundError(f"weights of model '{name}' not found: {weights}")
    config, weights, cuda = str(_segformer_config(name)), str(weights), device.type == "cuda"
    custom_resolution = np.array([voxel[0], voxel[0], voxel[1]])

    if task in ("treefilter", "urbanfilter", "stemcls", "branchcls"):
        from .filter.componentFilter import filterPoints
        # The TLS and UAV tree filters and the urban filter classify the slab above
        # the ground (bottom only); the others classify the whole height.
        bottom_only = task == "urbanfilter" or (task == "treefilter" and sensor != "als")
        labels = filterPoints(config, points, weights, if_bottom_only=bottom_only,
                              use_efficient="esegformer" in name, use_cuda=cuda, progress_callback=progress)
        return {"fields": {task: labels}}

    if task == "treeloc":
        from .treeisonet.treeLoc import postPeakExtraction, treeLoc
        chosen = tree
        if stems is not None:
            chosen = stems if tree is None else tree & stems
        found = treeLoc(config, points if chosen is None else points[chosen], weights, use_cuda=cuda,
                        if_stem=stems is not None, cutoff_thresh=cutoff, custom_resolution=custom_resolution,
                        progress_callback=progress)
        if stems is not None:                   # the model gives the stem bases themselves
            return {"locations": found}
        # the model gives, per point, x y z confidence radius; tree tops are picked from those
        per_point = _on_cloud(found, chosen, (len(points), found.shape[1]), np.float32)
        tops = postPeakExtraction(per_point[per_point[:, -2] > confidence], K=5, max_gap=max_gap,
                                  min_rad=min_radius, nms_thresh=nms)
        return {"locations": tops, "fields": {"treeloc_radius": per_point[:, -1], "treeloc_conf": per_point[:, -2]}}

    if task == "treeoff":
        from .treeisonet.treeOff import treeOff
        found = treeOff(config, points if tree is None else points[tree], locations, weights, use_cuda=cuda,
                        custom_resolution=custom_resolution, progress_callback=progress)
        return {"fields": {"treeoff": _on_cloud(found, tree, len(points))}}

    from .treeisonet.crownOff import crownOff
    found = crownOff(config, points if tree is None else points[tree], stem_ids if tree is None else stem_ids[tree],
                     weights, use_cuda=cuda, progress_callback=progress)
    return {"fields": {"itc": _on_cloud(found, tree, len(points))}}


def tree_tops(cloud, confidence=0.3, min_radius=0.2, max_gap=0.3, nms=0.5, progress=_quiet):
    """Pick the tree tops again from the confidence and radius an ALS SegFormer TreeLoc stored."""
    from .treeisonet.treeLoc import postPeakExtraction
    conf = cloud.need("treeloc_conf").astype(np.float32)
    radius = cloud.need("treeloc_radius").astype(np.float32)
    per_point = np.concatenate([cloud.points[:, :3], conf[:, np.newaxis], radius[:, np.newaxis]], axis=1)
    progress(10)
    return {"locations": postPeakExtraction(per_point[per_point[:, -2] > confidence], K=5, max_gap=max_gap,
                                            min_rad=min_radius, nms_thresh=nms, progress_callback=progress)}


# ---- steps without a model --------------------------------------------------------
def dtm(cloud, resolution=1.0, tile_size=None, buffer_size=1.0, progress=_quiet):
    """Terrain points on a grid of `resolution` metres, from the points the tree filter
    left as "other". With `tile_size` (m) the cloud is processed in tiles that overlap
    by `buffer_size`."""
    from .filter.createDTM import createDtm
    treefilter = cloud.need("treefilter").astype(np.int32)
    labelled = np.concatenate([cloud.points[:, :3], treefilter[:, np.newaxis]], axis=1)
    tiled = tile_size is not None
    return {"dtm": createDtm(labelled, resolution=np.array([resolution, resolution]),
                             tile_size=np.array([tile_size, tile_size]) if tiled else None,
                             buffer_size=np.array([buffer_size, buffer_size]) if tiled else None)}


def clean(cloud, max_gap=3.0, min_points=100, progress=_quiet):
    """Remove small clusters. The points are put on a 3 cm grid and each occupied
    cell is joined to its nearest cells that are no farther than `max_gap` metres;
    a cluster of fewer than `min_points` cells is small. With a stemcls field, the
    stem points of small clusters become "other"; without one, every point gets
    the size of its cluster (0 for a small one) in the field connected_component."""
    from .treeisonet.cleanSmallerClusters import applySmallClusterClean
    xyz = cloud.points[:, :3] - np.min(cloud.points[:, :3], axis=0)
    stems = cloud.marked("stemcls")
    if stems is None:
        return {"fields": {"connected_component": applySmallClusterClean(xyz, max_gap, min_points)}}
    kept = applySmallClusterClean(xyz[stems], max_gap, min_points) != 0
    cleaned = np.ones(len(xyz))
    cleaned[stems] = np.where(kept, 2.0, 1.0)
    return {"fields": {"stemcls": cleaned}}


def stem_cluster(cloud, resolution=0.06, max_gap=0.3, progress=_quiet):
    """Give every stem point the id of the tree location it reaches by the shortest path."""
    from .treeisonet.stemCluster import shortestpath3D
    stemcls = cloud.need("stemcls").astype(np.int32)
    locations = cloud.need_locations()
    return {"fields": {"stemoff": shortestpath3D(cloud.points, stemcls, locations, min_res=resolution,
                                                 max_isolated_distance=max_gap, progress_callback=progress)}}


def crown_cluster(cloud, resolution=0.15, k=5, strength=1.0, max_gap=0.4, progress=_quiet):
    """Attach the crown points to the clustered stems: cut-pursuit segments, each
    joining the stem it reaches by the shortest path."""
    from .treeisonet.crownCluster import init_cutpursuit, shortestpath3D
    xyz = cloud.points[:, :3] - np.min(cloud.points[:, :3], axis=0)
    stem_ids = cloud.need("stemoff").astype(np.int32)
    tree = cloud.marked("treefilter")
    if tree is not None:
        xyz, stem_ids = xyz[tree], stem_ids[tree]
    segments, _ = init_cutpursuit(xyz, min_res=resolution, K=k, reg_strength=strength, progress_callback=progress)
    found = shortestpath3D(xyz, stem_ids, segments, min_res=resolution, max_isolated_distance=max_gap)
    return {"fields": {"itc": _on_cloud(found, tree, len(cloud.points))}}


def tree_stat(cloud, outpath, origin=None, dtm_resolution=1.0, progress=_quiet):
    """Write one row per tree (id, x, y, z of the top, height, crown area) to `outpath`.
    The tree ids are the treeoff field, or itc when there is none. `origin` is added
    to the coordinates written, for a cloud held in local coordinates."""
    from .treeisonet.treeStat import treeStat
    trees = cloud.field("treeoff")
    if trees is None:
        trees = cloud.field("itc")
    if trees is None:
        raise MissingInput("the cloud has no 'treeoff' or 'itc' field: segment the trees first")
    treefilter = cloud.field("treefilter")
    treeStat(cloud.points, np.asarray(trees).astype(np.int32), pcd_min=origin,
             treefilter=None if treefilter is None else np.asarray(treefilter).astype(np.int32),
             outpath=str(outpath), dtm_resolution=dtm_resolution, progress_callback=progress)
    return {"files": [str(outpath)]}


def _wood(cloud, columns):
    """The rows of the wood points (branchcls above 1) when the cloud has a branchcls field."""
    wood = cloud.marked("branchcls")
    return (columns, None) if wood is None else (columns[wood], wood)


def qsm_segments(cloud, stem_k=20, stem_strength=1.0, branch_k=4, branch_strength=0.1, progress=_quiet):
    """QSM step 1: cut the wood points into small segments (cut-pursuit), stems and branches apart."""
    from .qsm import applyQSM
    xyz = cloud.points[:, :3] - np.min(cloud.points[:, :3], axis=0)
    stemcls = cloud.need("stemcls").astype(np.float32)
    columns, wood = _wood(cloud, np.concatenate([xyz.astype(np.float32), stemcls[:, np.newaxis]], axis=1))
    found = applyQSM.initSegmentation(columns, stem_k, stem_strength, branch_k, branch_strength,
                                      progress_callback=progress)
    return {"fields": {"init_segs": _on_cloud(found, wood, len(xyz))}}


def qsm(cloud, obj_path, xml_path, origin=None, progress=_quiet):
    """QSM step 2: join the segments into stems (one per tree standing in the cloud) and
    branches by shortest paths to the stems, fit their radii, and write the trees as a mesh
    (`obj_path`) and as a branch hierarchy (`xml_path`, one level-1 branch per tree). `origin` is added to the coordinates written, for a cloud held in local
    coordinates."""
    from .qsm import applyQSM
    # The routine works in 32-bit numbers: give it coordinates near zero
    corner = np.floor(np.min(cloud.points[:, :3], axis=0))
    xyz = cloud.points[:, :3] - corner
    stemcls = cloud.need("stemcls").astype(np.float32)
    segments = cloud.need("init_segs").astype(np.float32)
    columns, wood = _wood(cloud, np.concatenate([xyz.astype(np.float32), (stemcls - np.min(stemcls))[:, np.newaxis],
                                                 segments[:, np.newaxis]], axis=1))
    tree, centroids, found, nodes = applyQSM.applyQSM(columns, progress_callback=progress)
    corner = corner.astype(np.float64)
    shift = corner if origin is None else corner + origin
    nodes = [[np.append(node[:3] + shift, node[3]) for node in path] for path in nodes]    # x y z radius
    applyQSM.saveTreeToObj(nodes, str(obj_path))
    applyQSM.saveTreeToXML(tree, nodes, str(xml_path))
    return {"fields": {"segs": _on_cloud(found, wood, len(xyz))}, "files": [str(obj_path), str(xml_path)],
            "branches": [centroids[path] + corner for path in tree], "stems": len(applyQSM.stemsOf(tree)[0])}
