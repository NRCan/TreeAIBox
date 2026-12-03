"""The SAM 2.1-based 3-D models.

One JSON file per model sits next to this module and says what the model does
("task"), for which sensor, on which points ("input": all points, tree points,
or stem points), and how its blocks are laid out. The file's name is the
model's name, and the weights are `<name>.pth`.

`apply` runs a model on a cloud. The command line and the CloudCompare window
both go through it; they differ only in where the cloud comes from and where
the result goes.
"""
import json
from pathlib import Path

import numpy as np

from . import crownoff, models, semantic, treeloc

SETTINGS = {path.stem: json.loads(path.read_text(encoding="utf-8"))
            for path in sorted(Path(__file__).parent.glob("*.json"))}

# The per-point field each task's result is stored in (treeloc gives locations instead).
FIELD = {"treefilter": "treefilter", "stemcls": "stemcls", "branchcls": "branchcls",
         "crownoff": "itc", "treeoff": "treeoff"}
# The field that marks the points a model expects (value 2), by the model's "input".
NEEDS = {"tree": "treefilter", "stem": "stemcls"}


class MissingInput(Exception):
    """The cloud lacks something the model needs; the message names the step that makes it."""


def find(task, sensor):
    """Name of the model for a task and sensor."""
    names = [name for name, s in SETTINGS.items() if s["task"] == task and s["sensor"] == sensor]
    if len(names) != 1:
        offered = sorted({s["sensor"] for s in SETTINGS.values() if s["task"] == task})
        raise LookupError(f"no '{task}' model for sensor '{sensor}' (this task has models for: {', '.join(offered)})")
    return names[0]


def build(settings):
    """The untrained network a model's settings describe."""
    common = dict(decoder_dim=settings["decoder_dim"], variant=settings["sam_variant"],
                  patch_stride=settings["patch_stride"])
    if settings["network"] == "semantic":
        return models.SemanticNet(num_classes=settings["num_classes"], **common)
    if settings["network"] == "plan":
        return models.PlanNet(num_classes=settings["num_classes"], **common)
    return models.EmbedNet(in_chans=settings["in_chans"], embed_dim=settings["embed_dim"],
                           normalize=settings["normalize"], **common)


def load(name, weights_dir, device):
    """The trained network of model `name`, on `device`, and its settings."""
    settings = SETTINGS[name]
    weights = Path(weights_dir) / f"{name}.pth"
    if not weights.is_file():
        raise FileNotFoundError(f"weights of model '{name}' not found: {weights}")
    return models.load(build(settings), weights, device), settings


def apply(name, weights_dir, device, points, field, locations=None, progress=lambda percent: None):
    """Run model `name` on a whole cloud.

    points:    (N, 3) coordinates.
    field:     field(name) gives the cloud's (N,) 'treefilter' or 'stemcls' values,
               or None when the cloud has no such field.
    locations: (K, 3) tree locations; needed by the crownoff and treeoff models.

    Returns (N,) labels (1 = other, 2 = the class) from a classification model,
    (K, 3) tree locations from a treeloc model, and (N,) tree ids (0 = none)
    from a crownoff or treeoff model.
    """
    settings = SETTINGS[name]

    def marked(field_name):
        values = field(field_name)
        if values is None:
            raise MissingInput(f"the cloud has no '{field_name}' field: run the {field_name} step first")
        return np.asarray(values) == 2

    scope = settings["input"]
    chosen = np.ones(len(points), bool) if scope == "all" else marked(NEEDS[scope])
    if not chosen.any():
        raise MissingInput(f"the cloud has no {scope} points ({NEEDS[scope]} = 2)")
    if settings["network"] == "embed" and (locations is None or len(locations) == 0):
        raise MissingInput(f"{settings['task']} needs the tree locations: run the treeloc step first")

    net, _ = load(name, weights_dir, device)
    if settings["network"] == "semantic":
        labels = np.ones(len(points), np.int32)
        labels[chosen] = semantic.segment(points[chosen], settings, net, device, progress)
        return labels
    if settings["network"] == "plan":
        return treeloc.locate(points[chosen], settings, net, device, progress)
    stems = marked("stemcls")[chosen] if settings["stem_prior"] else np.zeros(int(chosen.sum()), bool)
    trees = np.zeros(len(points), np.int32)
    trees[chosen] = crownoff.segment_trees(points[chosen], stems, locations, settings, net, device, progress)
    return trees
