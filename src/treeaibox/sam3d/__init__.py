"""The SAM 2.1-based 3-D models.

One JSON file per model sits next to this module and says what the model does
("task"), for which sensor, on which points ("input": all points, tree points,
or stem points), and how its blocks are laid out. The weights are a separate
`<model>.pth` file.
"""
import json
from pathlib import Path

from . import models

SETTINGS = {path.stem: json.loads(path.read_text(encoding="utf-8"))
            for path in sorted(Path(__file__).parent.glob("*.json"))}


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
