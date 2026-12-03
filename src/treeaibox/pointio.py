"""LAS / LAZ files for the command line: coordinates in, extra fields out."""
import numpy as np


def _laspy():
    try:
        import laspy
    except ImportError:
        raise SystemExit('Reading LAS/LAZ files needs laspy. Install it with:  pip install "treeaibox[cli]"')
    return laspy


def read(path):
    """A LAS/LAZ file and its (N, 3) coordinates."""
    las = _laspy().read(path)
    return las, np.transpose(np.array([las.x, las.y, las.z]))


def has(las, field):
    return field in las.point_format.dimension_names


def write(las, path, **fields):
    """Save `las` to `path` with the given per-point integer fields added or replaced."""
    for name, values in fields.items():
        if not has(las, name):
            las.add_extra_dim(_laspy().ExtraBytesParams(name=name, type="int32"))
        las[name] = values
    las.write(path)
