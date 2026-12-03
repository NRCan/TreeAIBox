"""LAS / LAZ files for the command line: coordinates in, extra fields and new point files out."""
import numpy as np


def _laspy():
    try:
        import laspy
    except ImportError:
        raise SystemExit('Reading LAS/LAZ files needs laspy. Install it with:  pip install "treeaibox[cli]"')
    return laspy


def read(path):
    """A LAS/LAZ file, its (N, 3) coordinates relative to `origin`, and that origin.

    The origin is the cloud's lowest corner rounded down to whole metres, so the
    steps work on numbers near zero, as they do on CloudCompare's local
    coordinates. Subtracting whole metres loses nothing; add the origin back to
    any coordinate that is written out.
    """
    las = _laspy().read(path)
    xyz = np.transpose(np.array([las.x, las.y, las.z]))
    origin = np.floor(xyz.min(axis=0))
    return las, xyz - origin, origin


def has(las, field):
    return field in las.point_format.dimension_names


def write(las, path, **fields):
    """Save `las` to `path` with the given per-point integer fields added or replaced."""
    for name, values in fields.items():
        if not has(las, name):
            las.add_extra_dim(_laspy().ExtraBytesParams(name=name, type="int32"))
        las[name] = values
    las.write(path)


def write_points(path, xyz, like):
    """Save (M, 3) points as a new LAS/LAZ file with the version and coordinate precision of `like`."""
    laspy = _laspy()
    header = laspy.LasHeader(point_format=like.header.point_format.id, version=like.header.version)
    header.scales, header.offsets = like.header.scales, like.header.offsets
    out = laspy.LasData(header)
    out.x, out.y, out.z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    out.write(path)
