"""QSM on small made-up trees: wood beyond a gap is reached, and separate pieces of wood are
cut into segments each on its own."""
import numpy as np

from treeaibox.qsm import applyQSM


def tube(start, end, radius, spacing, rng):
    """Points on the surface of a straight branch."""
    start, end = np.asarray(start, float), np.asarray(end, float)
    axis = end - start
    length = np.linalg.norm(axis)
    axis /= length
    u = np.cross(axis, [1.0, 0, 0] if abs(axis[0]) < 0.9 else [0, 1.0, 0])
    u /= np.linalg.norm(u)
    v = np.cross(axis, u)
    n = int(length / spacing) * max(6, int(2 * np.pi * radius / spacing))
    t, a = rng.uniform(0, length, n), rng.uniform(0, 2 * np.pi, n)
    return start + t[:, None] * axis + radius * (np.cos(a)[:, None] * u + np.sin(a)[:, None] * v)


def made_up_tree(gap):
    """An 8 m stem with one branch that leaves it at 4 m and is unseen for `gap` metres along its way.
    Returns points (x, y, z, stemcls: 2 stem, 1 other) and the mask of the branch beyond the gap."""
    rng = np.random.default_rng(0)
    stem = tube([0, 0, 0], [0, 0, 8], 0.1, 0.02, rng)
    near = tube([0.1, 0, 4.0], [0.6, 0, 4.5], 0.03, 0.02, rng)
    end = np.array([0.6, 0, 4.5]) + gap * np.array([1, 0, 1]) / np.sqrt(2)
    far = tube(end, end + [0.6, 0, 0.6], 0.03, 0.02, rng)
    points = np.vstack([stem, near, far])
    stemcls = np.r_[np.full(len(stem), 2.0), np.ones(len(near) + len(far))]
    beyond = np.r_[np.zeros(len(stem) + len(near), bool), np.ones(len(far), bool)]
    return np.c_[points, stemcls].astype(np.float32), beyond


def run(points):
    segments = applyQSM.initSegmentation(points, 20, 1.0, 4, 0.1)
    columns = np.c_[points[:, :3], points[:, 3] - points[:, 3].min(), segments].astype(np.float32)
    return segments, applyQSM.applyQSM(columns)


def test_wood_beyond_a_gap_is_reached():
    points, beyond = made_up_tree(gap=0.6)                 # wider than the 0.4 m the earlier version cut
    segments, (tree, centroids, branch, nodes) = run(points)
    assert (branch[beyond] > 0).all()                     # every point beyond the gap is on a branch
    assert len(tree) >= 2                                 # the stem and the branch
    stem_segments = np.unique(np.unique(segments, return_inverse=True)[1].ravel()[points[:, 3] > 1])
    assert sorted(tree[0]) == sorted(stem_segments)       # the stem path holds every stem segment,
    assert (np.diff(centroids[tree[0], 2]) > 0).all()     # from the bottom up


def test_separate_pieces_are_cut_on_their_own():
    rng = np.random.default_rng(1)
    pieces = [tube([x, 0, 0], [x, 0, 2], 0.03, 0.02, rng) for x in (0.0, 3.0, 6.0)]
    points = np.c_[np.vstack(pieces), np.ones(sum(map(len, pieces)))].astype(np.float32)
    segments = applyQSM.initSegmentation(points, 20, 1.0, 4, 0.1)
    which = np.repeat(np.arange(3), [len(p) for p in pieces])
    for s in np.unique(segments):                          # no segment spans two pieces
        assert len(np.unique(which[segments == s])) == 1
    assert len(np.unique(segments)) > 3                    # and each piece is cut, not kept whole
