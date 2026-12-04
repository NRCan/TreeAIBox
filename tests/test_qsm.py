"""QSM on small made-up trees: wood beyond a gap is reached, two standing stems are two trees while a
piece of stem hanging above a gap is not, every branch is written to the XML, separate pieces of wood
are cut into segments each on its own, and the segmentation solver finds the energy's obvious optimum,
ignores duplicate points and keeps a thick trunk in whole rings."""
import xml.etree.ElementTree as ET

import numpy as np

from treeaibox.qsm import applyQSM, cutpursuit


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


def stem_of(tree, n_stems):
    """For every path, the stem it leaves from in the end (a branch's first node is held by the path it leaves)."""
    owner = {node: i for i, p in enumerate(tree) for node in (p if i < n_stems else p[1:])}
    found = []
    for i in range(len(tree)):
        while i >= n_stems:
            i = owner[tree[i][0]]
        found.append(i)
    return found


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


def test_two_standing_stems_are_two_trees_and_a_hanging_piece_is_not():
    rng = np.random.default_rng(5)
    parts = {
        "stem a": tube([0, 0, 0], [0, 0, 5], 0.1, 0.02, rng),
        "above the gap": tube([0, 0, 5.6], [0, 0, 8], 0.08, 0.02, rng),   # the stem a goes on, unseen for 0.6 m
        "branch a": tube([-0.1, 0, 3], [-1.0, 0, 3.9], 0.03, 0.02, rng),
        "stem b": tube([1.5, 0, 0.3], [1.5, 0, 4.3], 0.06, 0.02, rng),    # 1.5 m away, its foot 0.3 m higher
        "branch b": tube([1.56, 0, 2.5], [2.3, 0, 3.2], 0.02, 0.02, rng),
    }
    which = np.repeat(list(parts), [len(v) for v in parts.values()])
    stemcls = np.where(np.char.startswith(which.astype(str), "branch"), 1.0, 2.0)
    points = np.c_[np.vstack(list(parts.values())), stemcls].astype(np.float32)
    segments, (tree, centroids, path, nodes) = run(points)
    on = {k: np.unique(path[which == k]) for k in parts}
    assert len(on["stem a"]) == 1 and len(on["stem b"]) == 1 and on["stem a"][0] != on["stem b"][0]
    assert {on["stem a"][0], on["stem b"][0]} == {1, 2}                    # the first two paths: two stems
    assert (on["above the gap"] == on["stem a"][0]).all()                  # the hanging piece is stem a's top
    down = stem_of(tree, 2)
    seg = np.unique(segments, return_inverse=True)[1].ravel()
    for b, s_ in (("branch a", "stem a"), ("branch b", "stem b")):
        stems = {down[i] for i, p in enumerate(tree) if np.isin(p[1:], seg[which == b]).any()}
        assert stems == {on[s_][0] - 1}                                     # each branch on its own tree


def test_every_branch_is_written_to_the_xml(tmp_path):
    tree = [[0, 1, 2, 3], [10, 11, 12], [1, 4, 5], [1, 6, 7], [5, 8], [11, 13]]   # two leave node 1
    nodes = [np.c_[np.full((len(p), 3), float(i)), np.full(len(p), 0.1)] for i, p in enumerate(tree)]
    applyQSM.saveTreeToXML(tree, nodes, str(tmp_path / "t.xml"))
    root = ET.parse(tmp_path / "t.xml").getroot()
    assert len(root.findall(".//branch")) == len(tree)
    assert [b.get("level") for b in root.findall("branch")] == ["1", "1"]   # one stem per tree
    node5 = root.find(".//branch[@parent_node='1']/node[@id='5']")
    assert node5 is not None and node5.find("branch").get("parent_node") == "5"


def test_separate_pieces_are_cut_on_their_own():
    rng = np.random.default_rng(1)
    pieces = [tube([x, 0, 0], [x, 0, 2], 0.03, 0.02, rng) for x in (0.0, 3.0, 6.0)]
    points = np.c_[np.vstack(pieces), np.ones(sum(map(len, pieces)))].astype(np.float32)
    segments = applyQSM.initSegmentation(points, 20, 1.0, 4, 0.1)
    which = np.repeat(np.arange(3), [len(p) for p in pieces])
    for s in np.unique(segments):                          # no segment spans two pieces
        assert len(np.unique(which[segments == s])) == 1
    assert len(np.unique(segments)) > 3                    # and each piece is cut, not kept whole


def test_the_solver_splits_two_clusters_joined_by_one_weak_link():
    rng = np.random.default_rng(2)
    y = np.r_[rng.normal(0, 0.01, (30, 3)), rng.normal(1, 0.01, (30, 3))]
    w = np.ones(60)
    inside = [(i, j) for part in (range(30), range(30, 60)) for i in part for j in part if i < j]
    eu = np.array([a for a, _ in inside] + [0])
    ev = np.array([b for _, b in inside] + [30])
    lam = np.full(len(eu), 0.05)
    seg, F = cutpursuit.solve(y, w, eu, ev, lam)
    assert len(np.unique(seg)) == 2 and len(np.unique(seg[:30])) == 1 and len(np.unique(seg[30:])) == 1
    assert F < cutpursuit.energy(y, w, eu, ev, lam, np.zeros(60, np.int64))     # better than one segment


def test_duplicate_points_change_nothing():
    rng = np.random.default_rng(3)
    points = tube([0, 0, 0], [0, 0, 3], 0.1, 0.02, rng)
    once = cutpursuit.segment(points, 20, 1.0)
    twice = cutpursuit.segment(np.r_[points, points], 20, 1.0)
    assert len(np.unique(once)) > 1
    assert (twice[:len(points)] == once).all() and (twice[len(points):] == once).all()


def test_a_thick_trunk_is_cut_into_whole_rings_not_arcs():
    rng = np.random.default_rng(4)
    points = tube([0, 0, 0], [0, 0, 3], 1.2, 0.03, rng)          # far thicker than a fixed price keeps whole
    seg = cutpursuit.segment(points, 20, 1.0, rings=True)
    angle = np.arctan2(points[:, 1], points[:, 0])
    for s_ in np.unique(seg):
        mine = seg == s_
        if mine.sum() < 0.01 * len(points):
            continue
        sectors = np.unique(np.floor((angle[mine] + np.pi) / (2 * np.pi) * 36).astype(int))
        assert len(sectors) >= 0.8 * 36                             # each piece goes all round the trunk
