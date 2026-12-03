"""Tree-instance recovery for CrownOff: seed placement and the embedding
geodesic decode (from the training code: instance3d.py and crownOffSAM2Main.py)."""
import numpy as np
import numpy_groupies as npg
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree


def _knn_graph(xyz, k=24, max_2d=0.6, max_3d=1.2):
    """k-NN graph over METRIC node coords `xyz` (N,3), 2D+3D distance filtered and
    SYMMETRIZED. Returns (src, dst, d3) with both edge directions present (so a BF/
    Dijkstra reading D[src] from D[dst] traverses the edge either way). This is the
    SINGLE graph builder shared by the soft-BF training head, the per-voxel Dijkstra
    recovery, and the supervoxel recovery -> train and infer ride the exact same
    connectivity (the previous code trained on a 6-neighbour grid but inferred on this
    k-NN graph, an extrapolation that hurt the learned affinity)."""
    xyz = np.asarray(xyz, np.float64); N = len(xyz)
    if N < 2:
        z = np.zeros(0, np.int64)
        return z, z, np.zeros(0, np.float32)
    kdt = cKDTree(xyz)
    dist, idx = kdt.query(xyz, k=min(k + 1, N))
    idx = np.atleast_2d(idx); dist = np.atleast_2d(dist)
    s = np.repeat(np.arange(N), idx.shape[1] - 1); d = idx[:, 1:].ravel(); d3 = dist[:, 1:].ravel()
    d2 = np.linalg.norm(xyz[s, :2] - xyz[d, :2], axis=1)
    keep = (d2 < max_2d) & (d3 < max_3d) & (s != d)
    s, d, d3 = s[keep], d[keep], d3[keep]
    src = np.concatenate([s, d]); dst = np.concatenate([d, s]); w = np.concatenate([d3, d3])
    return src.astype(np.int64), dst.astype(np.int64), w.astype(np.float64)


def _dijkstra_assign(N, src, dst, cost, snode, seed_labels):
    """Multi-source Dijkstra label assignment shared by every geodesic recovery.
    One super-source node per UNIQUE seed label, wired at 0 cost to each of that
    label's seed nodes (so a label with many trunk voxels is a true multi-source).
    `src,dst` are already symmetric (from `_knn_graph`); super-source edges are added
    both ways. Each node takes the label of its lowest-cost reachable super-source
    (unreached -> 0). Returns labels (N,) in the ORIGINAL seed_labels space."""
    seed_labels = np.asarray(seed_labels)
    ulab, seed_col = np.unique(seed_labels, return_inverse=True)
    K = len(ulab)
    if N == 0 or K == 0:
        return np.zeros(N, np.int32)
    ss_src = (N + seed_col).astype(np.int64)
    ss_dst = np.asarray(snode, np.int64)
    asrc = np.concatenate([src, ss_src, ss_dst]).astype(np.int64)
    adst = np.concatenate([dst, ss_dst, ss_src]).astype(np.int64)
    aw = np.concatenate([np.asarray(cost, np.float64),
                         np.zeros(len(ss_src)), np.zeros(len(ss_src))])
    G = csr_matrix((aw, (asrc, adst)), shape=(N + K, N + K))
    Dmat = dijkstra(G, indices=np.arange(N, N + K), return_predecessors=False)[:, :N]
    best = np.argmin(Dmat, axis=0)
    mind = Dmat[best, np.arange(N)]
    return np.where(np.isinf(mind), 0, ulab[best]).astype(np.int32)


def _drop_small(labels, min_instance_voxels):
    """Zero out instances below the voxel-count floor; return (labels, n_instances). Uses a
    bool LUT indexed by label value (O(N) gather) instead of np.isin's O(N*|drop|) scan."""
    if labels.size == 0:
        return labels.astype(np.int32), 0
    if min_instance_voxels > 1:
        u, c = np.unique(labels, return_counts=True)
        small = (c < min_instance_voxels) & (u > 0)
        if small.any():
            drop_lut = np.zeros(int(labels.max()) + 1, bool)
            drop_lut[u[small]] = True
            labels = np.where(drop_lut[labels], 0, labels).astype(np.int32)
    return labels.astype(np.int32), int(len(np.unique(labels[labels > 0])))


def _emb_affinity(emb, src, dst, delta_v, delta_d):
    """Per-edge 'different tree?' affinity in [0,1] from learned embeddings:
    a = clip((||e_i-e_j|| - delta_v)/(delta_d - delta_v), 0, 1). 0 within a tree, 1
    across. With L2-normalised embeddings ||e||=1 the distance is bounded in [0,2],
    so delta_v/delta_d are on a fixed scale (no magnitude drift)."""
    de = np.linalg.norm(emb[src] - emb[dst], axis=1)
    return np.clip((de - delta_v) / max(delta_d - delta_v, 1e-6), 0.0, 1.0)


def recover_instances_geodesic_embed_3d(occ_ijk, emb, seeds_vox, seed_labels, min_res,
                                        k=24, max_2d=0.6, max_3d=1.2, alpha=50.0,
                                        delta_v=0.5, delta_d=3.0, min_instance_voxels=20):
    """Per-voxel embedding geodesic clustering -- the production decode. Builds the shared k-NN
    graph, sets each edge cost = dist*(1 + alpha*a_ij) with a_ij the PER-EDGE embedding affinity
    (`_emb_affinity`, the cross-tree signal a scalar boundary field can't express), then runs
    multi-source Dijkstra from the stem seeds.

    Args:
        occ_ijk:     (N,3) int occupied-voxel coords (ix,iy,iz).
        emb:         (N,d) per-occupied-voxel embedding.
        seeds_vox:   (S,3) int seed voxel coords; seeds of one tree share a label.
        seed_labels: (S,) int GLOBAL tree id of each seed.
        min_res:     (3,) voxel size (m) -> graph distances are metric.
    Returns:
        labels: (N,) int32 tree id per occupied voxel (0 = unreached/dropped), n_instances.
    """
    occ_ijk = np.asarray(occ_ijk); N = len(occ_ijk); seeds_vox = np.asarray(seeds_vox)
    if N == 0 or len(seeds_vox) == 0:
        return np.zeros(N, np.int32), 0
    res = np.asarray(min_res, np.float64)
    xyz = occ_ijk.astype(np.float64) * res
    emb = np.asarray(emb, np.float64).reshape(N, -1)
    src, dst, d3 = _knn_graph(xyz, k=k, max_2d=max_2d, max_3d=max_3d)
    cost = d3 * (1.0 + alpha * _emb_affinity(emb, src, dst, delta_v, delta_d))
    _, snode = cKDTree(xyz).query(seeds_vox.astype(np.float64) * res)
    labels = _dijkstra_assign(N, src, dst, cost, snode, seed_labels)
    return _drop_small(labels, min_instance_voxels)


def seeds_to_block_ijk(seeds_sh, sp_min, occ_ijk, nbmat_sz, min_res, anchor):
    """Map plot-shifted world tree locations -> block-local occupied voxel coords.

    seeds_sh : (K,3) tree locations in the SAME shifted frame as the block crop.
    sp_min   : (3,) the block crop's min (build_targets' `sp_min`) — same origin the
               GT `anchors` use, so seeds address the energy/fg grids consistently.
    occ_ijk  : (M,3) occupied voxel coords of the block (`t["ijk_u"]`, axes ix,iy,iz).

    Each seed's z is snapped to its (ix,iy) column's occupancy (base=lowest voxel,
    top=highest) so the watershed marker always lands on a foreground voxel; a seed
    whose exact column is empty snaps to the nearest occupied column within +/-2 vox
    and is dropped if none is found. Returns (seeds_blk (S,3) int ix,iy,iz, kept (S,)
    int) where kept[j] is the row of `seeds_sh` that produced seeds_blk[j] -> lets the
    caller relabel each watershed region with its GLOBAL tree id (consistent across
    overlapping blocks, so a tree spanning a seam keeps one id)."""
    if len(seeds_sh) == 0 or len(occ_ijk) == 0:
        return np.empty((0, 3), np.int64), np.empty((0,), np.int64)
    nx, ny = int(nbmat_sz[0]), int(nbmat_sz[1])
    base = np.full((nx, ny), -1, np.int64)               # per-column anchor z (vectorized)
    xy_lin = occ_ijk[:, 0].astype(np.int64) * ny + occ_ijk[:, 1]
    uxy_lin, inv = np.unique(xy_lin, return_inverse=True)
    zagg = npg.aggregate(inv, occ_ijk[:, 2], func='max' if anchor == "top" else 'min')
    base.reshape(-1)[uxy_lin] = zagg.astype(np.int64)
    ij = np.floor((seeds_sh[:, :2] - sp_min[:2]) / min_res[:2]).astype(np.int64)
    out, kept = [], []
    for s, (ix, iy) in enumerate(ij):
        if not (0 <= ix < nx and 0 <= iy < ny):
            continue                                      # seed outside this block
        if base[ix, iy] >= 0:
            out.append((ix, iy, int(base[ix, iy]))); kept.append(s); continue
        x0, x1 = max(0, ix - 2), min(nx, ix + 3)          # detected xy just off occupancy
        y0, y1 = max(0, iy - 2), min(ny, iy + 3)
        win = base[x0:x1, y0:y1]
        occ = np.argwhere(win >= 0)
        if not len(occ):
            continue
        j = int(np.argmin(np.abs(occ[:, 0] - (ix - x0)) + np.abs(occ[:, 1] - (iy - y0))))
        sx, sy = x0 + int(occ[j, 0]), y0 + int(occ[j, 1])
        out.append((sx, sy, int(base[sx, sy]))); kept.append(s)
    return np.array(out, np.int64).reshape(-1, 3), np.array(kept, np.int64)


def apply_geo_seeds(ijk_u, stem_u, seeds_blk, kept):
    """Apply-time geodesic seeds (no GT): the predicted-stem voxels labelled by their
    nearest TreeLoc tree (xy), plus the TreeLoc seed voxels themselves. Labels are the
    1-based GLOBAL tree id (kept+1), so the geodesic returns global ids directly."""
    sv = [np.asarray(seeds_blk, np.int64)]
    sl = [(np.asarray(kept, np.int64) + 1)]
    sm = np.flatnonzero(np.asarray(stem_u) > 0)
    if len(sm) and len(seeds_blk):
        stem_ijk = ijk_u[sm]
        _, nn = cKDTree(np.asarray(seeds_blk)[:, :2]).query(stem_ijk[:, :2])
        sv.append(stem_ijk.astype(np.int64)); sl.append(np.asarray(kept, np.int64)[nn] + 1)
    return np.vstack(sv), np.concatenate(sl)
