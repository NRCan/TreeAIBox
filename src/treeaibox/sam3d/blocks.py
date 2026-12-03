"""Block tiling shared by every SAM 2.1-based task (from the training code)."""
import itertools

import numpy as np
import numpy_indexed as npi


def _origins_1d(n, w, s):
    """Start offsets of overlapping windows of width w, stride s, covering [0, n)."""
    if n <= w:
        return np.array([0], dtype=np.int64)
    o = np.arange(0, n - w + 1, s, dtype=np.int64)
    if o[-1] != n - w:                       # make sure the tail is fully covered
        o = np.append(o, n - w)
    return o


def overlapping_block_groups(vox_ijk, w, overlap_ratio):
    """Assign points to overlapping blocks. Works in 2-D or 3-D, dispatched by the
    number of columns in vox_ijk (TreeFilter tiles X-Y only -> 2-D; other tasks 3-D).

    overlap_ratio<=0 reproduces the original non-overlapping floor-division tiling
    (each point lands in exactly one block); overlap_ratio>0 yields overlapping,
    always-full-size blocks (the last block on each axis is anchored at n-w so the
    plot edge is fully covered). Returns (groups, centers_vox).
    """
    vox_ijk = np.asarray(vox_ijk)
    ndim = vox_ijk.shape[1]
    w = np.asarray(w, dtype=np.int64).reshape(-1)[:ndim]
    N = len(vox_ijk)

    if overlap_ratio <= 0:                   # exact baseline tiling (1 block / point)
        block_ijk = np.floor(vox_ijk / w).astype(np.int64)
        block_ids, groups = npi.group_by(block_ijk, np.arange(N))
        centers_vox = block_ids.astype(np.float64) * w + w / 2.0
        return list(groups), centers_vox

    s = np.maximum(1, np.round(w * (1.0 - overlap_ratio)).astype(np.int64))
    n = vox_ijk.max(axis=0) + 1
    O = [_origins_1d(int(n[a]), int(w[a]), int(s[a])) for a in range(ndim)]
    G = np.array([len(O[a]) for a in range(ndim)], dtype=np.int64)

    lo = np.empty((N, ndim), np.int64)
    hi = np.empty((N, ndim), np.int64)
    for a in range(ndim):
        v = vox_ijk[:, a]
        hi[:, a] = np.searchsorted(O[a], v, side='right') - 1
        lo[:, a] = np.minimum(np.searchsorted(O[a], v - int(w[a]), side='right'), hi[:, a])
    max_cand = int((hi - lo).max()) + 1

    pid_all = np.arange(N, dtype=np.int64)
    bid_chunks, pid_chunks = [], []
    for offs in itertools.product(range(max_cand), repeat=ndim):
        idxs = [np.minimum(lo[:, a] + offs[a], hi[:, a]) for a in range(ndim)]
        bid = idxs[0]
        for a in range(1, ndim):
            bid = bid * G[a] + idxs[a]
        bid_chunks.append(bid)
        pid_chunks.append(pid_all)
    bid = np.concatenate(bid_chunks)
    pid = np.concatenate(pid_chunks)

    key = np.unique(bid * N + pid)
    bid_u, pid_u = key // N, key % N
    block_ids, groups = npi.group_by(bid_u, pid_u)

    coords, rem = [None] * ndim, block_ids
    for a in range(ndim - 1, -1, -1):
        coords[a] = rem % G[a]
        rem = rem // G[a]
    centers_vox = np.stack([O[a][coords[a]] for a in range(ndim)], axis=1).astype(np.float64) + w / 2.0
    return list(groups), centers_vox
