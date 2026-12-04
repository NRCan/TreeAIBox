"""The QSM's segmentation: the l0 cut pursuit (Landrieu & Obozinski, 2017), solved on weighted cells.

The energy, over all values x constant on connected pieces of the k-nearest-neighbour graph of the points:

    F(x) = sum_v w_v |y_v - x_v|^2  +  sum_(links uv) lam_uv [x_u != x_v]

With one node per point (w_v = 1) and a price of the strength per link, this is the energy cut_pursuit_py minimizes
for the QSM. Points much closer together than any segment can be are merged into cells: a cell's weight is the
number of points it stands for, at their mean, and a link between cells is priced at the strength times the number
of point links it stands for. For every segmentation that does not cut inside a cell the energy is then the same up
to a constant, so the same optimum is sought with far fewer unknowns. The cell is a twentieth of the piece length the
energy itself gives along a member, L = (6 K strength h)^(1/3), h the point spacing: boundaries fall within a
twentieth of a piece, and for fine settings the cell is about the spacing and the points are used as they are.
Duplicate points are counted once.

Thick members. With one price per link the energy itself cuts thick rings into arcs side by side: halving a ring
band of radius r and length L saves about 2.55 r^3 L / h^2 of distortion, while its two seams cost about
0.24 strength K^1.5 L / h (the links crossing a seam), so rings split once r^3 > 0.094 strength K^1.5 h (about 0.34 m
for the stem setting; seen on trunks of 0.5 to 1 m, with cut_pursuit_py on all points as well). Where a ring would
split, each link's price is raised by (r / r_limit)^3, exactly what keeps that ring whole; elsewhere nothing changes.
This is done for stem wood only (rings=True): in branch wood the measured radius is the size of a cluster of
branches, not of one member (one crown's branches, a few centimetres thick, measured 38 cm), and raising prices there
merged separate branches (361 segments became 187).
r is the local radius, measured from the points: around a point the middle eigenvalue of its neighbourhood's spread
grows with the neighbourhood's size s while the neighbourhood is a patch of bark (log-slope 2) and stops once it
wraps the member (log-slope 0); r is read where the slope first falls below 1 (r = sqrt(2 lambda_2)), on a pyramid
of cells so each level costs about the same. On trunks it agrees with circle fits within 1 to 3 cm.

Solver (working set): segments start as the graph's connected pieces, each at its weighted mean.
  split  every segment proposes two values (a weighted 2-means, started along its main direction); one s-t minimum
         cut decides, for all segments at once, which node takes which; the two values are refitted to their sides
         and the cut is solved again; segments become the connected pieces of each side
  merge  adjacent segments merge while merging lowers F, (W_A W_B / (W_A + W_B)) |x_A - x_B|^2 < lam(A, B), in
         rounds of mutual best pairs
  until F falls by less than a thousandth (relative) or nothing changes.
NumPy and SciPy only, one core.
"""
import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import breadth_first_order, connected_components, maximum_flow
from scipy.spatial import cKDTree

SPLIT_REFITS = 2
MAX_ROUNDS = 20
TOL = 1e-3


def energy(y, w, eu, ev, lam, seg):
    """F for a segmentation, each segment at the weighted mean of its nodes."""
    m = seg.max() + 1
    W = np.bincount(seg, w, m)
    mu = np.stack([np.bincount(seg, w * y[:, k], m) for k in range(y.shape[1])], 1) / W[:, None]
    return float(np.sum(w * np.sum((y - mu[seg]) ** 2, axis=1)) + np.sum(lam[seg[eu] != seg[ev]]))


def _pieces(n, eu, ev, keep):
    return connected_components(coo_matrix((np.ones(int(keep.sum())), (eu[keep], ev[keep])), shape=(n, n)), directed=False)[1]


def _means(y, w, seg, m):
    W = np.bincount(seg, w, m)
    return W, np.stack([np.bincount(seg, w * y[:, k], m) for k in range(y.shape[1])], 1) / np.maximum(W, 1e-300)[:, None]


def _min_cut(n, unary0, unary1, eu, ev, lam):
    """Labels (0 or 1) minimizing sum_v unary_label(v) + sum_(uv) lam_uv [label_u != label_v]."""
    base = np.minimum(unary0, unary1)
    # source side = label 0, sink side = label 1: a node on the sink side cuts its link from the source (its label-1
    # cost), a node on the source side cuts its link to the sink (its label-0 cost)
    cap = np.r_[unary1 - base, unary0 - base, lam, lam]
    scale = (2 ** 27) / max(cap.max() if len(cap) else 1.0, 1e-300)
    s, t = n, n + 1
    rows = np.r_[np.full(n, s), np.arange(n), eu, ev]
    cols = np.r_[np.arange(n), np.full(n, t), ev, eu]
    ci = np.round(cap * scale).astype(np.int32)
    keep = ci > 0
    g = csr_matrix((ci[keep], (rows[keep], cols[keep])), shape=(n + 2, n + 2))
    g.sum_duplicates()
    residual = (g - maximum_flow(g, s, t, method="dinic").flow).tocsr()
    residual.data = (residual.data > 0).astype(np.int8)
    residual.eliminate_zeros()
    label = np.ones(n + 2, np.int8)
    label[breadth_first_order(residual, s, directed=True, return_predecessors=False)] = 0
    return label[:n]


def solve(y, w, eu, ev, lam):
    """Segment id per node, and the energy reached. y: (n, D) values, w: node weights, eu/ev: links, lam: prices."""
    n, D = y.shape
    seg = _pieces(n, eu, ev, np.ones(len(eu), bool))
    F = energy(y, w, eu, ev, lam, seg)
    for _ in range(MAX_ROUNDS):
        m = seg.max() + 1
        W, mu = _means(y, w, seg, m)
        c = y - mu[seg]
        cov = np.zeros((m, D, D))
        np.add.at(cov, seg, w[:, None, None] * (c[:, :, None] * c[:, None, :]))
        cov /= np.maximum(W, 1e-300)[:, None, None]
        val, vec = np.linalg.eigh(cov)
        d = vec[:, :, -1] * np.sqrt(np.maximum(val[:, -1], 0))[:, None]
        values = [mu - d, mu + d]
        inside = seg[eu] == seg[ev]
        for _ in range(SPLIT_REFITS):
            lab = _min_cut(n, w * np.sum((y - values[0][seg]) ** 2, axis=1), w * np.sum((y - values[1][seg]) ** 2, axis=1),
                           eu[inside], ev[inside], lam[inside])
            for k in (0, 1):
                on = lab == k
                Wk = np.bincount(seg[on], w[on], m)
                Sk = np.stack([np.bincount(seg[on], w[on] * y[on, j], m) for j in range(D)], 1)
                has = Wk > 0
                values[k][has] = Sk[has] / Wk[has, None]
        new = _pieces(n, eu, ev, inside & (lab[eu] == lab[ev]))
        while True:
            mm = new.max() + 1
            Wn, mun = _means(y, w, new, mm)
            A, B = new[eu], new[ev]
            cut = A != B
            key = np.minimum(A[cut], B[cut]).astype(np.int64) * mm + np.maximum(A[cut], B[cut])
            uk, inv = np.unique(key, return_inverse=True)
            price = np.bincount(inv.ravel(), lam[cut])
            A, B = uk // mm, uk % mm
            gain = (Wn[A] * Wn[B] / (Wn[A] + Wn[B])) * np.sum((mun[A] - mun[B]) ** 2, axis=1) - price
            neg = gain < 0
            if not neg.any():
                break
            A, B, gain = A[neg], B[neg], gain[neg]
            r, p, g = np.r_[A, B], np.r_[B, A], np.r_[gain, gain]
            order = np.lexsort((p, g, r))
            first = order[np.r_[True, r[order][1:] != r[order][:-1]]]
            partner = np.full(mm, -1)
            partner[r[first]] = p[first]
            regions = r[first]
            mutual = regions[(partner[partner[regions]] == regions) & (regions < partner[regions])]
            if not len(mutual):
                break
            target = np.arange(mm)
            target[partner[mutual]] = mutual
            new = np.unique(target[new], return_inverse=True)[1].ravel()
        F_new = energy(y, w, eu, ev, lam, new)
        if F_new < F:
            seg, F_old, F = new, F, F_new
            if F > F_old * (1 - TOL):
                break
        else:
            break
    return seg, F


def weighted_cells(xyz, K, strength, cell):
    """The cut-pursuit problem on cells: node values (means), weights (points), links and their prices (strength x
    point links), and each point's cell."""
    n = len(xyz)
    _, nn = cKDTree(xyz).query(xyz, k=min(K + 1, n))
    nn = nn.reshape(n, -1)
    ijk = np.floor((xyz - xyz.min(0)) / cell).astype(np.int64)
    _, cid = np.unique(ijk, axis=0, return_inverse=True)
    cid = cid.ravel()
    m = cid.max() + 1
    w = np.bincount(cid, minlength=m).astype(np.float64)
    y = np.stack([np.bincount(cid, xyz[:, k], m) for k in range(3)], 1) / w[:, None]
    cu, cv = np.repeat(cid, nn.shape[1] - 1), cid[nn[:, 1:].ravel()]
    keep = cu != cv
    key, cnt = np.unique(np.minimum(cu[keep], cv[keep]).astype(np.int64) * m + np.maximum(cu[keep], cv[keep]), return_counts=True)
    return y, w, key // m, key % m, strength * cnt.astype(np.float64), cid


def _thin(xyz, w, cell):
    ijk = np.floor((xyz - xyz.min(0)) / cell).astype(np.int64)
    _, back = np.unique(ijk, axis=0, return_inverse=True)
    back = back.ravel()
    m = back.max() + 1
    W = np.bincount(back, w, m)
    return np.stack([np.bincount(back, w * xyz[:, k], m) for k in range(3)], 1) / W[:, None], W, back


def local_radius(xyz, w):
    """The radius of the wood around every point of xyz (weights w), floored at the points' spacing (module text)."""
    u = xyz
    h = float(np.median(cKDTree(u).query(u, k=2)[0][:, 1]))
    n = len(xyz)
    r = np.full(n, np.nan)
    prev = None
    s = 2 * h
    top = np.ptp(xyz, axis=0).max()
    while s < top and np.isnan(r).any():
        level, wl, back = _thin(xyz, w, s / 4)
        m = len(level)
        pairs = cKDTree(level).query_pairs(s, output_type="ndarray")
        rows = np.r_[pairs[:, 0], pairs[:, 1], np.arange(m)]
        cols = np.r_[pairs[:, 1], pairs[:, 0], np.arange(m)]
        M = coo_matrix((wl[cols], (rows, cols)), shape=(m, m)).tocsr()
        Wm = np.asarray(M.sum(1)).ravel()
        mu = (M @ level) / Wm[:, None]
        xx = np.stack([level[:, i] * level[:, j] for i in range(3) for j in range(3)], 1)
        cov = ((M @ xx) / Wm[:, None]).reshape(m, 3, 3) - mu[:, :, None] * mu[:, None, :]
        lam2 = np.maximum(np.linalg.eigvalsh(cov)[:, 1], 0)[back]
        if prev is not None:
            bent = (lam2 < 2 * prev) & np.isnan(r)
            r[bent] = np.sqrt(2 * lam2[bent])
        prev = lam2
        s *= 2
    r[np.isnan(r)] = np.sqrt(2 * prev[np.isnan(r)]) if prev is not None else h
    return np.maximum(r, h)


def segment(xyz, K, strength, rings=False):
    """Segment id (from 0) for every point of xyz: the QSM's cut pursuit with K neighbours and this strength; rings:
    raise the link price where the energy would cut a thick ring into arcs (for stem wood, see the module text)."""
    xyz = np.asarray(xyz, np.float64)
    if len(xyz) == 0:
        return np.zeros(0, np.int64)
    u, back = np.unique(xyz, axis=0, return_inverse=True)
    back = back.ravel()
    if len(u) <= K + 1:
        return np.zeros(len(xyz), np.int64)
    h = float(np.median(cKDTree(u).query(u, k=2)[0][:, 1]))
    L = (6 * K * strength * h) ** (1 / 3)
    y, w, eu, ev, lam, cid = weighted_cells(u, K, strength, max(L / 20, h / 2))
    if rings:
        r = local_radius(y, w)
        r_limit = (0.094 * strength * K ** 1.5 * h) ** (1 / 3)
        lam = lam * np.maximum(1.0, ((r[eu] + r[ev]) / 2 / r_limit) ** 3)
    seg, _ = solve(y, w, eu, ev, lam)
    return np.unique(seg[cid], return_inverse=True)[1].ravel()[back]
