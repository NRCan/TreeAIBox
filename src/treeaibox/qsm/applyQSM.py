"""QSM: the stems and branches of the trees in a cloud of wood points.

The rule: the wood is cut into small segments (cut pursuit; stem and other wood apart), one node per segment at its
centroid. Every piece of stem wood that stands on its own is the root of a tree: no other wood lies beneath its lowest
point (none more below it than beside it), and its top is more above its base than beside it. (A piece hanging in a
crown has the stem below it; a scrap of stem wood on the ground does not rise; a neighbouring tree's trunk, or a
sapling beside the stem, stands.) Every stem segment goes to the root it reaches by the cheapest path, and each tree's
stem is the longest of those paths. Every other segment goes home to the nearest stem by its shortest path over the
segments; the paths are taken longest first, and each, up to where it meets wood already taken, is one branch. Branch
heads are re-attached, small branches dropped, radii fitted per node.

Costs are soft. Two segments touch to a degree t = exp(-max(gap - reach, 0) / reach): gap is the smallest distance
between their points, reach the largest gap either segment bridges inside itself (the longest edge of its minimum
spanning tree). A gap no wider than the segments' own is full contact; beyond that, touching fades with the excess.
(The median distance to the nearest point is not the scale: along a scan line points lie millimetres apart while the
lines are centimetres apart, so ordinary contact across a line looked like a gap, and a co-dominant stem went home by
a 1.45 m jump to the other stem.) A link costs t (w d)^2 + (1 - t) d, d the distance between the centroids: nearly free
between touching segments, its length across a gap of an ordinary length (d^2 / step, step the median length of
touching links, so a long jump costs more than a chain of short links through the wood on the way). No link is cut and no path is limited in length, so every piece
of wood is reached; pieces of the wood apart from all their nearest segments are joined at their shortest gap.

Segments: the cut pursuit's energy (cutpursuit.py), solved by our own solver on weighted cells: cells of points much
closer together than any segment, each weighted by the points it stands for, links priced by the point links they
stand for, so the same optimum is sought with far fewer unknowns (one tree's 308,598 stem points as 12,374 cells: the
same segments, 2.9 s instead of 28 s for the whole step); it starts from the wood's connected pieces, so separate
pieces never share a segment. Links between segments are measured on the wood thinned to one point per cell of the
spacing its branch wood is scanned at; radii are fitted on all the points.
"""
import math
import numpy as np
import numpy_indexed as npi
import numpy_groupies as npg

from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra, minimum_spanning_tree
from scipy.spatial import cKDTree
from scipy import interpolate
from scipy.signal import medfilt

from circle_fit import riemannSWFLa

from .cutpursuit import segment


import xml.etree.ElementTree as ET
from xml.dom import minidom


def stemsOf(tree):
    """The stems among the paths of tree (the stems listed first) and the path holding each node. A stem holds all its
    nodes, a branch all but its first, the node it leaves from, which the path it leaves holds; so a stem is a path
    whose first node no path holds. Returns the stems' indices and {node: index of the path holding it}."""
    owner = {node: i for i, path in enumerate(tree) for node in path[1:]}
    stems = []
    for i, path in enumerate(tree):
        if path[0] not in owner:
            owner[path[0]] = i
            stems.append(i)
    return stems, owner


def saveTreeToXML(tree_list,attribute_list,filename):
    """Write the paths (the stems first) as nested branches: one level-1 branch per stem, that is per tree, and every
    other branch inside the node it leaves from, starting with that node again (with the parent's radius there).
    (The earlier writer kept branches by the node they leave from, so of several branches leaving one node only one
    was written: 6 of one tree's 157 branches.)"""
    stems, owner = stemsOf(tree_list)
    children = {}
    for i, path in enumerate(tree_list):
        if i not in stems:
            children.setdefault((owner[path[0]], path[0]), []).append(i)
    root = ET.Element("tree")
    branch_ids = iter(range(1, len(tree_list) + 1))

    def add_node(branch, node, prev_node, level, attr):
        return ET.SubElement(branch, "node", {
            "id": str(node),
            "prev_node": str(prev_node),
            "level": str(level),
            "x": f"{attr[0]:.6f}",
            "y": f"{attr[1]:.6f}",
            "z": f"{attr[2]:.6f}",
            "radius": f"{attr[3]:.6f}"
        })

    def write(container, i, level, prev_node):
        path, attrs = list(tree_list[i]), attribute_list[i]
        stem = owner[path[0]] == i
        branch = ET.SubElement(container, "branch", id=str(next(branch_ids)), parent_node=str(-1 if stem else path[0]), level=str(level))
        if not stem:
            parent = owner[path[0]]
            add_node(branch, path[0], prev_node, level, attribute_list[parent][list(tree_list[parent]).index(path[0])])
            prev_node = path[0]
            path, attrs = path[1:], attrs[1:]
        for node, attr in zip(path, attrs):
            node_elem = add_node(branch, node, prev_node, level, attr)
            for child in children.get((i, node), []):
                write(node_elem, child, level + 1, prev_node)
            prev_node = node

    for i in stems:
        write(root, i, 1, -1)
    xml_str = minidom.parseString(ET.tostring(root)).toprettyxml(indent="  ")
    with open(filename, "w", encoding="utf-8") as file:
        file.write(xml_str)


def removeNanVerticesAndAdjustFaces(vertices, faces):
    vertices = np.array(vertices)
    faces = np.array(faces)
    valid_indices = ~np.isnan(vertices).any(axis=1)
    index_map = np.cumsum(valid_indices) - 1
    filtered_vertices = vertices[valid_indices]
    adjusted_faces = index_map[faces]
    valid_faces = adjusted_faces[~(adjusted_faces < 0).any(axis=1)]
    return filtered_vertices.tolist(), valid_faces.tolist()

def saveTreeToObj(tree_centroid_radius,fname, interval_distance=0.05, num_sides=16):
    all_vertices = []
    all_faces = []
    vertex_offset = 0
    for curve_nodes in tree_centroid_radius:
        if len(curve_nodes) <= 3:
            vertices, faces = createLineTube(curve_nodes, interval_distance, num_sides)
        else:
            vertices, faces = createBezierTube(curve_nodes, interval_distance, num_sides)
        # Remove NaN vertices and adjust faces
        vertices, faces = removeNanVerticesAndAdjustFaces(vertices, faces)
        # Adjust face indices based on the current vertex offset
        adjusted_faces = [(f[0] + vertex_offset, f[1] + vertex_offset,
                           f[2] + vertex_offset, f[3] + vertex_offset) for f in faces]
        all_vertices.extend(vertices)
        all_faces.extend(adjusted_faces)
        vertex_offset += len(vertices)
    # Export to OBJ
    with open(fname, 'w') as f:
        for vertex in all_vertices:
            f.write(f"v {vertex[0]} {vertex[1]} {vertex[2]}\n")
        for face in all_faces:
            f.write(f"f {face[0] + 1} {face[1] + 1} {face[2] + 1} {face[3] + 1}\n")

def createLineTube(nodes, interval_distance=0.1, num_sides=16):
    coords = np.array([node[:3] for node in nodes])
    radii = np.array([node[3] for node in nodes])

    # Extend the start and end points
    start_extension = coords[0] - 0.5 * (coords[1] - coords[0])
    end_extension = coords[-1] + 0.5 * (coords[-1] - coords[-2])

    extended_coords = np.vstack((start_extension, coords, end_extension))

    # Extend radii (using the same radius for extended points)
    extended_radii = np.hstack((radii[0], radii, radii[-1]))

    # Calculate total length of the extended path
    path_length = np.sum(np.linalg.norm(np.diff(extended_coords, axis=0), axis=1))

    # Calculate number of segments based on interval distance
    num_segments = max(2, int(path_length / interval_distance))

    # Generate points along the extended line
    t = np.linspace(0, 1, num_segments)
    points = np.array([np.interp(t, np.linspace(0, 1, len(extended_coords)), extended_coords[:, i]) for i in range(3)]).T

    # Interpolate radii along the extended line
    interpolated_radii = np.interp(t, np.linspace(0, 1, len(extended_radii)), extended_radii)

    return generateTubeMesh(points, interpolated_radii, num_sides)


def createBezierTube(nodes, interval_distance=0.1, num_sides=16):
    coords = np.array([node[:3] for node in nodes])
    radii = np.array([node[3] for node in nodes])

    # Extend the start and end points
    start_extension = coords[0] - 0.5 * (coords[1] - coords[0])
    end_extension = coords[-1] + 0.5 * (coords[-1] - coords[-2])

    extended_coords = np.vstack((start_extension, coords, end_extension))

    # Extend radii (using the same radius for extended points)
    extended_radii = np.hstack((radii[0], radii, radii[-1]))

    # Generate initial Bezier curve with a reasonable number of points
    initial_points = 100
    t_initial = np.linspace(0, 1, initial_points)
    tck, u = interpolate.splprep(extended_coords.T, s=0)
    points_initial = np.array(interpolate.splev(t_initial, tck)).T

    # Calculate total length of the path
    path_length = np.sum(np.linalg.norm(np.diff(points_initial, axis=0), axis=1))

    # Calculate number of segments based on interval distance
    num_segments = max(2, int(path_length / interval_distance))

    # Generate final points
    t = np.linspace(0, 1, num_segments)
    points = np.array(interpolate.splev(t, tck)).T

    # Interpolate radii along the curve
    radii_interpolator = interpolate.interp1d(np.linspace(0, 1, len(extended_radii)), extended_radii)
    interpolated_radii = radii_interpolator(t)

    return generateTubeMesh(points, interpolated_radii, num_sides)

def generateTubeMesh(points, radii, num_sides):#there might be bugs in this function
    vertices = []
    faces = []
    num_segments = len(points)
    for i in range(num_segments):
        if i < num_segments - 1:
            direction = points[i + 1] - points[i]
        else:
            direction = points[i] - points[i - 1]
        # Create orthonormal basis
        z_axis = direction / np.linalg.norm(direction)
        x_axis = np.array([1, 0, 0])
        if np.allclose(z_axis, x_axis):
            x_axis = np.array([0, 1, 0])
        y_axis = np.cross(z_axis, x_axis)
        x_axis = np.cross(y_axis, z_axis)
        x_axis /= np.linalg.norm(x_axis)
        y_axis /= np.linalg.norm(y_axis)
        # Generate circle points
        for j in range(num_sides):
            angle = 2 * math.pi * j / num_sides
            x = radii[i] * math.cos(angle)
            y = radii[i] * math.sin(angle)
            point = points[i] + x * x_axis + y * y_axis
            vertices.append(point)
        # Generate faces
        if i < num_segments - 1:
            for j in range(num_sides):
                j_next = (j + 1) % num_sides
                v1 = i * num_sides + j
                v2 = i * num_sides + j_next
                v3 = (i + 1) * num_sides + j_next
                v4 = (i + 1) * num_sides + j
                faces.append((v1, v2, v3, v4))
    return vertices, faces

def thinningCell(xyz, stem):
    """The spacing the branch wood is scanned at: the median distance from a point to its nearest distinct point,
    over the wood that is not stem (over the stem when there is no other wood). 0 when it cannot be measured."""
    part = np.unique(xyz[~stem] if np.count_nonzero(~stem) > 1 else xyz, axis=0)
    if len(part) < 2:
        return 0.0
    return float(np.median(cKDTree(part).query(part, k=2)[0][:, 1]))


def thin(xyz, cell, key=None):
    """One point per cell of the given size (the mean of its points), cells split further by key if given. Returns
    the kept points, their key, and for every input point the index of its kept point."""
    if cell <= 0 or len(xyz) == 0:
        return xyz, key, np.arange(len(xyz))
    ijk = np.floor((xyz - xyz.min(0)) / cell).astype(np.int64)
    if key is not None:
        ijk = np.c_[ijk, key]
    _, back = np.unique(ijk, axis=0, return_inverse=True)
    back = back.ravel()
    m = int(back.max()) + 1
    kept = np.stack([np.bincount(back, xyz[:, k], m) for k in range(3)], 1) / np.bincount(back, minlength=m)[:, None]
    kept_key = None
    if key is not None:
        kept_key = np.zeros(m, key.dtype)
        kept_key[back] = key
    return kept.astype(xyz.dtype), kept_key, back


def initSegmentation(pts,K_stem=5,reg_strength_stem=1.0,K_branch=10,reg_strength_branch=1.0,progress_callback=lambda x: None):
    """Segments of the wood points pts (x, y, z, stemcls: above 1 for stem points), stem and other wood apart, each
    with its own neighbours (K) and strength (cutpursuit.segment); stem wood also kept in whole rings where thick."""
    progress_callback(0)
    init_segs = np.zeros(len(pts), dtype=np.int32)
    stem = pts[:, -1] > 1.0
    init_segs[stem] = segment(pts[stem, :3], K_stem, reg_strength_stem, rings=True)
    progress_callback(50)
    first = int(init_segs[stem].max()) + 1 if stem.any() else 0
    init_segs[~stem] = segment(pts[~stem, :3], K_branch, reg_strength_branch) + first
    progress_callback(100)
    return init_segs


def refineBranchHead(tree,segs_centroids,n_stems):
    """Re-attach each branch's head (its junction) to the nearby junction its direction continues best, among those no
    farther from the branch's first node than its own junction: a kink is straightened, the link never lengthened.
    Only junctions on paths listed before the branch are taken, as a branch always leaves a path listed before it:
    taking one on the branch itself, or on a branch leaving it, made a loop (one tree lost 57 of its 136 branches
    from the XML that way). The stems (the first n_stems paths) are left alone: a stem's first node is the root of its
    tree, and moving it left the lowest stem as a separate branch."""
    branch_path_idx=np.array([i for i,path in enumerate(tree) if i>=n_stems and len(path)>2])
    if len(branch_path_idx)==0:
        return tree
    branch_head_segment=np.array([tree[i][:3] for i in branch_path_idx])
    branch_head_pts=segs_centroids[branch_head_segment[:,0]][:, :3]
    branch_head_previous_pts=segs_centroids[branch_head_segment[:, 1]][:, :3]
    branch_head_previous_previous_pts=segs_centroids[branch_head_segment[:, 2]][:, :3]
    branch_head_previous_dir=branch_head_previous_previous_pts-branch_head_previous_pts
    branch_head_previous_dir=branch_head_previous_dir/np.linalg.norm(branch_head_previous_dir, axis=-1)[:, np.newaxis]
    own_link=np.linalg.norm(branch_head_previous_pts-branch_head_pts, axis=1)
    owner={node: i for i, path in enumerate(tree) for node in (path if i<n_stems else path[1:])}
    head_owner=np.array([owner[node] for node in branch_head_segment[:, 0]])

    kdtree = cKDTree(branch_head_pts)
    branch_head_nn_distances, branch_head_nn_indices = kdtree.query(branch_head_previous_pts, k=min(4, len(branch_head_pts)))
    branch_head_nn_distances = branch_head_nn_distances.reshape(len(branch_head_pts), -1)
    branch_head_nn_indices = branch_head_nn_indices.reshape(len(branch_head_pts), -1)
    for i in range(len(branch_head_previous_pts)):
        valid_i=np.flatnonzero((branch_head_nn_distances[i]>0) & (branch_head_nn_distances[i]<=own_link[i])     # not itself, not farther,
                               & (head_owner[branch_head_nn_indices[i]]<branch_path_idx[i]))                       # no loop
        if len(valid_i)>0:
            branch_head_vec=(branch_head_previous_pts[i]-branch_head_pts[branch_head_nn_indices[i, valid_i]])
            branch_head_dir=branch_head_vec/np.linalg.norm(branch_head_vec, axis=-1)[:, np.newaxis]
            best=valid_i[np.argmax(branch_head_dir@branch_head_previous_dir[i])]      # the straightest continuation
            tree[branch_path_idx[i]][0]=branch_head_segment[branch_head_nn_indices[i,best],0]
    return tree

def recreateTreePath(stems,graph,n):
    """The branches: every segment goes home to the nearest node of a stem by its shortest path over graph; the paths
    are taken longest first, and each, up to where it meets a segment already taken, is one branch. Returns the paths
    (the stems first, then the branches, each from its junction outwards) and the path of each of the n segments,
    counted from 1 (0: none)."""
    targets = np.concatenate(stems)
    cost, predecessors, _ = dijkstra(graph, directed=False, indices=targets, min_only=True, return_predecessors=True)
    used = np.zeros(n, bool)
    used[targets] = True
    tree = [[int(node) for node in stem] for stem in stems]
    segs_labels = np.zeros(n)
    for i, stem in enumerate(stems):
        segs_labels[stem] = i + 1
    reached = np.flatnonzero(np.isfinite(cost) & ~used)
    for start in reached[np.argsort(cost[reached])[::-1]]:
        path = []
        current = int(start)
        while not used[current]:
            path.append(current)
            used[current] = True
            current = int(predecessors[current])
        if path:
            path.append(current)                                  # the junction: a node already taken
            tree.append(path[::-1])
            segs_labels[path[:-1]] = len(tree)
    return tree, segs_labels

def cleanTree(tree,segs_centroids_counts,segs_labels,min_pts,n_stems):
    """Drop branches of a single segment holding fewer than min_pts points (applyQSM: the segment graph's neighbourhood
    size, so a piece smaller than one neighbourhood, which cannot hold one point's links, counts as noise), unless
    another branch leaves from it. The stems (the first n_stems paths) are kept."""
    heads = {path[0] for path in tree}
    keep_idx=[]
    for i,path in enumerate(tree):
        if i>=n_stems and len(path)<3 and segs_centroids_counts[path[-1]] < min_pts and path[-1] not in heads:
            segs_labels[path[1:]]=0.0
            continue
        keep_idx.append(i)
    tree=[tree[idx] for idx in keep_idx]
    return tree,segs_labels

def calculateRadius(pts,tree,segs_centroids):
    """Radius per node: a circle fit across the path where it fits, else the median distance of the segment's points
    from its centre across the path; a segment of a single point takes its path's median radius."""
    _, segs_centroids_group = npi.group_by(pts[:, -1].astype(np.int32), np.arange(len(pts[:, -1])))
    tree_centroid_radius=[]
    for path in tree:
        path_centroid_radius=[]
        segs_centroid_vec=segs_centroids[path[1:]]-segs_centroids[path[:-1]]
        segs_centroid_dir=segs_centroid_vec/np.linalg.norm(segs_centroid_vec, axis=-1)[:, np.newaxis]
        for i,node in enumerate(path[1:]):
            if len(segs_centroids_group[node]) > 4:
                #project to the horizontal plane and circle fitting
                segs_vec = pts[segs_centroids_group[node],:3]-segs_centroids[node,:3]
                segs_prj = np.dot(segs_vec, segs_centroid_dir[i,:3])
                segs_prj_2d=pts[segs_centroids_group[node],:2] - np.outer(segs_prj, segs_centroid_dir[i,:3])[:, :2]
                r0=np.median(np.sqrt(np.sum(np.power(segs_prj_2d-np.mean(segs_prj_2d,0),2),axis=1)))
                xc, yc, r, sigma = riemannSWFLa(segs_prj_2d)
                if sigma/r>0.3:#only fit circles when the branches or stems are large enough
                    path_centroid_radius.append(np.array([segs_centroids[node,0],segs_centroids[node,1],segs_centroids[node,2],r0]))
                else:
                    # path_centroid_radius.append(np.array([xc,yc,segs_centroids[node,2],np.minimum(r,r0*1.2)]))
                    path_centroid_radius.append(np.array([segs_centroids[node,0],segs_centroids[node,1],segs_centroids[node,2],np.minimum(r,r0*1.2)]))
            elif len(segs_centroids_group[node]) > 1:
                segs_vec = pts[segs_centroids_group[node],:3]-segs_centroids[node,:3]
                across = segs_vec - np.outer(segs_vec @ segs_centroid_dir[i,:3], segs_centroid_dir[i,:3])
                path_centroid_radius.append(np.array([segs_centroids[node,0],segs_centroids[node,1],segs_centroids[node,2],np.median(np.linalg.norm(across, axis=1))]))
            else:
                path_centroid_radius.append(np.array([segs_centroids[node,0],segs_centroids[node,1],segs_centroids[node,2],np.nan]))
        radii = np.array([node[3] for node in path_centroid_radius])
        if np.isnan(radii).any():
            fill = np.nanmedian(radii) if np.isfinite(radii).any() else float(np.median(np.linalg.norm(np.diff(segs_centroids[path,:3], axis=0), axis=1))) / 2
            for k in np.flatnonzero(np.isnan(radii)):
                path_centroid_radius[k][3] = fill

        if len(path_centroid_radius)>3:
            # Apply moving median filter to the radii
            radii = np.array([node[3] for node in path_centroid_radius])
            filtered_radii = medfilt(radii, kernel_size=3)
            for i, filtered_radius in enumerate(filtered_radii):
                path_centroid_radius[i][3] = filtered_radius

        path_centroid_radius.insert(0,np.array([segs_centroids[path[0],0],segs_centroids[path[0],1],segs_centroids[path[0],2],path_centroid_radius[0][-1]]))
        tree_centroid_radius.append(path_centroid_radius)
    return tree_centroid_radius

def nearestOther(pts, label):
    """For every label, the nearest pair of points (one with the label, one without): returns (distance, point inside,
    point outside) per label, from 0. Neighbours are looked up 16 at a time; a label with no other label among them is
    looked up against all other points."""
    n = len(pts)
    m = int(label.max()) + 1
    tree = cKDTree(pts)
    d, j = tree.query(pts, k=min(16, n))
    d, j = d.reshape(n, -1), j.reshape(n, -1)
    other = label[j] != label[:, None]
    has = other.any(1)
    first = other.argmax(1)
    dist = np.where(has, d[np.arange(n), first], np.inf)
    partner = j[np.arange(n), first]
    best = np.full(m, np.inf)
    np.minimum.at(best, label, dist)
    inside, outside = np.full(m, -1), np.full(m, -1)
    at = np.flatnonzero(np.isfinite(dist) & (dist == best[label]))
    inside[label[at]], outside[label[at]] = at, partner[at]
    for g in np.flatnonzero(~np.isfinite(best)):
        mine, rest = np.flatnonzero(label == g), np.flatnonzero(label != g)
        if len(rest) == 0:
            continue
        dd, jj = cKDTree(pts[rest]).query(pts[mine])
        i = int(np.argmin(dd))
        best[g], inside[g], outside[g] = dd[i], mine[i], rest[jj[i]]
    return best, inside, outside


def segmentLinks(pts, seg, centroids, k):
    """The links between segments (seg: segment per point, from 0): each segment to its k nearest centroids, and the
    segments whose points are nearest neighbours; then every piece of touching segments (gap within reach) to the
    nearest wood outside it, measured between points; while the segments are still in pieces, each piece to the nearest
    wood outside it in the same way. (Pieces used to be joined only while the graph was disconnected, by centroid
    distance: a sparse piece reached by one long link was never offered its 20 cm neighbour, and the rule bridged 2 to
    4 m across empty crown.) Returns rows, cols, centroid distances, gaps between the segments' points, and the larger
    of the two segments' reach (the longest edge of the minimum spanning tree of its points' k-nearest-neighbour graph)."""
    n = len(centroids)
    d, j = cKDTree(centroids).query(centroids, k=min(k + 1, n))
    j = j.reshape(n, -1)
    pairs = np.c_[np.repeat(np.arange(n), j.shape[1] - 1), j[:, 1:].ravel()]
    _, pj = cKDTree(pts).query(pts, k=min(k + 1, len(pts)))
    pj = pj.reshape(len(pts), -1)
    a, b = np.repeat(seg, pj.shape[1] - 1), seg[pj[:, 1:]].ravel()
    pairs = np.unique(np.sort(np.r_[pairs, np.c_[a, b][a != b]], axis=1), axis=0)
    order = np.argsort(seg, kind="stable")
    members = np.split(order, np.cumsum(np.bincount(seg, minlength=n))[:-1])
    trees = [cKDTree(np.unique(pts[m], axis=0)) for m in members]

    def own_reach(t):
        if t.n < 2:
            return np.nan
        dd, jj = t.query(t.data, k=min(k + 1, t.n))
        g = coo_matrix((dd[:, 1:].ravel(), (np.repeat(np.arange(t.n), jj.shape[1] - 1), jj[:, 1:].ravel())), shape=(t.n, t.n))
        edges = minimum_spanning_tree(g).data
        return edges.max() if len(edges) else np.nan

    reach = np.array([own_reach(t) for t in trees])
    reach = np.where(np.isfinite(reach) & (reach > 0), reach, np.nanmedian(reach[reach > 0]))

    def gap(i, j):
        small, big = (i, j) if trees[i].n <= trees[j].n else (j, i)
        return float(trees[big].query(trees[small].data)[0].min())

    gaps = np.array([gap(i, j) for i, j in pairs])

    def bridges(piece):
        """Each piece's link to the nearest wood outside it (between points)."""
        dist_p, inside, outside = nearestOther(pts, piece[seg])
        ok = (inside >= 0) & (outside >= 0)
        new = np.sort(np.c_[seg[inside[ok]], seg[outside[ok]]], axis=1)
        return new, dist_p[ok]

    touching = gaps <= np.maximum(reach[pairs[:, 0]], reach[pairs[:, 1]])
    _, piece = connected_components(coo_matrix((np.ones(int(touching.sum())), (pairs[touching, 0], pairs[touching, 1])), shape=(n, n)), directed=False)
    new, new_gaps = bridges(piece)
    pairs, gaps = np.r_[pairs, new], np.r_[gaps, new_gaps]
    while True:
        m, piece = connected_components(coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n)), directed=False)
        if m == 1:
            break
        new, new_gaps = bridges(piece)
        pairs, gaps = np.r_[pairs, new], np.r_[gaps, new_gaps]
    key = pairs[:, 0].astype(np.int64) * n + pairs[:, 1]
    _, first = np.unique(key, return_index=True)
    pairs, gaps = pairs[first], gaps[first]
    dist = np.linalg.norm(centroids[pairs[:, 0]] - centroids[pairs[:, 1]], axis=1)
    return pairs[:, 0], pairs[:, 1], dist, gaps, np.maximum(reach[pairs[:, 0]], reach[pairs[:, 1]])


def softCost(dist, gaps, reach, weight_min_dist, step):
    """t (w d)^2 + (1 - t) d^2 / step, with t = exp(-max(gap - reach, 0) / reach) the degree to which two segments
    touch and step the ordinary length of a link (the median over touching links). Both parts grow with the square of
    the distance, so a path goes node by node and never skips (two short links cost less than one long one, the
    reason touching links were already squared); a gap of an ordinary length costs about its length, a long one more
    than a chain of short links through the wood on the way. (With gaps at their length, one straight 4 m jump across a
    sparse crown was never longer than the chain of pieces along the branch, and was taken.)"""
    t = np.exp(-np.maximum(gaps - reach, 0) / reach)
    return np.maximum(t * (weight_min_dist * dist) ** 2 + (1 - t) * dist ** 2 / step, 1e-12)


def findStems(centroids, stem_label, kept, kept_seg, rows, cols, dist, gaps, reach, step, weight_min_dist=0.05):
    """The stems, one per tree, as paths of segments from the root up, the tree with the most stem segments first.
    Pieces of stem wood are the stem segments in full contact (gap within reach), judged on the thinned wood kept
    (kept_seg: its segments). A piece stands on its own when no other wood lies beneath its lowest point (none more
    below it than beside it) and its top is more above its base than beside it; its lowest segment is the root of a
    tree. If none stands, the lowest stem segment is the root. Every stem segment goes to the root it reaches by the
    cheapest path; a tree's stem is the path to the one of its segments farthest along."""
    n = len(centroids)
    stem_seg = np.flatnonzero(stem_label > 0)
    if len(stem_seg) == 0:
        stem_seg = np.arange(n)
    is_stem = np.zeros(n, bool)
    is_stem[stem_seg] = True
    inside = is_stem[rows] & is_stem[cols]
    graph = csr_matrix((softCost(dist[inside], gaps[inside], reach[inside], weight_min_dist, step), (rows[inside], cols[inside])), shape=(n, n))
    full = inside & (gaps <= reach)
    _, piece = connected_components(coo_matrix((np.ones(int(full.sum())), (rows[full], cols[full])), shape=(n, n)), directed=False)
    kept_piece = np.where(is_stem[kept_seg], piece[kept_seg], -1)
    roots = []
    for p in np.unique(piece[stem_seg]):
        mine = kept_piece == p
        if not mine.any():
            continue
        base = kept[mine][np.argmin(kept[mine, 2])]
        top = kept[mine][np.argmax(kept[mine, 2])]
        other = kept[~mine]
        beneath = (base[2] - other[:, 2]) > np.linalg.norm(other[:, :2] - base[:2], axis=1)
        rises = top[2] - base[2] > np.linalg.norm(top[:2] - base[:2])
        if rises and not beneath.any():
            segs = stem_seg[piece[stem_seg] == p]
            roots.append(int(segs[np.argmin(centroids[segs, 2])]))
    if not roots:
        roots = [int(stem_seg[np.argmin(centroids[stem_seg, 2])])]
    cost, predecessors, sources = dijkstra(graph, directed=False, indices=roots, min_only=True, return_predecessors=True)
    reached = np.flatnonzero(np.isfinite(cost))
    along = np.zeros(n)
    for i in reached[np.argsort(cost[reached])]:
        if predecessors[i] >= 0:
            along[i] = along[predecessors[i]] + np.linalg.norm(centroids[i] - centroids[predecessors[i]])
    stems = []
    for r in roots:
        mine = reached[sources[reached] == r]
        path = [int(mine[np.argmax(along[mine])])]
        while predecessors[path[-1]] >= 0:
            path.append(int(predecessors[path[-1]]))
        stems.append((len(mine), np.array(path[::-1])))
    stems.sort(key=lambda s: -s[0])
    return [path for _, path in stems]


def applyQSM(pts,k_neighbors=6,progress_callback=lambda x: None):#pts[x,y,z,stemcls[stem:1],init_segs]
    """The trees from the wood points pts (x, y, z, stem: above 0 for stem points, segment). Returns the paths of
    segments (the stems first, one per tree), the segment centroids, the path of every point (counted from 1, 0: none)
    and every path's nodes with radii."""
    progress_callback(0)
    _, seg = np.unique(pts[:, -1].astype(np.int64), return_inverse=True)
    seg = seg.ravel()
    n = int(seg.max()) + 1
    pts = np.c_[pts[:, :-1], seg]
    segs_centroids = npg.aggregate(seg, pts[:, :3], axis=0, func=np.mean, size=n)
    segs_centroids_counts = npg.aggregate(seg, 1, size=n)
    stem_label = npg.aggregate(seg, pts[:, -2], func=np.max, size=n)
    kept, kept_seg, _ = thin(pts[:, :3], thinningCell(pts[:, :3], pts[:, -2] > 0), seg)
    rows, cols, dist, gaps, reach = segmentLinks(kept, kept_seg, segs_centroids, k_neighbors)
    progress_callback(30)

    touching = gaps <= reach
    step = float(np.median(dist[touching])) if touching.any() else float(np.median(dist))
    stems = findStems(segs_centroids, stem_label, kept, kept_seg, rows, cols, dist, gaps, reach, step)
    on_stem = np.zeros(n, bool)
    on_stem[np.concatenate(stems)] = True
    keep = ~(on_stem[rows] & on_stem[cols])                     # each stem is one path already
    graph = csr_matrix((softCost(dist[keep], gaps[keep], reach[keep], 0.03, step), (rows[keep], cols[keep])), shape=(n, n))
    progress_callback(50)

    tree, segs_labels = recreateTreePath(stems, graph, n)
    progress_callback(70)

    tree = refineBranchHead(tree, segs_centroids, len(stems))
    tree, segs_labels = cleanTree(tree, segs_centroids_counts, segs_labels, k_neighbors, len(stems))
    tree_centroid_radius = calculateRadius(pts, tree, segs_centroids)
    progress_callback(80)
    return tree, segs_centroids, segs_labels[seg].astype(np.int32), tree_centroid_radius


if __name__ == '__main__':
    # path_to_las = r"F:\prj\CC2\comp\test_data\branch\P5T1_clean.las"
    path_to_las = r"F:\prj\CC2\comp\cc-TreeAIBox-plugin\data\GUY05_000_stemcls_ref_woodcls2.laz"
    import os
    import laspy
    pcd_basename = os.path.basename(path_to_las)[:-4]
    las = laspy.read(path_to_las)

    columns = np.transpose([las.x, las.y, las.z,las.stemcls])
    columns=columns[las.branchcls>1]
    columns[:,:3]=columns[:,:3]-np.min(columns[:,:3],axis=0)
    init_segs_labels = initSegmentation(columns[:,:4], 20, 5.0, 3, 0.01)
    init_segs_labels0=np.zeros(len(las.x))
    init_segs_labels0[las.branchcls>1]=init_segs_labels
    las.add_extra_dim(laspy.ExtraBytesParams(name="init_segs2", type="int32", description="Predicted wood segs"))
    las.init_segs2 = init_segs_labels0
    las.write("tmp_woodsegs.laz")

    # columns = np.transpose([las.x, las.y, las.z,las.stemcls,las.init_segs])
    # columns=columns[las.branchcls>1.0]
    # # columns[:,-2]=columns[:,-2]-np.min(columns[:,-2])
    # tree, segs_centroids,segs_labels,tree_centroid_radius=applyQSM(columns)
    # saveTreeToObj(tree_centroid_radius, "tmp.obj")
    # xml_output = saveTreeToXML(tree,tree_centroid_radius,"tmp.xml")
