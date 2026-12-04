"""QSM: the stem and branches of one tree from its wood points.

The rule: the wood is cut into small segments (cut pursuit; stem and other wood apart), one node per segment at its
centroid. The stem is the longest of the shortest paths from the lowest stem segment. Every other segment goes home
to the stem by its shortest path over the segments; the paths are taken longest first, and each, up to where it meets
wood already taken, is one branch. Branch heads are re-attached, small branches dropped, radii fitted per node.

Costs are soft. Two segments touch to a degree t = exp(-max(gap - reach, 0) / reach): gap is the smallest distance
between their points, reach the largest gap either segment bridges inside itself (the longest edge of its minimum
spanning tree). A gap no wider than the segments' own is full contact; beyond that, touching fades with the excess.
(The median distance to the nearest point is not the scale: along a scan line points lie millimetres apart while the
lines are centimetres apart, so ordinary contact across a line looked like a gap, and a co-dominant stem went home by
a 1.45 m jump to the other stem.) A link costs t (w d)^2 + (1 - t) d, d the distance between the centroids: nearly free
between touching segments, its length across a gap. No link is cut and no path is limited in length, so every piece
of wood is reached; pieces of the wood apart from all their nearest segments are joined at their shortest gap.

The segments and the links are found on the wood thinned to one point per cell, the cell being the spacing the branch
wood is scanned at: the whole tree is then sampled evenly, at the detail of its thinnest wood, so a densely scanned
trunk is cut like a sparse one, and the time follows the size of the tree, not the number of points (cut pursuit on
the stem points took about 90 % of the time; one 2.1-million-point tree thins to 181,000). Every point then takes the
segment of its cell; radii are fitted on all the points.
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

import cut_pursuit_py
from circle_fit import riemannSWFLa


import xml.etree.ElementTree as ET
from xml.dom import minidom


def saveTreeToXML(tree_list,attribute_list,filename):
    root = ET.Element("tree")
    branches = {}
    branch_id_counter = 1
    for branch, attrs in zip(tree_list, attribute_list):
        branches[branch[0]] = (branch, attrs)

    def create_branch(parent_node, nodes, attrs, level, prev_node_in_parent):
        nonlocal branch_id_counter
        branch = ET.SubElement(root, "branch", id=str(branch_id_counter), parent_node=str(parent_node), level=str(level))
        branch_id_counter += 1
        prev_node = prev_node_in_parent
        # Add the parent node to the branch
        if parent_node != -1:
            parent_branch_nodes, parent_branch_attrs = branches[parent_node]
            parent_index = parent_branch_nodes.index(parent_node)
            parent_attr = parent_branch_attrs[parent_index]
            add_node(branch, parent_node, prev_node, level, parent_attr)
            prev_node = parent_node

        for node, attr in zip(nodes, attrs):
            node_elem = add_node(branch, node, prev_node, level, attr)
            if node in branches and branches[node][0] != nodes:
                create_branch(node, branches[node][0][1:], branches[node][1][1:], level + 1, prev_node)
                # Move the created sub-branch inside this node
                sub_branch_elem = root.find(f".//branch[@parent_node='{node}']")
                if sub_branch_elem is not None:
                    root.remove(sub_branch_elem)
                    node_elem.append(sub_branch_elem)
            prev_node = node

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

    create_branch(-1, tree_list[0], attribute_list[0], 1, -1)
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

def findNearestTarget(graph,target_indices,max_graph_distance=np.inf):
    # Compute the shortest paths to all targets
    distances,predecessors = dijkstra(graph, directed=False,indices=target_indices, return_predecessors=True,limit=max_graph_distance)
    distances=distances.T
    min_dist_idx = np.argmin(distances, axis=1,keepdims=True)
    nearest_distances = np.take_along_axis(distances, min_dist_idx, axis=1)[:,0]
    nearest_targets = target_indices[min_dist_idx[:,0]]
    filter_ind = np.isinf(nearest_distances)
    nearest_targets = nearest_targets[~filter_ind]
    nearest_idx=np.where(~filter_ind)[0]
    nearest_distances=nearest_distances[~filter_ind]
    return nearest_targets,nearest_idx,nearest_distances,predecessors

def branchSegmentation(branch_pts,K=5, reg_strength=1.0,resolution=0.0):

    if resolution>0:
        xyz_min = np.min(branch_pts[:, :3], axis=0)
        xyz_max = np.max(branch_pts[:, :3], axis=0)

        block_shape = np.floor((xyz_max[:3] - xyz_min[:3]) / resolution).astype(np.int32) + 1
        block_shape = block_shape[[1, 0, 2]]

        block_x = xyz_max[1] - branch_pts[:, 1]
        block_y = branch_pts[:, 0] - xyz_min[0]
        block_z = branch_pts[:, 2] - xyz_min[2]

        block_ijk = np.floor(np.concatenate([block_x[:, np.newaxis], block_y[:, np.newaxis], block_z[:, np.newaxis]], axis=1) / resolution).astype(np.int32)
        block_idx = np.ravel_multi_index((np.transpose(block_ijk)).astype(np.int32), block_shape)
        block_idx_u, block_idx_uidx, block_inverse_idx = np.unique(block_idx, return_index=True, return_inverse=True)

        pts_dec = branch_pts[block_idx_uidx]
        pts_dec=pts_dec[:,:3]
    else:
        pts_dec=branch_pts[:,:3]



    # cluster_centers, labels = mean_shift(pts_dec[:,:3], bandwidth=bandwidth,bin_seeding=True)

    kdtree = cKDTree(pts_dec)
    _, nn_idx = kdtree.query(pts_dec, k=K+1)

    # Prepare graph structure
    indices = nn_idx[:, 1:]  # exclude self
    n_nodes = len(pts_dec)

    # Create edge lists
    eu = np.repeat(np.arange(n_nodes), K)
    ev = indices.ravel()

    # Edge weights
    edge_weights = np.ones_like(eu, dtype=np.float32)*reg_strength

    # Perform cut pursuit
    labels = cut_pursuit_py.perform_cut_pursuit(
        reg_strength=reg_strength,  # Regularization strength
        D=3,  # Dimension of points
        pc_vec=pts_dec.astype(np.float32),  # Point cloud
        edge_weights=edge_weights,
        Eu=eu.astype(np.uint32),
        Ev=ev.astype(np.uint32),
        verbose=False
    )
    if resolution>0:
        return labels[block_inverse_idx],len(np.unique(labels))
    else:
        return labels, len(np.unique(labels))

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


def segmentPieces(xyz, K, reg_strength):
    """branchSegmentation on each piece of the K-nearest-neighbour graph alone. The cut's objective adds up over the
    pieces, so the answer is the same; but given many pieces at once (61 on one tree's branch wood) the library
    returned a single segment at any strength. Returns segment ids from 0."""
    n = len(xyz)
    if n == 0:
        return np.zeros(0, np.int32)
    _, nn = cKDTree(xyz).query(xyz, k=min(K + 1, n))
    nn = nn.reshape(n, -1)
    m = nn.shape[1] - 1
    _, piece = connected_components(coo_matrix((np.ones(n * m), (np.repeat(np.arange(n), m), nn[:, 1:].ravel())), shape=(n, n)),
                                    directed=False)
    labels, used = np.zeros(n, np.int32), 0
    for members in np.split(np.argsort(piece, kind="stable"), np.cumsum(np.bincount(piece))[:-1]):
        if len(members) > K + 1:
            found, _ = branchSegmentation(xyz[members], K=K, reg_strength=reg_strength)
            found = np.unique(found, return_inverse=True)[1].ravel()
        else:
            found = np.zeros(len(members), np.int64)
        labels[members] = found + used
        used += int(found.max()) + 1
    return labels


def initSegmentation(pts,K_stem=5,reg_strength_stem=1.0,K_branch=10,reg_strength_branch=1.0,progress_callback=lambda x: None):
    """Segments of the wood points pts (x, y, z, stemcls: above 1 for stem points), stem and other wood apart, cut on
    the wood thinned to the spacing of its branch wood (thinningCell); every point takes its cell's segment."""
    progress_callback(0)
    init_segs = np.zeros(len(pts), dtype=np.int32)
    stem = pts[:, -1] > 1.0
    cell = thinningCell(pts[:, :3], stem)
    kept, _, back = thin(pts[stem, :3], cell)
    init_segs[stem] = segmentPieces(kept, K_stem, reg_strength_stem)[back]
    progress_callback(50)
    first = int(init_segs[stem].max()) + 1 if stem.any() else 0
    kept, _, back = thin(pts[~stem, :3], cell)
    init_segs[~stem] = segmentPieces(kept, K_branch, reg_strength_branch)[back] + first
    progress_callback(100)
    return init_segs


def refineBranchHead(tree,segs_centroids,max_distance=0.3):
    """Re-attach each branch's head to the nearby head its direction continues best. The stem (tree[0]) is left
    alone: its first node is the root of the tree, and moving it left the lowest stem as a separate branch."""
    branch_path_idx=np.array([i for i,path in enumerate(tree) if i>0 and len(path)>2])
    if len(branch_path_idx)==0:
        return tree
    branch_head_segment=np.array([tree[i][:3] for i in branch_path_idx])
    branch_head_pts=segs_centroids[branch_head_segment[:,0]][:, :3]
    branch_head_previous_pts=segs_centroids[branch_head_segment[:, 1]][:, :3]
    branch_head_previous_previous_pts=segs_centroids[branch_head_segment[:, 2]][:, :3]
    branch_head_previous_dir=branch_head_previous_previous_pts-branch_head_previous_pts
    branch_head_previous_dir=branch_head_previous_dir/np.linalg.norm(branch_head_previous_dir, axis=-1)[:, np.newaxis]

    kdtree = cKDTree(branch_head_pts)
    branch_head_nn_distances, branch_head_nn_indices = kdtree.query(branch_head_previous_pts, k=4,distance_upper_bound=max_distance)
    for i in range(len(branch_head_previous_pts)):
        valid_i=np.where(np.all([branch_head_nn_distances[i, :]>0,(~np.isinf(branch_head_nn_distances[i, :]))],axis=0))[0]#find head from the second: not too far and not itself
        if len(valid_i)>0:
            branch_head_vec=(branch_head_previous_pts[i]-branch_head_pts[branch_head_nn_indices[i, valid_i]])
            branch_head_dir=branch_head_vec/np.linalg.norm(branch_head_vec, axis=-1)[:, np.newaxis]
            if len(branch_head_dir)>1:
                branch_head_nn_idx=np.argmin(np.arccos(np.dot(branch_head_dir,branch_head_previous_dir[i])))
            else:
                branch_head_nn_idx=0
            tree[branch_path_idx[i]][0]=branch_head_segment[branch_head_nn_indices[i,valid_i[branch_head_nn_idx]],0]
    return tree

def recreateTreePath(stems_idx,graph,n_segs_centroids,max_graph_distance,tree=None,init_seg_id=2,segs_labels=None):# this needs to be improved
    # Find nearest targets
    nearest_targets, nearest_idxs,nearest_distances,predecessors = findNearestTarget(graph, stems_idx, max_graph_distance)
    target_position = {t: i for i, t in enumerate(stems_idx)}
    used_nodes = set(stems_idx)  # Initialize with target nodes
    if tree is None:
        tree = [stems_idx.tolist()]  # tree: stem comes first; bottom node as the first node
    if segs_labels is None:
        segs_labels = np.zeros(n_segs_centroids)
        segs_labels[stems_idx]=1

    # Sort paths by distance (longest first)
    sorted_indices = np.argsort(nearest_distances)[::-1]
    seg_id = init_seg_id
    for idx in sorted_indices:
        path = []
        current = nearest_idxs[idx]
        target = nearest_targets[idx]
        target_pos = target_position[target]

        while current not in used_nodes:
            path.append(current)
            used_nodes.add(current)
            current = predecessors[target_pos, current]

        if path:
            path.append(current)  # Add the connecting node (either a used node or the target)
            # Future: if the path curvature is too twisted, just cut the path
            tree.append(path[::-1])  # Reverse the path for correct order
            segs_labels[path[::-1][1:]] = seg_id  # from parent branch to branch end
            seg_id += 1
            # # smooth nodes
            # for k in range(3):
            #     segs_centroids[path[::-1],k] = movingAverage(segs_centroids[path[::-1],k],smooth_ma_k)
    return tree,segs_labels,seg_id-1

def cleanTree(tree,segs_centroids_counts,segs_labels,min_pts=5):
    keep_idx=[]
    for i,path in enumerate(tree):
        if len(path)<3:
            if segs_centroids_counts[path[-1]] <= min_pts:
                segs_labels[path[1:]]=0.0
                continue
        keep_idx.append(i)
    tree=[tree[idx] for idx in keep_idx]
    return tree,segs_labels

def calculateRadius(pts,tree,segs_centroids,min_r=0.04):# this needs to be improved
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
            else:
                path_centroid_radius.append(np.array([segs_centroids[node,0],segs_centroids[node,1],segs_centroids[node,2],min_r]))

        if len(path_centroid_radius)>3:
            # Apply moving median filter to the radii
            radii = np.array([node[3] for node in path_centroid_radius])
            filtered_radii = medfilt(radii, kernel_size=3)
            for i, filtered_radius in enumerate(filtered_radii):
                path_centroid_radius[i][3] = filtered_radius

        path_centroid_radius.insert(0,np.array([segs_centroids[path[0],0],segs_centroids[path[0],1],segs_centroids[path[0],2],path_centroid_radius[0][-1]]))
        tree_centroid_radius.append(path_centroid_radius)
    return tree_centroid_radius

def segmentLinks(pts, seg, centroids, k):
    """The links between segments (seg: segment per point, from 0): each segment to its k nearest centroids, and the
    segments whose points are nearest neighbours; while the segments are in pieces, each piece to its nearest
    segment outside. Returns rows, cols, centroid distances, gaps between the segments' points, and the larger of the
    two segments' reach (the longest edge of the minimum spanning tree of its points' k-nearest-neighbour graph)."""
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
    while True:
        m, piece = connected_components(coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n)), directed=False)
        if m == 1:
            break
        joins = []
        for p in range(m):
            mine, rest = np.flatnonzero(piece == p), np.flatnonzero(piece != p)
            dd, jj = cKDTree(centroids[rest]).query(centroids[mine])
            i = int(np.argmin(dd))
            joins.append(sorted((mine[i], rest[jj[i]])))
        joins = np.unique(np.array(joins), axis=0)
        pairs, gaps = np.r_[pairs, joins], np.r_[gaps, [gap(i, j) for i, j in joins]]
    dist = np.linalg.norm(centroids[pairs[:, 0]] - centroids[pairs[:, 1]], axis=1)
    return pairs[:, 0], pairs[:, 1], dist, gaps, np.maximum(reach[pairs[:, 0]], reach[pairs[:, 1]])


def softCost(dist, gaps, reach, weight_min_dist):
    """t (w d)^2 + (1 - t) d, with t = exp(-max(gap - reach, 0) / reach) the degree to which two segments touch."""
    t = np.exp(-np.maximum(gaps - reach, 0) / reach)
    return np.maximum(t * (weight_min_dist * dist) ** 2 + (1 - t) * dist, 1e-12)


def findStem(centroids, stem_label, rows, cols, dist, gaps, reach, weight_min_dist=0.05):
    """The stem: among the stem segments, the shortest path from the lowest one to the one farthest along it."""
    n = len(centroids)
    stem_seg = np.flatnonzero(stem_label > 0)
    if len(stem_seg) == 0:
        stem_seg = np.arange(n)
    inside = np.isin(rows, stem_seg) & np.isin(cols, stem_seg)
    graph = csr_matrix((softCost(dist[inside], gaps[inside], reach[inside], weight_min_dist), (rows[inside], cols[inside])), shape=(n, n))
    start = int(stem_seg[np.argmin(centroids[stem_seg, 2])])
    cost, predecessors = dijkstra(graph, directed=False, indices=start, return_predecessors=True)
    reached = np.flatnonzero(np.isfinite(cost))
    along = np.zeros(n)
    for i in reached[np.argsort(cost[reached])]:
        if predecessors[i] >= 0:
            along[i] = along[predecessors[i]] + np.linalg.norm(centroids[i] - centroids[predecessors[i]])
    path = [int(reached[np.argmax(along[reached])])]
    while predecessors[path[-1]] >= 0:
        path.append(int(predecessors[path[-1]]))
    return np.array(path[::-1])


def applyQSM(pts,k_neighbors=6,head_distance=0.4,progress_callback=lambda x: None):#pts[x,y,z,stemcls[stem:1],init_segs]
    """The tree from the wood points pts (x, y, z, stem: above 0 for stem points, segment). Returns the paths of
    segments (the stem first), the segment centroids, the branch of every point and every path's nodes with radii."""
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

    stems_idx = findStem(segs_centroids, stem_label, rows, cols, dist, gaps, reach)
    on_stem = np.zeros(n, bool)
    on_stem[stems_idx] = True
    keep = ~(on_stem[rows] & on_stem[cols])                     # the stem is one branch already
    graph = csr_matrix((softCost(dist[keep], gaps[keep], reach[keep], 0.03), (rows[keep], cols[keep])), shape=(n, n))
    progress_callback(50)

    tree, segs_labels, _ = recreateTreePath(stems_idx, graph, n, np.inf)
    progress_callback(70)

    tree = refineBranchHead(tree, segs_centroids, max_distance=head_distance)
    tree, segs_labels = cleanTree(tree, segs_centroids_counts, segs_labels)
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
