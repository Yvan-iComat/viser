"""Crease-aware smooth normals.

Averaging vertex normals over every face that touches a vertex makes hard
edges (box corners, flanges, chamfers) look smeared. Here, the faces around
each vertex are split into smoothing groups that are connected only across
*smooth* edges; each group gets its own copy of the vertex and its own normal.
An edge is sharp when the angle between its two face normals exceeds a crease
angle, when it is listed explicitly by the caller, or when it is a boundary or
non-manifold edge.

CAD exports are often tessellated one B-rep face at a time, so two faces that
meet along a curve each cut it into their own chords: their vertices along the
seam do not coincide (T-junctions, cracks) and the seam is an open boundary in
the mesh topology. Open edges are therefore paired with the open edges that
run along them ("crack partners") and treated as interior edges for the crease
test: a sharp pair is a feature edge, a smooth pair carries normals across.
Degenerate faces (collapsed by the weld, or slivers thinner than the crack
tolerance) have no meaningful normal: they are skipped, and the faces on
either side of them meet across a crack.

Where a crack partner shares a vertex, the split topology encodes the result.
Elsewhere, the normals blended across the crack cannot be expressed in the
index buffer: renderers must use the returned `normals` rather than recompute
them from the faces.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import numpy.typing as npt

_CRACK_RELATIVE_TOLERANCE = 1e-5
"""Default crack tolerance, as a fraction of the mesh bounding-box diagonal."""

_CRACK_MAX_ANGLE = np.deg2rad(10.0)
"""Open edges are crack partners only if their directions are this close."""


@dataclasses.dataclass(frozen=True)
class CreaseSplitResult:
    vertices: npt.NDArray[np.float32]
    """(V', 3) vertex positions, duplicated along sharp edges."""
    faces: npt.NDArray[np.uint32]
    """(F, 3) faces indexing into `vertices`. Face order is preserved."""
    normals: npt.NDArray[np.float32]
    """(V', 3) unit vertex normals, angle-weighted within each smoothing group
    and blended across smooth cracks."""
    source_index: npt.NDArray[np.int64]
    """(V',) index of the input vertex each output vertex was copied from. Use
    it to carry per-vertex attributes (colors, UVs) over to the output."""
    feature_edges: npt.NDArray[np.int64]
    """(K, 2) edges that were treated as sharp (crease angle, user-listed, or
    non-manifold) and open borders, as pairs of input vertex indices. An open
    edge with crack partners is included only where one meets it at a sharp
    angle (one edge of each sharp pair is listed); an open edge without crack
    partners is a border of the surface and is always included."""


def _union_pairs(n: int, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Connected-component labels for `n` nodes joined by edges (u, v).

    Min-label propagation with pointer jumping. Every component here is the
    fan of corners around a single vertex, so this converges in a handful of
    iterations even for large meshes."""
    labels = np.arange(n, dtype=np.int64)
    if len(u) == 0:
        return labels
    while True:
        m = np.minimum(labels[u], labels[v])
        if np.all(labels[u] == m) and np.all(labels[v] == m):
            return labels
        np.minimum.at(labels, u, m)
        np.minimum.at(labels, v, m)
        while True:
            jumped = labels[labels]
            if np.array_equal(jumped, labels):
                break
            labels = jumped


def _expand_ranges(
    starts: np.ndarray, counts: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Flatten the ranges [starts[k], starts[k] + counts[k]).

    Returns, per element, the range it came from and its value."""
    owner = np.repeat(np.arange(len(counts), dtype=np.int64), counts)
    first = np.cumsum(counts) - counts
    values = np.repeat(starts - first, counts) + np.arange(
        int(counts.sum()), dtype=np.int64
    )
    return owner, values


def _weld_vertices(vertices: np.ndarray, tol: float) -> tuple[np.ndarray, np.ndarray]:
    """Merge vertices closer than `tol`, chaining through close neighbors.

    Returns (first, inverse): `inverse[k]` labels the welded vertex of input
    vertex k, and `first[w]` is an input vertex of welded vertex w.

    A distance test, unlike rounding to a grid, never separates two nearby
    points that straddle a grid line."""
    # Exact duplicates first: they are most of a triangle soup.
    _, first, inverse = np.unique(
        vertices, axis=0, return_index=True, return_inverse=True
    )
    inverse = inverse.reshape(-1)
    if tol <= 0 or len(first) < 2:
        return first, inverse
    points = vertices[first]

    # Grid of cells twice the tolerance wide: a point's neighbors within `tol`
    # lie in at most 2 cells per axis, found from the cells of p - tol and
    # p + tol. Cell coordinates are hashed into one key; a hash collision only
    # adds candidates, which the distance test then rejects.
    cell = 2.0 * tol
    origin = points.min(axis=0) - cell
    primes = np.array(
        [0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9],
        dtype=np.uint64,
    )

    def keys_of(cells: np.ndarray) -> np.ndarray:
        hashed = cells.astype(np.uint64) * primes
        return hashed[..., 0] ^ hashed[..., 1] ^ hashed[..., 2]

    own_keys = keys_of(np.floor((points - origin) / cell).astype(np.int64))
    key_order = np.argsort(own_keys, kind="stable")
    sorted_keys = own_keys[key_order]
    lo_cells = np.floor((points - tol - origin) / cell).astype(np.int64)
    hi_cells = np.floor((points + tol - origin) / cell).astype(np.int64)
    corners = np.array(np.meshgrid([0, 1], [0, 1], [0, 1], indexing="ij"))
    corners = corners.reshape(3, -1).T  # (8, 3): pick lo or hi per axis.
    query_cells = np.where(corners[None] == 0, lo_cells[:, None], hi_cells[:, None])
    query_keys = keys_of(query_cells).reshape(-1)
    lo = np.searchsorted(sorted_keys, query_keys, side="left")
    hi = np.searchsorted(sorted_keys, query_keys, side="right")
    owner, found = _expand_ranges(lo, hi - lo)
    i = owner // len(corners)
    j = key_order[found]
    keep = i < j  # Each pair once (both see each other), and not itself.
    i, j = i[keep], j[keep]
    close = np.linalg.norm(points[i] - points[j], axis=1) <= tol
    labels = _union_pairs(len(points), i[close], j[close])
    roots, root_inverse = np.unique(labels, return_inverse=True)
    # A component's root is its smallest member, an index into `points`.
    return first[roots], root_inverse.reshape(-1)[inverse]


def _crack_incidences(
    a: np.ndarray, b: np.ndarray, tol: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Where open edges (a[k], b[k]) lie along other open edges.

    Returns (i, end, j, s): end point `end` of edge i (0 for `a`, 1 for `b`)
    lies within `tol` of edge j, at fraction `s` of its length, and edges i
    and j are near-parallel and overlap over more than `tol`. The overlap test
    leaves out consecutive edges of one border, which only touch at a vertex.
    """
    empty = np.zeros(0, dtype=np.int64)
    d = b - a
    length = np.linalg.norm(d, axis=1)
    edges = np.nonzero(length > tol)[0]
    if len(edges) < 2:
        return empty, empty, empty, np.zeros(0)
    u = np.zeros_like(d)
    u[edges] = d[edges] / length[edges, None]

    # Spatial hash of the edges, cut into chunks of at most `h`: a point within
    # `tol` of an edge is within `cell` of one of its chunk midpoints, so the
    # 27 cells around the point hold every candidate.
    h = max(float(length[edges].mean()), tol)
    n_chunks = np.ceil(length[edges] / h).astype(np.int64)
    chunk_owner, chunk_k = _expand_ranges(np.zeros_like(n_chunks), n_chunks)
    chunk_edge = edges[chunk_owner]
    step = length[chunk_edge] / n_chunks[chunk_owner]
    mids = a[chunk_edge] + u[chunk_edge] * ((chunk_k + 0.5) * step)[:, None]

    lo_corner = np.minimum(a[edges].min(axis=0), b[edges].min(axis=0))
    hi_corner = np.maximum(a[edges].max(axis=0), b[edges].max(axis=0))
    # Cells are large enough for an int64 key, however small the edges.
    cell = max(h / 2.0 + tol, float((hi_corner - lo_corner).max()) / 2e6)
    origin = lo_corner - 2.0 * cell
    dims = np.floor((hi_corner - origin) / cell).astype(np.int64) + 3

    def keys_of(cells: np.ndarray) -> np.ndarray:
        return (cells[:, 0] * dims[1] + cells[:, 1]) * dims[2] + cells[:, 2]

    chunk_keys = keys_of(np.floor((mids - origin) / cell).astype(np.int64))
    chunk_order = np.argsort(chunk_keys, kind="stable")
    sorted_keys = chunk_keys[chunk_order]

    query_points = np.concatenate([a[edges], b[edges]])
    query_edge = np.concatenate([edges, edges])
    query_end = np.repeat(np.array([0, 1], dtype=np.int64), len(edges))
    query_cells = np.floor((query_points - origin) / cell).astype(np.int64)
    offsets = np.stack(
        np.meshgrid([-1, 0, 1], [-1, 0, 1], [-1, 0, 1], indexing="ij"), axis=-1
    ).reshape(-1, 3)
    neighbor_keys = keys_of(
        (query_cells[:, None, :] + offsets[None, :, :]).reshape(-1, 3)
    )
    lo = np.searchsorted(sorted_keys, neighbor_keys, side="left")
    hi = np.searchsorted(sorted_keys, neighbor_keys, side="right")
    owner, found = _expand_ranges(lo, hi - lo)
    q = owner // len(offsets)
    j = chunk_edge[chunk_order[found]]
    # A query sees an edge once per chunk in range; keep one.
    unique = np.unique(q * len(a) + j)
    q, j = unique // len(a), unique % len(a)
    i = query_edge[q]

    keep = (i != j) & (
        np.abs(np.einsum("ij,ij->i", u[i], u[j])) >= np.cos(_CRACK_MAX_ANGLE)
    )
    q, i, j = q[keep], i[keep], j[keep]
    rel = query_points[q] - a[j]
    t = np.einsum("ij,ij->i", rel, u[j])
    lateral = np.linalg.norm(rel - t[:, None] * u[j], axis=1)
    ta = np.einsum("ij,ij->i", a[i] - a[j], u[j])
    tb = np.einsum("ij,ij->i", b[i] - a[j], u[j])
    overlap_lo = np.maximum(0.0, np.minimum(ta, tb))
    overlap_hi = np.minimum(length[j], np.maximum(ta, tb))
    # Edge i must stay within `tol` of edge j over the whole overlap, not just
    # at the query point: edges that only meet at a shared vertex diverge.
    # The offset is linear along i, so checking both overlap ends suffices.
    span = tb - ta  # Nonzero: the edges are near-parallel and longer than tol.
    gap = np.zeros_like(t)
    for tau in (overlap_lo, overlap_hi):
        on_i = a[i] + ((tau - ta) / span)[:, None] * (b[i] - a[i])
        on_j = a[j] + tau[:, None] * u[j]
        gap = np.maximum(gap, np.linalg.norm(on_i - on_j, axis=1))
    keep = (
        (t >= -tol)
        & (t <= length[j] + tol)
        & (lateral <= tol)
        & (overlap_hi - overlap_lo > tol)
        & (gap <= tol)
    )
    q, i, j, t = q[keep], i[keep], j[keep], t[keep]
    s = np.clip(t / length[j], 0.0, 1.0)
    return i, query_end[q], j, s


def split_vertices_at_creases(
    vertices: np.ndarray,
    faces: np.ndarray,
    crease_angle: float | None,
    sharp_edges: np.ndarray | None = None,
    *,
    preserve_vertex_identity: bool = False,
    weld_tolerance: float = 1e-6,
    crack_tolerance: float | None = None,
) -> CreaseSplitResult:
    """Split vertices along sharp edges so smooth normals stop at creases.

    Args:
        vertices: (V, 3) vertex positions. Vertices that coincide (within
            `weld_tolerance`) are treated as connected, so STL-style triangle
            soups are handled.
        faces: (F, 3) triangle vertex indices.
        crease_angle: Edges whose adjacent face normals differ by more than
            this angle (radians) are sharp. None disables angle-based creases.
        sharp_edges: Optional (E, 2) pairs of vertex indices whose edges are
            always sharp, regardless of angle.
        preserve_vertex_identity: If True, distinct input vertices are never
            merged, even when they coincide and share a smoothing group (they
            still get the same normal). Use this to keep UV seams. If False,
            coincident vertices in the same smoothing group are merged.
        weld_tolerance: Distance below which vertices are considered
            coincident when building connectivity.
        crack_tolerance: Distance within which an open edge is considered to
            run along another open edge (a crack or T-junction between
            separately tessellated faces). None uses 1e-5 of the bounding-box
            diagonal, at least `weld_tolerance`; 0 disables crack bridging.
    """
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    assert vertices.ndim == 2 and vertices.shape[1] == 3
    assert faces.ndim == 2 and faces.shape[1] == 3
    num_faces = faces.shape[0]
    num_corners = 3 * num_faces

    # Weld nearby positions so connectivity ignores per-face duplicates.
    weld_first, weld = _weld_vertices(vertices, weld_tolerance)
    num_welded = weld_first.shape[0]
    faces_welded = weld[faces]
    if crack_tolerance is None:
        extent = np.ptp(vertices, axis=0) if len(vertices) > 0 else np.zeros(3)
        crack_tolerance = max(
            weld_tolerance, _CRACK_RELATIVE_TOLERANCE * float(np.linalg.norm(extent))
        )

    # Unit face normals and per-corner interior angles (normal weights).
    tri = vertices[faces]
    face_normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    norm = np.linalg.norm(face_normals, axis=1, keepdims=True)
    face_normals = np.divide(
        face_normals, norm, out=np.zeros_like(face_normals), where=norm > 0
    )

    # Degenerate faces: collapsed by the weld, or slivers thinner than the
    # crack tolerance (e.g. fillers of a T-junction). Their normals are noise,
    # so they carry no normal weight, and they are left out of the edge
    # topology: an edge they share is neither forced sharp nor non-manifold.
    # The neighbors they separated face each other across a crack instead.
    longest = np.max(np.linalg.norm(tri - tri[:, [1, 2, 0]], axis=2), axis=1)
    height = np.divide(norm[:, 0], longest, out=np.zeros(num_faces), where=longest > 0)
    degenerate = (
        (faces_welded[:, 0] == faces_welded[:, 1])
        | (faces_welded[:, 1] == faces_welded[:, 2])
        | (faces_welded[:, 2] == faces_welded[:, 0])
        | (height <= (crack_tolerance if crack_tolerance > 0 else weld_tolerance))
    )

    corner_angles = np.empty((num_faces, 3))
    for k in range(3):
        a = tri[:, (k + 1) % 3] - tri[:, k]
        b = tri[:, (k + 2) % 3] - tri[:, k]
        la = np.linalg.norm(a, axis=1)
        lb = np.linalg.norm(b, axis=1)
        denom = la * lb
        cos = np.divide(
            np.einsum("ij,ij->i", a, b),
            denom,
            out=np.ones_like(denom),
            where=denom > 0,
        )
        corner_angles[:, k] = np.arccos(np.clip(cos, -1.0, 1.0))
    corner_angles[degenerate] = 0.0

    # Half-edges: half-edge 3f+k runs from corner k to corner (k+1)%3 of face f.
    corner_ids = np.arange(num_corners, dtype=np.int64).reshape(num_faces, 3)
    he_corner_a = corner_ids.reshape(-1)
    he_corner_b = corner_ids[:, [1, 2, 0]].reshape(-1)
    he_va = faces_welded.reshape(-1)
    he_vb = faces_welded[:, [1, 2, 0]].reshape(-1)
    he_face = np.repeat(np.arange(num_faces, dtype=np.int64), 3)
    lo = np.minimum(he_va, he_vb)
    hi = np.maximum(he_va, he_vb)
    he_key = lo * num_welded + hi

    # Drop half-edges of degenerate triangles.
    valid = ~degenerate[he_face]
    he_ids = np.nonzero(valid)[0]
    order = he_ids[np.argsort(he_key[he_ids], kind="stable")]
    sorted_keys = he_key[order]
    run_starts = np.concatenate(
        [[0], np.nonzero(np.diff(sorted_keys))[0] + 1, [len(order)]]
    )
    run_lengths = np.diff(run_starts)

    # Manifold interior edges: exactly two half-edges.
    pair_starts = run_starts[:-1][run_lengths == 2]
    h1 = order[pair_starts]
    h2 = order[pair_starts + 1]
    cos_threshold = -np.inf if crease_angle is None else np.cos(crease_angle)
    dots = np.einsum("ij,ij->i", face_normals[he_face[h1]], face_normals[he_face[h2]])
    sharp = dots < cos_threshold

    user_keys: np.ndarray | None = None
    if sharp_edges is not None:
        sharp_edges = np.asarray(sharp_edges, dtype=np.int64).reshape(-1, 2)
        sw = weld[sharp_edges]
        keys = np.minimum(sw[:, 0], sw[:, 1]) * num_welded + np.maximum(
            sw[:, 0], sw[:, 1]
        )
        sharp |= np.isin(he_key[h1], keys)
        user_keys = keys

    # Open edges (a single half-edge) and their crack partners: incidence k
    # says that end `crack_end[k]` of open half-edge `crack_he[k]` lies on
    # open half-edge `crack_host[k]`, at fraction `crack_s[k]` along it.
    open_he = order[run_starts[:-1][run_lengths == 1]]
    welded_pos = vertices[weld_first]
    open_a = welded_pos[he_va[open_he]]
    open_b = welded_pos[he_vb[open_he]]
    if crack_tolerance > 0 and len(open_he) > 1:
        ci, crack_end, cj, crack_s = _crack_incidences(open_a, open_b, crack_tolerance)
    else:
        ci = cj = crack_end = np.zeros(0, dtype=np.int64)
        crack_s = np.zeros(0)
    crack_he = open_he[ci]
    crack_host = open_he[cj]
    crack_sharp = (
        np.einsum(
            "ij,ij->i",
            face_normals[he_face[crack_he]],
            face_normals[he_face[crack_host]],
        )
        < cos_threshold
    )
    if user_keys is not None:
        crack_sharp |= np.isin(he_key[crack_he], user_keys) | np.isin(
            he_key[crack_host], user_keys
        )
    crack_smooth = ~crack_sharp
    crack_vertex = np.where(crack_end == 0, he_va[crack_he], he_vb[crack_he])
    crack_corner = np.where(
        crack_end == 0, he_corner_a[crack_he], he_corner_b[crack_he]
    )
    # A smooth crack partner sharing the vertex joins its fan, as an interior
    # edge would. Elsewhere, its normal is blended in below.
    at_host_a = crack_smooth & (crack_vertex == he_va[crack_host])
    at_host_b = crack_smooth & ~at_host_a & (crack_vertex == he_vb[crack_host])
    blend = crack_smooth & ~at_host_a & ~at_host_b

    # Join the corners on either side of each smooth edge. Half-edges of two
    # consistently-wound faces run in opposite directions.
    smooth = ~sharp
    s1, s2 = h1[smooth], h2[smooth]
    same_dir = he_va[s1] == he_va[s2]
    # A degenerate face's corners take any smoothing group of their vertex, so
    # they add no vertex of their own. (The face is invisible: whichever group
    # it shades with does not show.)
    corner_welded = faces_welded.reshape(-1)
    corner_degenerate = np.repeat(degenerate, 3)
    host_corner = np.full(num_welded, num_corners, dtype=np.int64)
    sound = np.nonzero(~corner_degenerate)[0]
    np.minimum.at(host_corner, corner_welded[sound], sound)
    loose = np.nonzero(corner_degenerate)[0]
    loose_host = host_corner[corner_welded[loose]]
    hosted = loose_host < num_corners
    join_u = np.concatenate(
        [
            he_corner_a[s1],
            he_corner_b[s1],
            crack_corner[at_host_a],
            crack_corner[at_host_b],
            loose[hosted],
        ]
    )
    join_v = np.concatenate(
        [
            np.where(same_dir, he_corner_a[s2], he_corner_b[s2]),
            np.where(same_dir, he_corner_b[s2], he_corner_a[s2]),
            he_corner_a[crack_host[at_host_a]],
            he_corner_b[crack_host[at_host_b]],
            loose_host[hosted],
        ]
    )
    group = _union_pairs(num_corners, join_u, join_v)

    # Angle-weighted normal per smoothing group.
    weighted = (face_normals[:, None, :] * corner_angles[:, :, None]).reshape(-1, 3)
    group_normals = np.zeros((num_corners, 3))
    np.add.at(group_normals, group, weighted)
    gn = np.linalg.norm(group_normals, axis=1, keepdims=True)
    if np.any(gn[group] == 0):
        # Groups of degenerate faces only: fall back to their raw normals.
        fallback = np.zeros((num_corners, 3))
        np.add.at(fallback, group, np.repeat(face_normals, 3, axis=0))
        group_normals = np.where(gn > 0, group_normals, fallback)
        gn = np.linalg.norm(group_normals, axis=1, keepdims=True)
    group_normals = np.divide(
        group_normals,
        gn,
        out=np.tile(np.array([0.0, 0.0, 1.0]), (num_corners, 1)),
        where=gn > 0,
    )

    # Across a smooth crack, a vertex sees the other side's shading normal at
    # its position: the interpolation of the host edge's end normals. Average
    # the one-sided normal with it, so both sides shade alike along the seam.
    # (One pass: iterating does not bring the sides closer, since each side
    # interpolates linearly along its own, differently cut, chords.)
    if np.any(blend):
        host = crack_host[blend]
        s = crack_s[blend][:, None]
        across = (1.0 - s) * group_normals[group[he_corner_a[host]]] + (
            s * group_normals[group[he_corner_b[host]]]
        )
        touched, target = np.unique(group[crack_corner[blend]], return_inverse=True)
        target = target.reshape(-1)
        across_sum = np.zeros((len(touched), 3))
        np.add.at(across_sum, target, across)
        count = np.bincount(target, minlength=len(touched)).astype(np.float64)
        one_sided = group_normals[touched]
        blended = one_sided + across_sum / count[:, None]
        bn = np.linalg.norm(blended, axis=1, keepdims=True)
        group_normals[touched] = np.divide(blended, bn, out=one_sided, where=bn > 0)

    # One output vertex per (vertex, smoothing group).
    corner_vertex = faces.reshape(-1)
    identity = corner_vertex if preserve_vertex_identity else weld[corner_vertex]
    out_key = identity * num_corners + group
    _, first, inverse = np.unique(out_key, return_index=True, return_inverse=True)
    inverse = inverse.reshape(-1)
    source_index = corner_vertex[first]

    # Feature edges: sharp manifold edges, non-manifold edges, open borders
    # (open edges without crack partners), and one open edge per sharp crack
    # pair. A pair's overlap lies within both edges, so the shorter one is
    # enough to cover it.
    nonmanifold_starts = run_starts[:-1][run_lengths > 2]
    has_partner = np.zeros(len(open_he), dtype=bool)
    has_partner[ci] = True
    has_partner[cj] = True
    open_length = np.linalg.norm(open_b - open_a, axis=1)
    sharp_ci, sharp_cj = ci[crack_sharp], cj[crack_sharp]
    crack_feature = np.unique(
        open_he[
            np.where(open_length[sharp_ci] <= open_length[sharp_cj], sharp_ci, sharp_cj)
        ]
    )
    feature_he = np.concatenate(
        [h1[sharp], order[nonmanifold_starts], open_he[~has_partner], crack_feature]
    )
    feature_edges = weld_first[np.stack([he_va[feature_he], he_vb[feature_he]], axis=1)]

    return CreaseSplitResult(
        vertices=vertices[source_index].astype(np.float32),
        faces=inverse.reshape(num_faces, 3).astype(np.uint32),
        normals=group_normals[group[first]].astype(np.float32),
        source_index=source_index,
        feature_edges=feature_edges.astype(np.int64),
    )
