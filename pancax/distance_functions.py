from __future__ import annotations
from dataclasses import dataclass
from jax import numpy as jnp
from jax import vmap
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull, QhullError
from typing import Any, Dict, Iterable, List, NamedTuple, Optional
import jax
import numpy as np


SIDE_NODES = {
    "TRI3": {
        0: [0, 1],
        1: [1, 2],
        2: [2, 0],
    },
    "QUAD4": {
        0: [0, 1],
        1: [1, 2],
        2: [2, 3],
        3: [3, 0],
    },
    "TET4": {
        0: [0, 1, 3],
        1: [1, 2, 3],
        2: [0, 3, 2],
        3: [0, 2, 1],
    },
    "HEX8": {
        # Exodus numbering, which has the bottom and top last
        0: [0, 1, 5, 4],
        1: [1, 2, 6, 5],
        2: [2, 3, 7, 6],
        3: [0, 4, 7, 3],
        4: [0, 3, 2, 1],
        5: [4, 5, 6, 7],
    },
}


# some basic math stuff
def safe_norm(x, eps: float = 0.0):
    """
    Euclidean norm. Set eps > 0 only if you need numerical regularization.
    For exact distance-function behavior, keep eps = 0.
    """
    return jnp.sqrt(jnp.sum(x * x) + eps * eps)


def _safe_sqrt(x):
    """
    Square root with a gradient of zero, not inf, at zero
    """
    is_zero = x <= 0.0
    return jnp.where(is_zero, 0.0, jnp.sqrt(jnp.where(is_zero, 1.0, x)))


def r_conj(a, b):
    """
    R-conjunction a ∧ b.

    Positive when both a and b are positive.
    Zero when either a or b is zero.
    Negative when either is negative.

    This is the alpha=0 R-conjunction:
        a ∧ b = a + b - sqrt(a^2 + b^2)
    """
    return a + b - _safe_sqrt(a * a + b * b)


def r_equiv_combine(phi_values, m: float = 1.0):
    """
    R-equivalence combination:

        phi = (sum_i 1 / phi_i^m)^(-1/m)

    The smallest value is factored out of the sum. This is the same function,
    but it can be evaluated and differentiated where one phi_i is zero.

    phi_values: shape (..., n_entities)

    returns: shape (...)
    """
    k = jnp.argmin(phi_values, axis=-1, keepdims=True)
    phi_min = jnp.take_along_axis(phi_values, k, axis=-1)
    is_min = jnp.arange(phi_values.shape[-1]) == k
    safe = jnp.where(is_min | (phi_values == 0.0), 1.0, phi_values)
    ratios = jnp.where(is_min, 1.0, phi_min / safe)
    if float(m).is_integer():
        # higher derivatives of real powers are nan at zero
        m = int(m)
    return phi_min[..., 0] * jnp.power(
        jnp.sum(ratios ** m, axis=-1), -1.0 / m
    )


def _trimmed_adf(f, t, tol):
    """
    Distance to the part of f = 0 where t >= 0:

        phi = sqrt(f^2 + (sqrt(t^2 + f^4) - t)^2 / 4)

    Written out directly this has no derivative at f = 0, since it goes like
    |f|. Boundary conditions on derivatives need the one from inside of the
    domain, which is found here by pulling f out of the square root.

    :param f: signed distance to the line or plane, positive in the domain
    :param t: trimming function
    :param tol: distances below this are treated as on the boundary
    """
    f = jnp.where(f < -tol, -f, f)
    is_inside = t > tol

    t_in = jnp.where(is_inside, t, 1.0)
    c = f ** 3 / (jnp.sqrt(t_in * t_in + f ** 4) + t_in)
    phi_in = f * jnp.sqrt(1.0 + 0.25 * c * c)

    varphi = _safe_sqrt(t * t + f ** 4)
    phi_out = _safe_sqrt(f * f + 0.25 * (varphi - t) ** 2)
    return jnp.where(is_inside, phi_in, phi_out)


def _segment_level_sets(x, segment):
    """
    Signed distance to the line of a segment, positive on its right, and
    trimming function. See ``_trimmed_adf``.
    """
    x1 = segment[0, :]
    x2 = segment[1, :]

    L = safe_norm(x2 - x1)
    x_c = 0.5 * (x1 + x2)

    f = (
        (x[0] - x1[0]) * (x2[1] - x1[1])
        - (x[1] - x1[1]) * (x2[0] - x1[0])
    ) / L
    t = ((0.5 * L) ** 2 - jnp.sum((x - x_c) ** 2)) / L
    return f, t


def line_segment_adf(x, segment, tol: float = 0.0):
    """
    Approximate distance function to a finite line segment in 2D.

    Parameters
    ----------
    x:
        Shape (2,)

    segment:
        Shape (2, 2)
        segment[0, :] = first endpoint
        segment[1, :] = second endpoint
        The domain is on the right when going from the first to the second.
        This only matters for derivatives on the segment itself.

    Returns
    -------
    phi:
        Scalar ADF to the segment.
    """
    return _trimmed_adf(*_segment_level_sets(x, segment), tol)


def _polygon_level_sets(x, face):
    """
    Signed distance to the plane of a convex polygon, positive on the inside,
    and trimming function. See ``_trimmed_adf``.
    """
    n_vertices = face.shape[0]

    # Outward normal from vertex ordering.
    n_out_unnorm = jnp.cross(face[1] - face[0], face[2] - face[0])
    n_out = n_out_unnorm / safe_norm(n_out_unnorm)

    # Signed distance to the infinite plane, positive inside.
    f = -jnp.dot(x - face[0], n_out)

    # Projection of x onto the face plane.
    p = x + f * n_out

    # Trim with the half plane inside of each edge
    t = None
    for i in range(n_vertices):
        a, b = face[i], face[(i + 1) % n_vertices]
        inward = jnp.cross(n_out, (b - a) / safe_norm(b - a))
        s = jnp.dot(p - a, inward)
        t = s if t is None else r_conj(t, s)
    return f, t


def polygon_face_adf(x, face, tol: float = 0.0):
    """
    Approximate distance function to a finite planar polygonal face in 3D.

    The face is assumed to be convex with outward-oriented vertex ordering.

    Parameters
    ----------
    x:
        Shape (3,)

    face:
        Shape (n_vertices, 3)

    Returns
    -------
    phi:
        Scalar ADF to the finite face.
    """
    return _trimmed_adf(*_polygon_level_sets(x, face), tol)


def normalize_elem_type(elem_type: str) -> str:
    """
    Normalize common ExodusII element-type names.
    """
    et = elem_type.upper()

    # Strip common suffixes.
    et = et.replace("SHELL", "QUAD")
    et = et.replace("TRIANGLE", "TRI")
    et = et.replace("TETRA", "TET")

    if et in ("TRI", "TRI3", "SIMPLEX TRI"):
        return "TRI3"

    if et in ("QUAD", "QUAD4"):
        return "QUAD4"

    if et in ("TET", "TET4"):
        return "TET4"

    if et in ("HEX", "HEX8", "HEXAHEDRON"):
        return "HEX8"

    raise ValueError(f"Unsupported element type: {elem_type}")


@dataclass
class ElementBlock:
    elem_type: str
    connectivity: np.ndarray
    elem_ids: Optional[np.ndarray] = None


def iter_element_blocks(mesh) -> Iterable[ElementBlock]:
    """
    Adapter for common ExodusII-like mesh objects.

    You may need to modify this function to match your mesh class.

    Expected output:
        ElementBlock(elem_type, connectivity, elem_ids)

    connectivity:
        Shape (n_elem_in_block, n_nodes_per_elem)
        Should be zero-based if possible. If one-based, we convert later.

    elem_ids:
        Optional global element IDs. If absent, we assume elements are globally
        numbered consecutively in block order.
    """

    # Case 2: mesh.blocks is a dict or list.
    if hasattr(mesh, "blocks"):
        blocks = mesh.blocks

        if len(blocks.keys()) > 1:
            assert False, \
                "Probably only single block meshes are supported currently."

        for block in blocks.keys():
            elem_type = mesh.parentElement.elementType
            # TODO fix this for multi block
            conn = mesh.conns
            if elem_type == "simplex tri":
                # corners only, whatever the polynomial order is
                conn = conn[:, mesh.parentElement.vertexNodes]
            elem_ids = blocks[block]
            if elem_type is None or conn is None:
                raise AttributeError(
                    "Could not infer elem_type/connectivity from mesh.blocks."
                )

            yield ElementBlock(
                elem_type=normalize_elem_type(elem_type),
                connectivity=np.asarray(conn),
                elem_ids=None if elem_ids is None else np.asarray(elem_ids),
            )

        return

    # Case 3: single-block mesh.
    if hasattr(mesh, "connectivity") and (
        hasattr(mesh, "elem_type") or hasattr(mesh, "elemType")
    ):
        elem_type = getattr(mesh, "elem_type", None) or \
            getattr(mesh, "elemType", None)

        yield ElementBlock(
            elem_type=normalize_elem_type(elem_type),
            connectivity=np.asarray(mesh.connectivity),
            elem_ids=getattr(mesh, "elem_ids", None),
        )

        return

    raise AttributeError(
        "Could not find element blocks. Modify iter_element_blocks(mesh) "
        "for your mesh object."
    )


def to_zero_based_connectivity(conn: np.ndarray, n_nodes: int) -> np.ndarray:
    """
    Convert connectivity to zero-based if it appears to be one-based.
    """
    conn = np.asarray(conn, dtype=np.int64)

    if conn.size == 0:
        return conn

    cmin = conn.min()
    cmax = conn.max()

    # Common Exodus case: node IDs from 1 to n_nodes.
    if cmin >= 1 and cmax <= n_nodes:
        return conn - 1

    return conn


@dataclass
class ElementRecord:
    elem_type: str
    conn: np.ndarray


def build_element_lookup(mesh) -> Dict[int, ElementRecord]:
    """
    Build mapping:
        global_element_id -> ElementRecord(elem_type, conn)

    Element IDs in the lookup are whatever IDs are found in the mesh.
    If no element IDs are stored, we assume 1-based Exodus-style global IDs.
    """
    coords = np.asarray(mesh.coords)
    n_nodes = coords.shape[0]

    lookup: Dict[int, ElementRecord] = {}

    next_elem_id = 1

    for block in iter_element_blocks(mesh):
        conn = to_zero_based_connectivity(block.connectivity, n_nodes)
        elem_type = normalize_elem_type(block.elem_type)

        n_elem = conn.shape[0]

        if block.elem_ids is None:
            elem_ids = np.arange(
                next_elem_id, next_elem_id + n_elem, dtype=np.int64
            )
        else:
            elem_ids = np.asarray(block.elem_ids, dtype=np.int64)

        for eid, elem_conn in zip(elem_ids, conn):
            lookup[int(eid)] = ElementRecord(
                elem_type=elem_type,
                conn=np.asarray(elem_conn, dtype=np.int64),
            )

        next_elem_id += n_elem

    return lookup


def orient_edge(
    edge_nodes: np.ndarray, elem_conn: np.ndarray, coords: np.ndarray
):
    """
    Orient a 2D edge to have its parent element on the right
    """
    a, b = coords[edge_nodes[0]], coords[edge_nodes[1]]
    c = np.mean(coords[elem_conn], axis=0) - a
    if c[0] * (b - a)[1] - c[1] * (b - a)[0] < 0.0:
        edge_nodes = edge_nodes[::-1]
    return edge_nodes


def orient_face_outward(
    face_nodes: np.ndarray, elem_conn: np.ndarray, coords: np.ndarray
):
    """
    Orient a 3D face outward relative to its parent element.

    face_nodes:
        Shape (3,) or (4,)

    elem_conn:
        Parent element node IDs.

    coords:
        Mesh coordinates, shape (n_nodes, 3)

    Returns
    -------
    face_nodes_out:
        Reordered face nodes whose cross-product normal points outward.
    """
    face_nodes = np.asarray(face_nodes, dtype=np.int64)

    face_pts = coords[face_nodes]
    elem_pts = coords[elem_conn]

    face_centroid = np.mean(face_pts, axis=0)
    elem_centroid = np.mean(elem_pts, axis=0)

    v1 = face_pts[1] - face_pts[0]
    v2 = face_pts[2] - face_pts[0]

    n = np.cross(v1, v2)

    # Vector from face to element interior.
    to_elem = elem_centroid - face_centroid

    # If normal points toward the element interior, flip it.
    if np.dot(n, to_elem) > 0.0:
        face_nodes = face_nodes[::-1]

    return face_nodes


@dataclass
class BoundaryEntities:
    edges_2d: Optional[np.ndarray] = None       # shape (n_edges, 2)
    tri_faces_3d: Optional[np.ndarray] = None   # shape (n_tri, 3)
    quad_faces_3d: Optional[np.ndarray] = None  # shape (n_quad, 4)


def get_boundary_entities(
    domain,
    sset_names: List[str],
    side_set_format: str = "exodus",
    deduplicate: bool = True,
) -> BoundaryEntities:
    """
    Extract 2D edges or 3D faces from side sets.

    Parameters
    ----------
    domain:
        Object with domain.fspace.mesh.

    sset_names:
        List of side-set names to combine.

    side_set_format:
        "exodus":
            Side sets contain (element_id, side_id) pairs.

        "nodes":
            Side sets already contain node IDs.

    deduplicate:
        Remove duplicate boundary entities.

    Returns
    -------
    BoundaryEntities
    """
    mesh = domain.mesh
    coords = np.asarray(mesh.coords)
    spatial_dim = coords.shape[1]

    raw_ssets = []
    for name in sset_names:
        raw_ssets.append(np.asarray(mesh.sideSets[name], dtype=np.int64))

    raw = np.vstack(raw_ssets)

    if side_set_format not in ("exodus", "nodes"):
        raise ValueError("side_set_format must be 'exodus' or 'nodes'.")

    # -------------------------------------------------------------------------
    # Case A: side sets already contain node IDs.
    # -------------------------------------------------------------------------
    if side_set_format == "nodes":
        entities = raw.copy()

        # Convert to zero-based if necessary.
        n_nodes = coords.shape[0]
        entities = to_zero_based_connectivity(entities, n_nodes)

        if spatial_dim == 2:
            if entities.shape[1] != 2:
                raise ValueError(
                    f"2D node-based side sets should have shape (n, 2). "
                    f"Got {entities.shape}."
                )

            # For an unsigned line-segment ADF, orientation is not important.
            # Sorting helps deduplicate.
            if deduplicate:
                sorted_edges = np.sort(entities, axis=1)
                edges = np.unique(sorted_edges, axis=0)
            else:
                edges = entities

            return BoundaryEntities(edges_2d=edges)

        elif spatial_dim == 3:
            if entities.shape[1] == 3:
                tri_faces = entities
                quad_faces = None
            elif entities.shape[1] == 4:
                tri_faces = None
                quad_faces = entities
            else:
                raise ValueError(
                    f"3D node-based side sets should have "
                    f"3 or 4 nodes per face."
                    f"Got {entities.shape}."
                )

            # WARNING:
            # For 3D node-based side sets, orientation may be unknown.
            # The ADF for Neumann BCs requires inward-positive phi.
            # Prefer side_set_format='exodus' when possible so faces can be
            # oriented using the parent element centroid.
            if deduplicate:
                if tri_faces is not None:
                    key = np.sort(tri_faces, axis=1)
                    _, idx = np.unique(key, axis=0, return_index=True)
                    tri_faces = tri_faces[np.sort(idx)]

                if quad_faces is not None:
                    key = np.sort(quad_faces, axis=1)
                    _, idx = np.unique(key, axis=0, return_index=True)
                    quad_faces = quad_faces[np.sort(idx)]

            return BoundaryEntities(
                tri_faces_3d=tri_faces,
                quad_faces_3d=quad_faces,
            )

        else:
            raise ValueError(f"Unsupported spatial dimension: {spatial_dim}")

    # -------------------------------------------------------------------------
    # Case B: Exodus-style side set: (element_id, side_id).
    # -------------------------------------------------------------------------
    if side_set_format == "exodus":
        if raw.shape[1] != 2:
            raise ValueError(
                f"Exodus side sets should have shape (n, 2): "
                f"(element_id, side_id). Got {raw.shape}."
            )

        elem_lookup = build_element_lookup(mesh)

        if spatial_dim == 2:
            edges = []

            for elem_id, side_id in raw:
                elem_id = int(elem_id)
                side_id = int(side_id)

                rec = elem_lookup[elem_id]
                elem_type = rec.elem_type
                conn = rec.conn

                if elem_type not in SIDE_NODES:
                    raise ValueError(
                        f"Element type {elem_type} is not a"
                        " supported 2D element."
                    )

                local_nodes = SIDE_NODES[elem_type][side_id]
                edge_nodes = conn[local_nodes]
                edges.append(orient_edge(edge_nodes, conn, coords))

            edges = np.asarray(edges, dtype=np.int64)

            if deduplicate:
                _, idx = np.unique(
                    np.sort(edges, axis=1), axis=0, return_index=True
                )
                edges = edges[np.sort(idx)]

            return BoundaryEntities(edges_2d=edges)

        elif spatial_dim == 3:
            tri_faces = []
            quad_faces = []

            for elem_id, side_id in raw:
                elem_id = int(elem_id)
                side_id = int(side_id)

                rec = elem_lookup[elem_id]
                elem_type = rec.elem_type
                conn = rec.conn

                if elem_type not in SIDE_NODES:
                    raise ValueError(
                        f"Element type {elem_type} is not a"
                        " supported 3D element."
                    )

                local_nodes = SIDE_NODES[elem_type][side_id]
                face_nodes = conn[local_nodes]

                # Orient face outward relative to parent element.
                face_nodes = orient_face_outward(face_nodes, conn, coords)

                if len(face_nodes) == 3:
                    tri_faces.append(face_nodes)
                elif len(face_nodes) == 4:
                    quad_faces.append(face_nodes)
                else:
                    raise ValueError(
                        "Only triangular and quadrilateral faces supported."
                    )

            tri_faces = (
                np.asarray(tri_faces, dtype=np.int64)
                if len(tri_faces) > 0
                else None
            )

            quad_faces = (
                np.asarray(quad_faces, dtype=np.int64)
                if len(quad_faces) > 0
                else None
            )

            if deduplicate:
                if tri_faces is not None:
                    key = np.sort(tri_faces, axis=1)
                    _, idx = np.unique(key, axis=0, return_index=True)
                    tri_faces = tri_faces[np.sort(idx)]

                if quad_faces is not None:
                    key = np.sort(quad_faces, axis=1)
                    _, idx = np.unique(key, axis=0, return_index=True)
                    quad_faces = quad_faces[np.sort(idx)]

            return BoundaryEntities(
                tri_faces_3d=tri_faces,
                quad_faces_3d=quad_faces,
            )

        else:
            raise ValueError(f"Unsupported spatial dimension: {spatial_dim}")


def merge_collinear_edges(edges, coords, tol: float = 1.0e-6):
    """
    Join connected edges that lie on one line, going the same way.

    Besides being cheaper, this is more accurate. The distance function is only
    normalized away from the ends of segments, and the ends of mesh edges are
    the nodes, where fields are usually evaluated.

    :return: end points of the segments, shape (n_segments, 2, 2)
    """
    edges = [tuple(int(n) for n in edge) for edge in edges]
    directions = [coords[b] - coords[a] for a, b in edges]
    directions = [d / np.linalg.norm(d) for d in directions]
    starting_at, ending_at = {}, {}
    for e, (a, b) in enumerate(edges):
        starting_at.setdefault(a, []).append(e)
        ending_at.setdefault(b, []).append(e)

    unused = set(range(len(edges)))
    segments = []
    while unused:
        first = min(unused)
        unused.remove(first)
        a, b = edges[first]

        # compare to the first edge, so fine curved boundaries do not merge
        def find(candidates):
            for e in candidates:
                if e in unused and \
                        np.allclose(directions[e], directions[first], 0., tol):
                    unused.remove(e)
                    return e
            return None

        while (e := find(starting_at.get(b, []))) is not None:
            b = edges[e][1]
        while (e := find(ending_at.get(a, []))) is not None:
            a = edges[e][0]
        segments.append(coords[[a, b]])
    return np.array(segments)


def _polygon_area_vector(polygon):
    return 0.5 * np.sum(
        np.cross(polygon - polygon[0], np.roll(polygon, -1, 0) - polygon[0]),
        axis=0
    )


def merge_coplanar_faces(faces, coords, tol: float = 1.0e-6):
    """
    Join connected faces that lie on one plane, if they make up a convex
    polygon. Others are left as they are. See ``merge_collinear_edges``.

    :param faces: list of arrays with the nodes of each face, oriented outward
    :return: list of polygons, each with shape (n_vertices, 3)
    """
    size = np.max(np.ptp(coords, axis=0))
    polygons = [coords[face] for face in faces]
    areas = np.array([_polygon_area_vector(p) for p in polygons])
    normals = areas / np.linalg.norm(areas, axis=1, keepdims=True)
    offsets = np.array([
        n @ np.mean(p, axis=0) for n, p in zip(normals, polygons)
    ]) / size
    # adding zero turns -0. into 0.
    _, planes = np.unique(
        np.round(np.column_stack((normals, offsets)), 5) + 0.0,
        axis=0, return_inverse=True
    )
    planes = planes.ravel()

    merged = []
    for plane in range(planes.max() + 1):
        ids = np.flatnonzero(planes == plane)
        nodes = np.concatenate([faces[i] for i in ids])
        members = np.repeat(np.arange(len(ids)), [len(faces[i]) for i in ids])
        _, nodes = np.unique(nodes, return_inverse=True)
        incidence = coo_matrix(
            (np.ones(len(nodes)), (members, nodes.ravel()))
        ).tocsr()
        n_parts, parts = connected_components(incidence @ incidence.T)
        for part in range(n_parts):
            part = ids[parts == part]
            polygon = _convex_union(
                [polygons[i] for i in part], normals[part[0]], tol
            )
            if polygon is None:
                merged.extend(polygons[i] for i in part)
            else:
                merged.append(polygon)
    return merged


def _convex_union(polygons, normal, tol):
    """
    Union of polygons in a plane, or None if it is not convex
    """
    points = np.concatenate(polygons)
    e1 = polygons[0][1] - polygons[0][0]
    e1 = e1 / np.linalg.norm(e1)
    # counter clockwise in this basis is outward
    xs = (points - points[0]) @ np.column_stack((e1, np.cross(normal, e1)))
    try:
        hull = ConvexHull(xs)
    except QhullError:
        return None

    # volume is the area in 2D
    area = sum(_polygon_area_vector(p) @ normal for p in polygons)
    if abs(hull.volume - area) > tol * area:
        return None

    # drop points in the middle of straight sides
    ids = hull.vertices
    prev, after = xs[np.roll(ids, 1)], xs[np.roll(ids, -1)]
    d1, d2 = xs[ids] - prev, after - xs[ids]
    sines = (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / (
        np.linalg.norm(d1, axis=1) * np.linalg.norm(d2, axis=1)
    )
    return points[ids[sines > tol]]


def _split_untrimmed(shapes, coords, tol: float = 1.0e-6):
    """
    Find the segments or polygons that have the whole mesh on one side of their
    line or plane, with nothing on it besides themselves. This holds for all
    sides of a convex domain. The distance to the line or plane is then exact
    in the domain. It is also linear, unlike the distance to a finite shape,
    which bends around its ends and has singular second derivatives there.

    :return: points on, and inward normals of, the lines or planes, and the
        remaining shapes
    """
    tol = tol * np.max(np.ptp(coords, axis=0))
    points, normals, trimmed = [], [], []
    for shape in shapes:
        if len(shape) == 2:
            e = shape[1] - shape[0]
            normal = np.array([e[1], -e[0]])
        else:
            normal = -_polygon_area_vector(shape)
        normal = normal / np.linalg.norm(normal)
        f = (coords - shape[0]) @ normal
        on_plane = coords[np.abs(f) <= tol]

        # inside of the ends of the segment, or the sides of the polygon
        is_inside = np.ones(len(on_plane), dtype=bool)
        for a, b in zip(shape, np.roll(shape, -1, axis=0)):
            inward = b - a if len(shape) == 2 else np.cross(-normal, b - a)
            inward = inward / np.linalg.norm(inward)
            is_inside &= (on_plane - a) @ inward >= -tol

        if np.all(f >= -tol) and np.all(is_inside):
            points.append(shape[0])
            normals.append(normal)
        else:
            trimmed.append(shape)
    return np.array(points), np.array(normals), trimmed


def boundary_tolerance(domain):
    """
    Distance below which a point is considered to be on the boundary
    """
    eps = float(jnp.finfo(jnp.asarray(0.0).dtype).eps)
    return 100.0 * eps * float(np.max(np.abs(np.asarray(domain.mesh.coords))))


def _distances_to_shapes(
    domain, ssets, side_set_format="exodus", deduplicate=True
):
    """
    :return: function of a point giving the distance to each segment or polygon
        that makes up the side sets, and whether the point is on the end of one
        where its distance is not smooth. Also the number of these shapes
    """
    coords = np.asarray(domain.mesh.coords)
    tol = boundary_tolerance(domain)

    entities = get_boundary_entities(
        domain,
        sset_names=ssets,
        side_set_format=side_set_format,
        deduplicate=deduplicate,
    )

    if coords.shape[1] == 2:
        if entities.edges_2d is None or len(entities.edges_2d) == 0:
            raise ValueError("No 2D boundary edges were found.")
        shapes = merge_collinear_edges(entities.edges_2d, coords)
        level_sets = _segment_level_sets
    elif coords.shape[1] == 3:
        faces = [
            face for group in (entities.tri_faces_3d, entities.quad_faces_3d)
            if group is not None for face in group
        ]
        if len(faces) == 0:
            raise ValueError("No 3D boundary faces were found.")
        shapes = merge_coplanar_faces(faces, coords)
        level_sets = _polygon_level_sets
    else:
        raise ValueError(f"Unsupported spatial dimension: {coords.shape[1]}")

    points, normals, trimmed = _split_untrimmed(shapes, coords)
    # one batch for each number of vertices
    trimmed = [
        np.array([shape for shape in trimmed if len(shape) == n])
        for n in sorted({len(shape) for shape in trimmed})
    ]

    def distances(x):
        phis, on_ends = [], []
        for shape in trimmed:
            f, t = vmap(level_sets, in_axes=(None, 0))(x, jnp.asarray(shape))
            phis.append(_trimmed_adf(f, t, tol))
            on_ends.append((jnp.abs(f) <= tol) & (jnp.abs(t) <= tol))
        if len(points) > 0:
            f = jnp.sum((x - points) * normals, axis=1)
            phis.append(jnp.where(f < -tol, -f, f))
            on_ends.append(jnp.zeros(len(points), dtype=bool))
        return jnp.concatenate(phis), jnp.concatenate(on_ends)

    return distances, len(shapes)


def distance_function(
    domain,
    ssets: List[str],
    m: float = 1.0,
    side_set_format: str = "exodus",
    deduplicate: bool = True,
):
    """
    Build an approximate distance function phi(x) for boundary side sets.

    It is zero on the side sets, positive elsewhere, and its derivative normal
    to them is one except where flat parts of the boundary meet. Flat parts
    are joined, whatever the number of elements along them.

    Supports:
        2D:
            TRI3, QUAD4 element side sets -> edges
            or node-based edge side sets

        3D:
            TET4 side sets -> triangular faces
            HEX8 side sets -> quadrilateral faces
            or node-based triangular/quadrilateral face side sets

    Parameters
    ----------
    domain:
        Object with domain.mesh.

    ssets:
        List of side-set names.

    m:
        R-equivalence exponent.
        Usually start with m = 1.0.

    side_set_format:
        "exodus":
            side sets contain (element_id, side_id) pairs.

        "nodes":
            side sets already contain boundary node IDs. These are not
            oriented, so derivatives on the boundary may have the wrong sign.

    deduplicate:
        Whether to remove repeated edges/faces.

    Returns
    -------
    phi:
        Function mapping one point with shape (dim,) to a scalar. Use vmap for
        several points.
    """
    distances, _ = _distances_to_shapes(
        domain, ssets, side_set_format, deduplicate
    )

    def phi(x):
        return r_equiv_combine(distances(x)[0], m=m)

    return phi


def singular_points(domain, ssets: List[List[str]]):
    """
    Build a function to tell whether distances to side sets, or combinations of
    them, lack derivatives at a point. These are corners between flat parts of
    the boundary, and ends of side sets.

    :param ssets: side sets of each boundary
    :return: the function, and the number of segments or polygons there are
    """
    funcs, n_shapes = [], 0
    for names in ssets:
        func, n = _distances_to_shapes(domain, names)
        funcs.append(func)
        n_shapes = n_shapes + n
    tol = boundary_tolerance(domain)

    def is_singular(x):
        n_touching, on_end = 0, False
        for func in funcs:
            phis, on_ends = func(x)
            n_touching = n_touching + jnp.sum(phis <= tol)
            on_end = on_end | jnp.any(on_ends)
        return on_end | (n_touching > 1)

    return is_singular, n_shapes


class Coefficients(NamedTuple):
    """
    See ``solution_structure``
    """
    g: Any
    dg: Any
    h: Any
    z: Any
    dz: Any
    r: Any
    direction: Any


def solution_structure(
    domain,
    dirichlet_ssets: List[List[str]],
    neumann_ssets: List[List[str]],
    m: float = 1.0
):
    r"""
    Coefficients of a trial function that satisfies boundary conditions for
    any networks N and M.

    The conditions are u = g_i on Dirichlet boundaries and du/dn = h_j on
    Neumann boundaries, where n points outward. The former are satisfied by

    .. math::
      v = \sum_i w_i g_i + \phi_D N

    with inverse distance weights w_i, and the distance phi_D to all Dirichlet
    boundaries. Following approach I (eqn. 33) of Sukumar and Srivastava (2022)
    the normal derivatives are then corrected by

    .. math::
      u = v - \sum_j \psi_j\left(\nabla\phi_j\cdot\nabla v + h_j
      - \phi_j M\right)

    For one boundary of each kind psi_j is phi_D phi_j / (phi_D + phi_j), the
    distance to both. In general

    .. math::
      \psi_j = \phi_j\frac{\phi_D}{\phi_D + \phi_j}
      \prod_{k\neq j}\frac{\phi_k^2}{\phi_k^2 + \phi_j^2}

    which is zero on Dirichlet boundaries, and has a normal derivative of one
    on boundary j and zero on other Neumann boundaries.

    The result is linear in the network and in the boundary conditions,

    .. math::
      u = \sum_i (g^c_i g_i + dg^c_i\mathbf{d}\cdot\nabla g_i)
      + \sum_j h^c_j h_j + z^c N + dz^c\mathbf{d}\cdot\nabla N + r^c M

    where the names are those of the fields of ``Coefficients``. None of these
    depend on the networks.

    M = N also satisfies the conditions, but is hard to train. Second normal
    derivatives of u at a Neumann boundary are then set by those of N alone,
    which appear as a degenerate operator, -(\phi N'')'.

    :param dirichlet_ssets: side sets of each Dirichlet condition
    :param neumann_ssets: side sets of each Neumann condition
    :param m: R-equivalence exponent
    :return: function of a point giving ``Coefficients``
    """
    dirichlet_phis = [
        distance_function(domain, ssets, m=m) for ssets in dirichlet_ssets
    ]
    neumann_phis = [
        distance_function(domain, ssets, m=m) for ssets in neumann_ssets
    ]
    tol = boundary_tolerance(domain)

    def dirichlet_part(x):
        """
        Weights w_i and distance phi_D
        """
        if len(dirichlet_phis) == 0:
            return jnp.zeros(0), jnp.ones(())
        phis = jnp.array([phi(x) for phi in dirichlet_phis])
        # Scaled by the distance to the closest boundary, so that they can be
        # evaluated and differentiated on it. Averages where several meet
        k = jnp.argmin(phis)
        is_zero = phis <= tol
        is_closest = jnp.arange(len(dirichlet_phis)) == k
        weights = phis[k] / jnp.where(is_closest | is_zero, 1.0, phis)
        weights = jnp.where(is_closest | is_zero, 1.0, weights)
        return weights / jnp.sum(weights), r_equiv_combine(phis, m=m)

    def ratio(a, b):
        # a / (a + b), or zero if both are
        total = a + b
        is_zero = total <= 0.0
        return jnp.where(is_zero, 0.0, a / jnp.where(is_zero, 1.0, total))

    def coefficients(x):
        weights, phi_d = dirichlet_part(x)
        if len(neumann_phis) == 0:
            return Coefficients(
                g=weights, dg=jnp.zeros_like(weights), h=jnp.zeros(0),
                z=phi_d, dz=jnp.zeros(()), r=jnp.zeros(()),
                direction=jnp.zeros_like(x)
            )

        phis, grad_phis = [], []
        for phi in neumann_phis:
            phi_j, grad_phi_j = jax.value_and_grad(phi)(x)
            phis.append(phi_j)
            grad_phis.append(grad_phi_j)

        psis = []
        for j, phi_j in enumerate(phis):
            psi = phi_j
            if len(dirichlet_phis) > 0:
                psi = psi * ratio(phi_d, phi_j)
            for k, phi_k in enumerate(phis):
                if k != j:
                    psi = psi * ratio(phi_k ** 2, phi_j ** 2)
            psis.append(psi)

        direction = -sum(psi * dphi for psi, dphi in zip(psis, grad_phis))
        _, (dweights, dphi_d) = jax.jvp(dirichlet_part, (x,), (direction,))
        return Coefficients(
            g=weights + dweights,
            dg=weights,
            h=-jnp.array(psis),
            z=phi_d + dphi_d,
            dz=phi_d,
            r=sum(psi * phi for psi, phi in zip(psis, phis)),
            direction=direction
        )

    return coefficients
