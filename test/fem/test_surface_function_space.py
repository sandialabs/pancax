from pancax.fem import Hex8Element, Mesh, Quad4Element, SimplexTriElement
from pancax.fem import SurfaceFunctionSpace, Tet4Element, Tet10Element
from pancax.fem import Quad9Element
from pancax.fem import create_higher_order_mesh_from_simplex_mesh
from pancax.fem import read_exodus_mesh
from pathlib import Path
import jax.numpy as jnp
import numpy as np
import pytest


ELEMENTS = [
    SimplexTriElement(1), SimplexTriElement(2), SimplexTriElement(3),
    Quad4Element(), Quad9Element(), Tet4Element(), Tet10Element(),
    Hex8Element()
]


def one_element_mesh(element, coords=None):
    coords = np.asarray(element.coordinates if coords is None else coords)
    n_sides = len(element.faceNodes)
    return Mesh(
        jnp.asarray(coords), jnp.arange(len(coords))[None], None, element,
        None, sideSets={
            "all": np.array([[0, n] for n in range(n_sides)]),
            **{f"side_{n}": np.array([[0, n]]) for n in range(n_sides)}
        }
    )


@pytest.mark.parametrize("element", ELEMENTS, ids=lambda e: type(e).__name__)
def test_divergence_theorem_on_one_element(element):
    # the integral of n_i x_i is the volume for each i
    shape = np.array([[1.2, 0.3, 0.1], [-0.2, 0.9, 0.2], [0.1, 0.3, 1.1]])
    nd = element.coordinates.shape[1]
    F = shape[:nd, :nd]
    coords = np.asarray(element.coordinates) @ F.T
    mesh = one_element_mesh(element, coords)
    volume = np.linalg.det(F) * {
        "SimplexTriElement": 1. / 2., "Quad4Element": 4., "Quad9Element": 4.,
        "Tet4Element": 1. / 6., "Tet10Element": 1. / 6., "Hex8Element": 8.
    }[type(element).__name__]

    totals = np.zeros(nd)
    for n in range(len(element.faceNodes)):
        surface = SurfaceFunctionSpace(mesh, f"side_{n}")
        # flat side, so the normal is that of any points on it
        points = np.asarray(surface.xs[0])
        _, _, vh = np.linalg.svd(points - points.mean(axis=0))
        normal = vh[-1]
        normal = normal * np.sign(normal @ (points[0] - coords.mean(axis=0)))
        for i in range(nd):
            totals[i] += normal[i] * surface.integrate_product(
                lambda x: 1., jnp.asarray(coords[:, i])
            )
    assert np.allclose(totals, volume)


@pytest.mark.parametrize("element", ELEMENTS, ids=lambda e: type(e).__name__)
def test_only_nodes_of_a_side_contribute(element):
    mesh = one_element_mesh(element)
    for n, nodes in enumerate(np.asarray(element.faceNodes)):
        surface = SurfaceFunctionSpace(mesh, f"side_{n}")
        others = np.setdiff1d(np.arange(len(element.coordinates)), nodes)
        assert np.allclose(surface.shapes[0][:, others], 0., atol=1.e-12)
        assert np.all(np.max(np.abs(surface.shapes[0][:, nodes]), 0) > 1.e-3)


def test_curved_side():
    element = SimplexTriElement(2)
    coords = np.array(element.coordinates)
    # bend the side between the first and last nodes of side 0
    nodes = np.asarray(element.faceNodes)[0]
    a, m, b = coords[nodes]
    normal = np.array([b[1] - a[1], a[0] - b[0]])
    coords[nodes[1]] = m + 0.2 * normal
    surface = SurfaceFunctionSpace(
        one_element_mesh(element, coords), "side_0", degree=19
    )
    # length of y = 4 h x (1 - x) for x between 0 and 1
    s = 4. * 0.2
    expected = 0.5 * np.sqrt(1. + s**2) + np.arcsinh(s) / (2. * s)
    assert np.allclose(jnp.sum(surface.JxWs), expected * np.linalg.norm(b - a))


@pytest.mark.parametrize("mesh_file, order", [
    ("mesh_1x.g", 1), ("mesh_1x.g", 2), ("mesh_quad4.g", 1),
    ("mesh_quad9.g", 2), ("mesh_hex8.g", 1)
])
def test_side_sets_of_unit_square_and_cube(mesh_file, order):
    mesh = read_exodus_mesh(str(Path(__file__).parent / mesh_file))
    if isinstance(mesh.parentElement, SimplexTriElement):
        mesh = create_higher_order_mesh_from_simplex_mesh(
            mesh, order, copyNodeSets=True
        )
    lengths = np.ptp(np.asarray(mesh.coords), axis=0)
    for name in mesh.sideSets:
        surface = SurfaceFunctionSpace(mesh, name)
        axis = np.argmin(np.ptp(np.asarray(surface.xs), axis=(0, 1)))
        others = np.delete(np.arange(len(lengths)), axis)
        area = np.prod(lengths[others])
        # linear load times linear field
        i = others[0]
        x_0 = jnp.min(mesh.coords[:, i])
        value = surface.integrate_product(
            lambda x: x[i] - x_0, mesh.coords[:, i] - x_0
        )
        assert np.allclose(value, area * lengths[i]**2 / 3.)
        # sides are at the minimum or maximum of one coordinate
        side = surface.xs[0, 0, axis]
        sign = 1. if np.isclose(side, jnp.max(mesh.coords[:, axis])) else -1.
        assert np.allclose(surface.normals, sign * np.eye(len(lengths))[axis])


def test_unknown_side_set():
    with pytest.raises(ValueError, match="side_7"):
        SurfaceFunctionSpace(one_element_mesh(Quad4Element()), "side_7")
