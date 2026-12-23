from .elements import Hex8Element
from .elements import Quad4Element, Quad9Element
from .elements import SimplexTriElement
from .elements import Tet4Element, Tet10Element
from .mesh import Mesh
from .quadrature_rules import create_quadrature_rule_1D
from .quadrature_rules import create_quadrature_rule_on_triangle
from jax import vmap
from jaxtyping import Array, Float, Int
from typing import Optional
import equinox as eqx
import jax.numpy as jnp
import numpy as np


def _corners_and_order(element):
    """
    :return: local nodes at the corners of each side, in order around it, and
        polynomial order of the element
    """
    faces = np.asarray(element.faceNodes)
    if isinstance(element, (Quad4Element, Tet4Element, Hex8Element)):
        return faces, 1
    elif isinstance(element, Quad9Element):
        return faces[:, [0, -1]], 2
    elif isinstance(element, Tet10Element):
        return faces[:, ::2], 2
    elif isinstance(element, SimplexTriElement):
        return faces[:, [0, -1]], element.degree
    raise TypeError(f"Unsupported element type {type(element)}")


def _quadrature_on_side(corners, degree):
    """
    :param corners: parametric coordinates of the corners of one side
    :return: parametric coordinates of quadrature points, their derivatives
        with respect to the coordinates on the side, and weights
    """
    s, w = [np.asarray(a) for a in create_quadrature_rule_1D(degree)]
    s, w = s.reshape(-1), w.reshape(-1)
    if len(corners) == 2:
        shapes = np.stack((1. - s, s), axis=1)
        dshapes = np.tile([[[-1.], [1.]]], (len(s), 1, 1))
    elif len(corners) == 3:
        xi, w = [
            np.asarray(a) for a in create_quadrature_rule_on_triangle(degree)
        ]
        shapes = np.column_stack((1. - xi[:, 0] - xi[:, 1], xi))
        dshapes = np.tile([[[-1., -1.], [1., 0.], [0., 1.]]], (len(xi), 1, 1))
    else:
        a, b = [c.ravel() for c in np.meshgrid(s, s, indexing="ij")]
        w = np.outer(w, w).ravel()
        shapes = np.stack(
            ((1. - a) * (1. - b), a * (1. - b), a * b, (1. - a) * b), axis=1
        )
        dshapes = np.stack((
            np.stack((b - 1., 1. - b, b, -b), axis=1),
            np.stack((a - 1., -a, a, 1. - a), axis=1)
        ), axis=2)
    return (
        shapes @ corners, np.einsum("qad,ai->qid", dshapes, corners), w
    )


class SurfaceFunctionSpace(eqx.Module):
    """
    Interpolation and integration on the sides of elements in a side set.

    Shape functions are those of the elements, evaluated on their sides, so
    this works for any element type and for curved sides. There is one entry
    for each side in the side set.

    :param mesh: mesh with the side set
    :param sideset: name of the side set
    :param degree: degree of polynomials to integrate exactly on flat sides
    """
    conns: Int[Array, "ns nnpe"]
    shapes: Float[Array, "ns nq nnpe"]
    xs: Float[Array, "ns nq nd"]
    JxWs: Float[Array, "ns nq"]
    normals: Float[Array, "ns nq nd"]

    def __init__(
        self, mesh: Mesh, sideset: str, degree: Optional[int] = None
    ) -> None:
        if sideset not in mesh.sideSets:
            raise ValueError(
                f"No side set {sideset} in mesh. "
                f"Available side sets are {list(mesh.sideSets)}"
            )
        element = mesh.parentElement
        corners, order = _corners_and_order(element)
        if degree is None:
            degree = 2 * order + 1

        # values for each local side, then for the sides in the side set
        shapes, tangents = [], []
        for nodes in corners:
            xi, dxi, w = _quadrature_on_side(
                np.asarray(element.coordinates)[nodes], degree
            )
            funcs = element.compute_shapes(element.coordinates, xi)
            shapes.append(np.asarray(funcs.values))
            tangents.append(
                np.einsum("qai,qid->qad", np.asarray(funcs.gradients), dxi)
            )
        sides = np.asarray(mesh.sideSets[sideset]).reshape((-1, 2))
        shapes = np.stack(shapes)[sides[:, 1]]
        tangents = np.stack(tangents)[sides[:, 1]]

        conns = np.asarray(mesh.conns)[sides[:, 0]]
        coords = np.asarray(mesh.coords)[conns]
        jacs = np.einsum("sai,sqad->sqid", coords, tangents)
        if jacs.shape[-1] == 1:
            normals = np.stack(
                (jacs[..., 1, 0], -jacs[..., 0, 0]), axis=-1
            )
        else:
            normals = np.cross(jacs[..., 0], jacs[..., 1])
        areas = np.linalg.norm(normals, axis=-1)
        normals = normals / areas[..., None]
        xs = np.einsum("sqa,sai->sqi", shapes, coords)
        # away from the center of the element, whatever order its nodes are in
        outward = xs - np.mean(coords, axis=1)[:, None, :]
        signs = np.sign(np.sum(normals * outward, axis=-1))

        self.conns = jnp.asarray(conns)
        self.shapes = jnp.asarray(shapes)
        self.xs = jnp.asarray(xs)
        self.JxWs = jnp.asarray(areas * w)
        self.normals = jnp.asarray(normals * signs[..., None])

    def integrate_product(self, func, u):
        """
        :param func: function of a point
        :param u: values of a scalar field at all nodes of the mesh
        :return: integral of the product of ``func`` and ``u``
        """
        us = jnp.einsum("sqa,sa->sq", self.shapes, u[self.conns])
        fs = vmap(vmap(lambda x: jnp.asarray(func(x), x.dtype)))(self.xs)
        return jnp.sum(self.JxWs * fs * us)
