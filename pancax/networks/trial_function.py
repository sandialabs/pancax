from .base import AbstractPancaxModel
from jaxtyping import Array, Float, Int
from pancax.distance_functions import singular_points, solution_structure
from typing import Any, Callable, List, Optional
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import warnings


# With fewer segments or polygons on the boundary than this, calculating
# derivatives of coefficients in each step is faster than expanding them about
# the nodes. Measured on a GPU
MIN_SHAPES_FOR_NODAL_DERIVATIVES = 100


class NodalCoefficients(eqx.Module):
    """
    Coefficients of a trial function at the nodes, and optionally their first
    and second derivatives. These do not depend on the network, so there is no
    need to calculate them again in each training step.
    """
    values: List[Any]
    gradients: Optional[List[Any]]
    hessians: Optional[List[Any]]


class TrialFunction(AbstractPancaxModel):
    """
    Network with the Dirichlet and Neumann boundary conditions of a problem
    built in. See ``solution_structure`` for its form. Neumann conditions are
    only built in for collocation domains, i.e. strong forms.

    Zero initial conditions are also built in for problems that depend on time,
    by scaling the network with t.

    :param problem: problem with boundary conditions that have side sets
    :param model: network taking normalized coordinates and time. With Neumann
        conditions it should have 2 * n_dofs outputs, where the second half are
        the functions M in ``solution_structure``. With n_dofs outputs these
        are the same as the first, which trains to much larger errors.
    """
    model: AbstractPancaxModel
    normalize_time: bool  # to help with static problems
    n_dofs: int
    # functions of (x, t) for each dof, in the order of their coefficients
    dirichlet_functions: List[List[Callable]]
    neumann_functions: List[List[Callable]]
    # dofs with boundary conditions on the same side sets share a structure
    structures: List[Callable]
    has_neumann: List[bool]
    has_remainder_outputs: bool
    dof_to_structure: List[int]
    nodal: Optional[NodalCoefficients]
    # nodes where the coefficients have derivatives, i.e. not at corners
    smooth_nodes: Int[Array, "ns"]
    t_min: Float[Array, "1"]
    t_max: Float[Array, "1"]
    x_mins: Float[Array, "nd"]  # = jnp.zeros(3)
    x_maxs: Float[Array, "nd"]  # = jnp.zeros(3)

    def __init__(self, problem, model) -> None:
        self.model = model
        self.n_dofs = problem.physics.n_dofs
        self.t_min = jnp.min(problem.times, axis=0)
        self.t_max = jnp.max(problem.times, axis=0)
        self.x_mins = jnp.min(problem.coords, axis=0)
        self.x_maxs = jnp.max(problem.coords, axis=0)
        self.normalize_time = not bool(jnp.allclose(self.t_min, self.t_max))

        # Neumann conditions are natural in variational forms, where energies
        # account for them, not the trial function
        is_strong_form = not hasattr(problem.domain, "fspace")
        # Tractions depend on all of the gradient, and are not built in either
        is_built_in = is_strong_form and \
            problem.physics.neumann_is_normal_derivative
        neumann_bcs = problem.neumann_bcs if is_built_in else []

        self.dirichlet_functions = []
        self.neumann_functions = []
        self.dof_to_structure = []
        ssets = []
        for n in range(self.n_dofs):
            dbcs = [bc for bc in problem.dirichlet_bcs if bc.component == n]
            nbcs = [bc for bc in neumann_bcs if bc.component == n]
            for bc in dbcs:
                if bc.sset_name is None:
                    raise ValueError(
                        "Distance functions need a sset_name for each "
                        f"DirichletBC, but got {bc}"
                    )
            key = (
                tuple(_as_tuple(bc.sset_name) for bc in dbcs),
                tuple(_as_tuple(bc.sideset) for bc in nbcs)
            )
            if key not in ssets:
                ssets.append(key)
            self.dof_to_structure.append(ssets.index(key))
            self.dirichlet_functions.append([bc.function for bc in dbcs])
            self.neumann_functions.append([bc.function for bc in nbcs])

        self.structures = [
            solution_structure(problem.domain, *k) for k in ssets
        ]
        self.has_neumann = [len(nbcs) > 0 for _, nbcs in ssets]

        n_outputs = eqx.filter_eval_shape(
            model, jnp.zeros(problem.coords.shape[1] + 1)
        ).shape[0]
        if n_outputs not in (self.n_dofs, 2 * self.n_dofs):
            raise ValueError(
                f"Expected a network with {self.n_dofs} or {2 * self.n_dofs} "
                f"outputs, but got {n_outputs}"
            )
        self.has_remainder_outputs = n_outputs == 2 * self.n_dofs
        if any(self.has_neumann) and not self.has_remainder_outputs:
            warnings.warn(
                "Networks for problems with Neumann conditions train much "
                f"better with {2 * self.n_dofs} outputs, two for each dof"
            )

        # below is evaluated in batches since these can have many faces
        def at_nodes(func):
            return jax.lax.map(func, problem.coords, batch_size=1024)

        def coefficients(x):
            return [structure(x) for structure in self.structures]

        singular = [
            singular_points(problem.domain, dbcs + nbcs)
            for dbcs, nbcs in ssets
        ]
        n_shapes = sum(n for _, n in singular)

        # only strong forms need derivatives at the nodes
        gradients, hessians = None, None
        if is_strong_form and n_shapes > MIN_SHAPES_FOR_NODAL_DERIVATIVES:
            gradient = jax.jacfwd(coefficients)
            gradients = at_nodes(gradient)
            hessians = at_nodes(jax.jacfwd(gradient))
        self.nodal = NodalCoefficients(
            at_nodes(coefficients), gradients, hessians
        )
        self.smooth_nodes = jnp.asarray(np.flatnonzero(~np.asarray(at_nodes(
            lambda x: jnp.any(jnp.array([func(x) for func, _ in singular]))
        ))))

    def __call__(self, x, t, coefficients=None):
        """
        :param coefficients: coefficients at x if these are already known,
            from ``nodal.values`` or ``expand_coefficients``
        """
        if coefficients is None:
            coefficients = [structure(x) for structure in self.structures]
        t = jnp.reshape(t, ())

        def network(x):
            x_norm = (x - self.x_mins) / (self.x_maxs - self.x_mins)
            if self.normalize_time:
                t_norm = (t - self.t_min) / (self.t_max - self.t_min)
                # this will potentially do something stupid and enforce zero
                # ics even if you provide explicit ics
                return t * self.model(jnp.hstack((x_norm, t_norm)))
            return self.model(jnp.hstack((x_norm, t)))

        # network values, and derivatives in the direction of each structure
        z, dzs = None, []
        for c, has_neumann in zip(coefficients, self.has_neumann):
            if has_neumann:
                z, dz = jax.jvp(network, (x,), (c.direction,))
                dzs.append(dz)
            else:
                dzs.append(None)
        if z is None:
            z = network(x)

        us = []
        for n in range(self.n_dofs):
            s = self.dof_to_structure[n]
            c = coefficients[s]
            u = c.z * z[n]
            if self.has_neumann[s]:
                n_r = n + self.n_dofs if self.has_remainder_outputs else n
                u = u + c.dz * dzs[s][n] + c.r * z[n_r]
            for i, func in enumerate(self.dirichlet_functions[n]):
                if self.has_neumann[s]:
                    g, dg = jax.jvp(
                        lambda x: jnp.asarray(func(x, t), x.dtype),
                        (x,), (c.direction,)
                    )
                    u = u + c.g[i] * g + c.dg[i] * dg
                else:
                    u = u + c.g[i] * func(x, t)
            for j, func in enumerate(self.neumann_functions[n]):
                u = u + c.h[j] * func(x, t)
            us.append(u)
        return jnp.array(us)

    def split_nodal(self):
        """
        :return: self without the coefficients at the nodes, and these
            coefficients, which are never trained
        """
        field = eqx.tree_at(
            lambda f: f.nodal, self, None, is_leaf=lambda x: x is None
        )
        return field, jax.lax.stop_gradient(self.nodal)

    def at_node(self, x_0, nodal):
        """
        Field that is equal to this one at a node, including first and second
        derivatives, but cheaper to evaluate.

        :param x_0: coordinates of the node
        :param nodal: coefficients at this node, with derivatives
        """
        def field(x, t):
            dx = x - x_0

            # sums, since each matrix product would be a separate GPU kernel
            def expand(c, dc, ddc):
                slope = dc + 0.5 * jnp.sum(ddc * dx, axis=-1)
                return c + jnp.sum(slope * dx, axis=-1)

            return self(x, t, jax.tree_util.tree_map(
                expand, nodal.values, nodal.gradients, nodal.hessians
            ))

        return field


def _as_tuple(sset_name):
    if isinstance(sset_name, str):
        return (sset_name,)
    return tuple(sset_name)
