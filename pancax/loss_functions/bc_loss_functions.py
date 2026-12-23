from .base_loss_function import BCLossFunction
from jax import vmap
from pancax.networks.trial_function import TrialFunction
from typing import Optional
import jax.numpy as jnp


class DirichletBCLoss(BCLossFunction):
    weight: float

    def __init__(self, weight: Optional[float] = 1.0):
        self.weight = weight

    def __call__(self, params, domain):
        error = vmap(self.load_step, in_axes=(None, None, 0))(
            params, domain, domain.times
        ).mean()
        return self.weight * error, dict(dirichlet_bc=error)

    def load_step(self, params, domain, t):
        field_network, props = params
        # TODO switch to using a jax.lax.scan below
        # error = 0.0
        # for bc in domain.dirichlet_bcs:
        #   coords = domain.coords[domain.mesh.nodeSets[bc.nodeSet]]
        #   us_predicted = \
        #       vmap(domain.physics.field_values, in_axes=(None, 0, None))(
        #     field_network, coords, t
        #   )[:, bc.component]
        #   us_expected = vmap(bc.function, in_axes=(0, None))(coords, t)
        #   error += jnp.square(us_predicted - us_expected).mean()

        # print(type(domain.dirichlet_bcs))
        def vmap_func(bc):
            coords = domain.coords[domain.mesh.nodeSets[bc.nodeSet]]
            us_predicted = vmap(
                domain.physics.field_values,
                in_axes=(None, 0, None)
            )(field_network, coords, t)[:, bc.component]
            us_expected = vmap(bc.function, in_axes=(0, None))(coords, t)
            return jnp.square(us_predicted - us_expected).mean()

        # errors = vmap(vmap_func)(domain.dirichlet_bcs)
        # error = jnp.sum(errors)
        error = 0.0
        for bc in domain.dirichlet_bcs:
            error = error + vmap_func(bc)
        return error


class NeumannBCLoss(BCLossFunction):
    """
    Mean squared error in the ``neumann_bcs`` of a problem, for strong forms.
    Each condition contributes its average over its side set.

    This is needed for tractions in ``SolidMechanics``. ``Parameters_v2``
    satisfies conditions on normal derivatives without it.
    """
    weight: float

    def __init__(self, weight: Optional[float] = 1.0):
        self.weight = weight

    def __call__(self, params, problem):
        error = vmap(self.load_step, in_axes=(None, None, 0))(
            params, problem, problem.times
        ).mean()
        return self.weight * error, dict(neumann_bc=error)

    def load_step(self, params, problem, t):
        field, physics, _ = params
        if isinstance(field, TrialFunction):
            field, _ = field.split_nodal()

        # components on the same side set share evaluations of the flux
        groups = {}
        for bc, surface in zip(problem.neumann_bcs, problem.neumann_surfaces):
            groups.setdefault(bc.sideset, (surface, []))[1].append(bc)

        error = jnp.zeros(())
        for surface, bcs in groups.values():
            def squared_errors(x, n):
                flux = physics.strong_form_neumann_bc(field, x, t, n)
                return jnp.array([
                    jnp.square(flux[bc.component] - bc.function(x, t))
                    for bc in bcs
                ])

            errors = vmap(vmap(squared_errors))(surface.xs, surface.normals)
            error = error + jnp.sum(
                surface.JxWs[..., None] * errors
            ) / jnp.sum(surface.JxWs)
        return error
