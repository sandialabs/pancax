from .base_loss_function import PhysicsLossFunction
from jax import vmap
from pancax.networks.trial_function import TrialFunction
from typing import Optional
import jax
import jax.numpy as jnp


# NOTE this probably does not currently dsupport deltaPINNs
class StrongFormResidualLoss(PhysicsLossFunction):
    weight: float

    def __init__(self, weight: Optional[float] = 1.0):
        self.weight = weight

    def __call__(self, params, domain):
        residual = vmap(self.load_step, in_axes=(None, None, 0))(
            params, domain, domain.times
        ).mean()
        return self.weight * residual, dict(residual=residual)

    def load_step(self, params, domain, t):
        # func = domain.physics.strong_form_residual
        func = params.physics.strong_form_residual
        field, xs = params.fields, domain.coords
        if isinstance(field, TrialFunction):
            # Nodes on smooth parts of the boundary do need to be included.
            # Without them the flux can change next to Neumann boundaries
            nodes = field.smooth_nodes
            field, nodal = field.split_nodal()
            xs = xs[nodes]
            if nodal.hessians is not None:
                nodal = jax.tree_util.tree_map(lambda a: a[nodes], nodal)
                residuals = vmap(
                    lambda x, n: func(field.at_node(x, n), x, t)
                )(xs, nodal)
                return jnp.square(residuals).mean()

        # TODO this will fail on delta PINNs currently
        residuals = vmap(func, in_axes=(None, 0, None))(field, xs, t)
        return jnp.square(residuals).mean()
