from .base_loss_function import PhysicsLossFunction
from jax import vmap
from pancax.networks.trial_function import TrialFunction
from typing import Optional
import jax
import jax.numpy as jnp


# NOTE this probably does not currently dsupport deltaPINNs
class StrongFormResidualLoss(PhysicsLossFunction):
    """
    Mean squared residual of a strong form at the nodes

    :param weight: weight for this loss function
    :param area_weighted: whether to weight each node by the volume (or area)
        it represents, so this is the mean over the domain and not the nodes.
        Use this for meshes with local refinement. Otherwise solutions can have
        large errors where the mesh is coarse, since few nodes are there.
    """
    weight: float
    area_weighted: bool

    def __init__(
        self,
        weight: Optional[float] = 1.0,
        area_weighted: Optional[bool] = False
    ):
        self.weight = weight
        self.area_weighted = area_weighted

    def __call__(self, params, domain):
        residual = vmap(self.load_step, in_axes=(None, None, 0))(
            params, domain, domain.times
        ).mean()
        return self.weight * residual, dict(residual=residual)

    def load_step(self, params, domain, t):
        # func = domain.physics.strong_form_residual
        func = params.physics.strong_form_residual
        field, xs = params.fields, domain.coords
        # a problem has a domain
        volumes = getattr(domain, "domain", domain).nodal_volumes \
            if self.area_weighted else None
        if isinstance(field, TrialFunction):
            # Nodes on smooth parts of the boundary do need to be included.
            # Without them the flux can change next to Neumann boundaries
            nodes = field.smooth_nodes
            field, nodal = field.split_nodal()
            xs = xs[nodes]
            volumes = volumes[nodes] if self.area_weighted else None
            if nodal.hessians is not None:
                nodal = jax.tree_util.tree_map(lambda a: a[nodes], nodal)
                residuals = vmap(
                    lambda x, n: func(field.at_node(x, n), x, t)
                )(xs, nodal)
                return self.mean_square(residuals, volumes)

        # TODO this will fail on delta PINNs currently
        residuals = vmap(func, in_axes=(None, 0, None))(field, xs, t)
        return self.mean_square(residuals, volumes)

    def mean_square(self, residuals, volumes):
        squares = jnp.square(residuals)
        if volumes is None:
            return squares.mean()
        squares = jnp.mean(squares.reshape((len(volumes), -1)), axis=1)
        return jnp.sum(volumes * squares) / jnp.sum(volumes)
