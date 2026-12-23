from abc import abstractmethod
from jax import hessian, jacfwd, value_and_grad, vmap
from jax.experimental import jet
from pancax.fem import assemble_sparse_stiffness_matrix
from pancax.math import small_matrix
from typing import Callable, Dict, Optional
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as onp


def _safe_norm(x):
    """
    Norm with a gradient of zero, not nan, for x = 0. E.g. the residual of an
    undeformed body.
    """
    square = jnp.sum(x * x)
    is_zero = square == 0.0
    return jnp.where(
        is_zero, 0.0, jnp.sqrt(jnp.where(is_zero, 1.0, square))
    )


def _output_names(var_name: str, var_type: str):
    if var_type == "full_tensor":
        return (
            f"{var_name}_xx", f"{var_name}_xy", f"{var_name}_xz",
            f"{var_name}_yx", f"{var_name}_yy", f"{var_name}_yz",
            f"{var_name}_zx", f"{var_name}_zy", f"{var_name}_zz",
        )
    elif var_type == "scalar":
        return (var_name,)
    else:
        raise ValueError(f"Unsupported variable type {var_type}")


def element_pp(
    func,
    physics,
    is_constitutive_method=False,
    is_kinematic_method=False,
    is_state_method=False,
    jit=True
):
    def constitutive_method(
        func, params, domain, t, us, theta, state_old, dt, *args
    ):
        coords, conns, fspace = domain.coords, domain.conns, domain.fspace
        us = us[conns, :]
        xs = coords[conns, :]

        def _vmap_func(x, u):
            vs = fspace.shape_function_values(x)
            grad_vs = fspace.shape_function_gradients(x)
            JxWs = fspace.JxWs(x)
            xs = vmap(lambda y: jnp.dot(y, x))(vs)
            us = vmap(lambda y: jnp.dot(y, u))(vs)
            grad_us = vmap(lambda y: (y.T @ u).T)(grad_vs)
            return xs, us, grad_us, JxWs

        xs, us, grad_us, JxWs = vmap(_vmap_func, in_axes=(0, 0))(xs, us)
        # in_axes_1 = (None, 0, None, 0, 0, 0, None) + len(args) * (None,)
        # in_axes_2 = (None, 0, None, 0, 0, 0, None) + len(args) * (None,)

        # outs, _ = vmap(
        #     vmap(func, in_axes=in_axes_2), in_axes=in_axes_1)(
        #         params, xs, t, us, grad_us, state_old, dt
        # )
        if hasattr(physics, "constitutive_model"):
            constitutive_model = physics.constitutive_model
        else:
            constitutive_model = None

        grad_us = vmap(vmap(
            physics.formulation.modify_field_gradient,
            in_axes=(None, 0, None, 0, None)),
            in_axes=(None, 0, None, 0, None)
        )(
            constitutive_model, grad_us, theta, state_old, dt
        )
        theta = 60.
        vals, _ = vmap(
            vmap(func, in_axes=(0, None, 0, None)), in_axes=(0, None, 0, None)
        )(grad_us, theta, state_old, dt)
        return vals

    def kinematic_method(
        func, params, domain, t, us, theta, state_old, dt, *args
    ):
        coords, conns, fspace = domain.coords, domain.conns, domain.fspace
        us = us[conns, :]
        xs = coords[conns, :]

        def _vmap_func(x, u):
            vs = fspace.shape_function_values(x)
            grad_vs = fspace.shape_function_gradients(x)
            JxWs = fspace.JxWs(x)
            xs = vmap(lambda y: jnp.dot(y, x))(vs)
            us = vmap(lambda y: jnp.dot(y, u))(vs)
            grad_us = vmap(lambda y: (y.T @ u).T)(grad_vs)
            return xs, us, grad_us, JxWs

        xs, us, grad_us, JxWs = vmap(_vmap_func, in_axes=(0, 0))(xs, us)

        if hasattr(physics, "constitutive_model"):
            constitutive_model = physics.constitutive_model
        else:
            constitutive_model = None

        grad_us = vmap(vmap(
            physics.formulation.modify_field_gradient,
            in_axes=(None, 0, None, 0, None)),
            in_axes=(None, 0, None, 0, None)
        )(
            constitutive_model, grad_us, theta, state_old, dt
        )

        vals = vmap(vmap(func))(grad_us)
        return vals

    def state_method(func, params, domain, t, us, theta, state_old, dt, *args):
        coords, conns, fspace = domain.coords, domain.conns, domain.fspace
        us = us[conns, :]
        xs = coords[conns, :]

        def _vmap_func(x, u):
            vs = fspace.shape_function_values(x)
            grad_vs = fspace.shape_function_gradients(x)
            JxWs = fspace.JxWs(x)
            xs = vmap(lambda y: jnp.dot(y, x))(vs)
            us = vmap(lambda y: jnp.dot(y, u))(vs)
            grad_us = vmap(lambda y: (y.T @ u).T)(grad_vs)
            return xs, us, grad_us, JxWs

        xs, us, grad_us, JxWs = vmap(_vmap_func, in_axes=(0, 0))(xs, us)
        in_axes_1 = (None, 0, None, 0, 0, 0, None) + len(args) * (None,)
        in_axes_2 = (None, 0, None, 0, 0, 0, None) + len(args) * (None,)

        _, state_news = vmap(
            vmap(func, in_axes=in_axes_2), in_axes=in_axes_1)(
                params, xs, t, us, grad_us, state_old, dt
        )
        return state_news

    if is_constitutive_method:
        def new_func(p, d, t, u, theta, s, dt, *args):
            return constitutive_method(
                # physics.constitutive_model.deformation_gradient,
                func,
                p, d, t, u, theta, s, dt, *args
            )
    elif is_kinematic_method:
        def new_func(p, d, t, u, theta, s, dt, *args):
            return kinematic_method(
                # physics.constitutive_model.deformation_gradient,
                func,
                p, d, t, u, theta, s, dt, *args
            )
    elif is_state_method:
        def new_func(p, d, t, u, theta, s, dt, *args):
            return state_method(
                physics.energy,
                p, d, t, u, theta, s, dt, *args
            )
    else:
        assert False, 'Only kinematic methods are currently supported'

    if jit:
        new_func = eqx.filter_jit(new_func)

    return new_func


# TODO clean this up
def nodal_pp(
    func,
    # has_props=False,
    physics,
    is_kinematic_method=False,
    jit=True
):
    """
    :param func: Function to use for a nodal property output variable
    :param has_props: Whether or not this function need properties
    :param jit: Whether or not to jit this function
    """
    if is_kinematic_method:
        def new_func(p, d, t):
            return vmap(func, in_axes=(None, 0, None))(p.fields, d.coords, t)
    else:
        def new_func(p, d, t, u, s, dt, *args):
            return func(p, d, t, u, s, dt, *args)

    if jit:
        return eqx.filter_jit(new_func)
    else:
        return new_func


def standard_pp(physics):
    d = {
        "field_values": {
            "method": nodal_pp(
                physics.field_values, physics,
                is_kinematic_method=True
            ),
            "names": physics.field_value_names,
        }
    }
    return d


class BasePhysics(eqx.Module):
    field_value_names: tuple[str, ...]
    var_name_to_method: Dict[str, Callable]
    is_delta_pinn: bool

    def __init__(
        self,
        field_value_names: tuple[str, ...]
    ) -> None:
        self.field_value_names = field_value_names
        self.var_name_to_method = {}
        self.is_delta_pinn = False

    # TODO need to modify for delta pinn
    def field_values(self, field, x, t, *args):
        return field(x, t)

    def field_gradients(self, field, x, t, *args):
        return jacfwd(self.field_values, argnums=1)(field, x, t, *args)

    def field_hessians(self, field, x, t, *args):
        return hessian(self.field_values, argnums=1)(field, x, t, *args)

    def field_laplacians(self, field, x, t, *args):
        def func(x):
            return self.field_values(field, x, t, *args)

        # Only the diagonal of the hessian is needed. Taylor mode gets each
        # entry in one pass, without nesting derivatives
        def taylor(v):
            _, (_, ddu) = jet.jet(func, (x,), ((v, jnp.zeros_like(v)),))
            return ddu

        def nested(v):
            return jax.jvp(
                lambda x: jax.jvp(func, (x,), (v,))[1], (x,), (v,)
            )[1]

        vs = jnp.eye(x.shape[0], dtype=x.dtype)
        try:
            ddus = vmap(taylor)(vs)
        except Exception:
            # Some operations have no rule for Taylor mode, which is raised as
            # various types. Errors in the field itself are raised again below
            ddus = vmap(nested)(vs)
        return jnp.sum(ddus, axis=0)

    def field_time_derivatives(self, field, x, t, *args):
        return jacfwd(self.field_values, argnums=2)(field, x, t, *args)

    def field_second_time_derivatives(self, field, x, t, *args):
        return jacfwd(self.field_time_derivatives, argnums=2)(
            field, x, t, *args
        )

    @property
    def num_state_variables(self):
        return 0

    def update_var_name_to_method(self):
        var_name_to_method = standard_pp(self)
        new_pytree = eqx.tree_at(
            lambda x: x.var_name_to_method, self, var_name_to_method
        )
        return new_pytree

    # some helpful vmaps
    def vmap_field_values(self, field, xs, t, *args):
        in_axes = (None, 0, None) + len(args) * (None,)
        return vmap(self.field_values, in_axes=in_axes)(field, xs, t, *args)

    def vmap_field_values_in_time(
        self, field, xs, ts, *args,
        chunk_size: Optional[int] = None, nodal_args=None
    ):
        """
        Field values at every point in ``xs`` for every time in ``ts``.

        Equivalent to a ``vmap`` of ``vmap_field_values`` over time, but
        faster to differentiate with respect to the network. The gradient of
        a weight matrix is a product with small outer dimensions, contracted
        over all points and times, which BLAS libraries parallelize poorly.
        Giving each chunk of points its own copy of the weights turns this
        into a batch of short products that are summed at the end.

        :param chunk_size: number of evaluations per copy of the weights. By
            default this is small, which is fastest, unless there are so many
            evaluations that the copies would take a lot of memory
        :param nodal_args: extra argument for ``field``, with a leading axis of
            length ``len(xs)``
        :return: array of shape ``(len(ts), len(xs), n_dofs)``
        """
        nt, nx = len(ts), len(xs)
        n = nt * nx
        if chunk_size is None:
            chunk_size = 64 if n <= 2 ** 17 else 512
        chunk_size = min(chunk_size, n)
        n_chunks = -(-n // chunk_size)

        # indices of each evaluation, with the last chunk padded by repeats
        ids = jnp.minimum(jnp.arange(n_chunks * chunk_size), n - 1)
        ids = ids.reshape((n_chunks, chunk_size))
        weights, static = eqx.partition(field, eqx.is_inexact_array)
        weights = jax.tree_util.tree_map(
            lambda w: jnp.broadcast_to(w, (n_chunks,) + w.shape), weights
        )

        def chunk_values(weights, ids):
            field = eqx.combine(weights, static)
            xs_ids, ts_ids = xs[ids % nx], ts[ids // nx]
            if nodal_args is None:
                return vmap(
                    lambda x, t: self.field_values(field, x, t, *args)
                )(xs_ids, ts_ids)

            return vmap(
                lambda x, t, nodal: self.field_values(
                    lambda x, t: field(x, t, nodal), x, t, *args
                )
            )(xs_ids, ts_ids, jax.tree_util.tree_map(
                lambda a: a[ids % nx], nodal_args
            ))

        us = vmap(chunk_values)(weights, ids)
        us = us.reshape((n_chunks * chunk_size,) + us.shape[2:])
        return us[:n].reshape((nt, nx) + us.shape[1:])

    def vmap_field_gradients(self, field, xs, t, *args):
        in_axes = (None, 0, None) + len(args) * (None,)
        return vmap(self.field_gradients, in_axes=in_axes)(field, xs, t, *args)

    @property
    def n_dofs(self):
        return len(self.field_value_names)


class BaseVariationalFormPhysics(BasePhysics):
    field_value_names: tuple[str, ...]

    def element_residual(self, params, x, t, u, fspace, *args):
        vs = fspace.shape_function_values(x)
        grad_vs = fspace.shape_function_gradients(x)
        JxWs = fspace.JxWs(x)
        xs = vmap(lambda y: jnp.dot(y, x))(vs)
        us = vmap(lambda y: jnp.dot(y, u))(vs)
        grad_us = vmap(lambda y: (y.T @ u).T)(grad_vs)
        in_axes = (None, 0, None, 0, 0, 0, 0) + len(args) * (None,)
        pis = vmap(self.residual, in_axes=in_axes)(
            params, xs, t, us, vs, grad_us, grad_vs, *args
        )
        return jnp.dot(JxWs, pis)

    @abstractmethod
    def residual(self, params, x, t, u, v, grad_u, grad_v, *args):
        pass

    def vmap_element_residual(self, params, domain, t, us, *args):
        conns, fspace = domain.conns, domain.fspace
        us = us[domain.conns, :]
        xs = domain.coords[domain.conns, :]

        in_axes = (None, 0, None, 0, None, 0) + len(args) * (None,)
        rs = vmap(self.element_residual, in_axes=in_axes)(
            params, xs, t, us, fspace, conns, *args
        )
        return rs


class BaseEnergyFormPhysics(BasePhysics):
    field_value_names: tuple[str, ...]

    # general stuff for element integrals
    def element_integral(self, func):
        def integral(params, fspace, xs, t, us, state_old, dt, *args):
            xs, us, grad_us, JxWs = self.element_interpolants(fspace, xs, us)

            in_axes = (None, 0, None, 0, 0, 0, None) + len(args) * (None,)
            fs, state_new = vmap(func, in_axes=in_axes)(
                params, xs, t, us, grad_us, state_old, dt, *args
            )
            results = jnp.sum(JxWs * fs, axis=0)
            return results, state_new
        return integral

    # def element_interpolants(self, fspace, xs, us):
    def element_interpolants(self, fspace, x, u):
        """
        Returns everything necessary for calculations at the element level

        return (ne, nq, ...) shaped arrays

        TODO type me/re-document me
        """
        # def _vmap_func(x, u):
        vs = fspace.shape_function_values(x)
        grad_vs = fspace.shape_function_gradients(x)
        JxWs = fspace.JxWs(x)
        xs = small_matrix.sum_over_nodes(vs, x)
        us = small_matrix.sum_over_nodes(vs, u)
        grad_us = small_matrix.sum_over_nodes(grad_vs, u).swapaxes(1, 2)
        return xs, us, grad_us, JxWs

        # xs, us, grad_us, JxWs = vmap(_vmap_func, in_axes=(0, 0))(xs, us)
        # return xs, us, grad_us, JxWs

    @abstractmethod
    def energy(self, params, x, t, u, grad_u, *args):
        pass

    # TODO currently only valid for one block
    def potential_energy_on_block(
        self, params, x, t, us, fspace, conns, state_old, dt, *args
    ):
        us = us[conns, :]
        xs = x[conns, :]

        integral = self.element_integral(self.energy)
        pis, state_new = self.vmap_element_integral(
            integral,
            params, fspace, xs, t, us, state_old, dt, *args
        )
        return jnp.sum(pis), state_new

    # TODO only works on a single block
    def potential_energy(self, params, domain, t, us, state_old, dt, *args):
        pi, state_new = self.potential_energy_on_block(
            params, domain.coords, t,
            us, domain.fspace, domain.conns, state_old, dt, *args
        )
        return pi, state_new

    def potential_energy_and_internal_force(
        self, params, domain, t, us, state_old, dt, *args
    ):
        return value_and_grad(self.potential_energy, argnums=3, has_aux=True)(
            params, domain, t, us, state_old, dt, *args
        )

    def potential_energy_and_total_force(
        self, params, domain, t, us, state_old, dt, *args, boundary_work=None
    ):
        """
        Same as ``potential_energy_and_internal_force``, but less the work and
        forces of external loads

        :param boundary_work: function of ``us``, e.g. from
            ``ForwardProblem.boundary_work``
        """
        (pi, state_new), f = self.potential_energy_and_internal_force(
            params, domain, t, us, state_old, dt, *args
        )
        if boundary_work is not None:
            work, f_ext = value_and_grad(boundary_work)(us)
            pi, f = pi - work, f - f_ext
        return (pi, state_new), f

    def potential_energy_and_residual(
        self, params, domain, t, us, state_old, dt, *args, boundary_work=None
    ):
        (pi, state_new), f = self.potential_energy_and_total_force(
            params, domain, t, us, state_old, dt, *args,
            boundary_work=boundary_work
        )
        return (pi, state_new), _safe_norm(
            f.ravel()[domain.dof_manager.unknownIndices]
        )

    def potential_energy_residual_and_reaction_force(
        self, params, domain, t, us, state_old, dt, *args, boundary_work=None
    ):
        global_data = args[0]
        other_args = args[1:]
        pi, f = self.potential_energy_and_total_force(
            params, domain, t, us, state_old, dt, *other_args,
            boundary_work=boundary_work
        )
        R = _safe_norm(f.ravel()[domain.dof_manager.unknownIndices])
        reaction = jnp.sum(
            f[global_data.reaction_nodes, global_data.reaction_dof]
        )
        return pi, R, reaction

    def mass_matrix(self, params, domain, t, us, state_old, dt, *args):
        dof_manager = args[0]
        us = us[domain.conns, :]
        xs = domain.coords[domain.conns, :]

        integral = self.element_integral(self.kinetic_energy)
        ddintegral = jax.hessian(integral, argnums=4, has_aux=True)
        fs, _ = self.vmap_element_integral(
            ddintegral,
            params, domain.fspace, xs, t, us, state_old, dt, *args
        )
        return assemble_sparse_stiffness_matrix(
            onp.asarray(fs), onp.asarray(domain.conns), dof_manager
        )

    def stiffness_matrix(self, params, domain, t, us, state_old, dt, *args):
        dof_manager = args[0]
        us = us[domain.conns, :]
        xs = domain.coords[domain.conns, :]

        integral = self.element_integral(self.energy)
        ddintegral = jax.hessian(integral, argnums=4, has_aux=True)

        fs, _ = self.vmap_element_integral(
            ddintegral,
            params, domain.fspace, xs, t, us, state_old, dt, *args
        )
        return assemble_sparse_stiffness_matrix(
            onp.asarray(fs), onp.asarray(domain.conns), dof_manager
        )

    def vmap_element_integral(
        self,
        func,
        params, fspace, xs, t, us, state_old, dt, *args
    ):
        in_axes = (None, None, 0, None, 0, 0, None) + len(args) * (None,)
        fs, state_new = vmap(func, in_axes=in_axes)(
            params, fspace, xs, t, us, state_old, dt, *args
        )
        return fs, state_new


class BaseStrongFormPhysics(BasePhysics):
    field_value_names: tuple[int, ...]

    @property
    def n_fluxes(self):
        """
        Number of components that a ``NeumannBC`` can have
        """
        return self.n_dofs

    @property
    def neumann_is_normal_derivative(self):
        """
        Whether functions in a ``NeumannBC`` are du/dn. If so trial functions
        satisfy them by construction. Otherwise use ``NeumannBCLoss``.
        """
        return True

    def strong_form_neumann_bc(self, params, x, t, n, *args):
        """
        Flux of each field that functions in a ``NeumannBC`` are equal to

        :param n: outward normal
        """
        assert (
            False
        ), "Can't call this on the base method. Need to implement for physics."

    @abstractmethod
    def strong_form_residual(self, params, x, t, *args):
        pass
