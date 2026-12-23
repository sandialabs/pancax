from abc import abstractmethod
from .base import BaseEnergyFormPhysics, BaseStrongFormPhysics
from .base import element_pp, _output_names
from pancax.math import scalar_root_find, small_matrix
from pancax.math.tensor_math import tensor_2D_to_3D
import equinox as eqx
import jax
import jax.numpy as jnp


# different formulations e.g. plane strain/stress, axisymmetric etc.
class AbstractMechanicsFormulation(eqx.Module):
    n_dimensions: int = eqx.field(static=True)  # does this need to be static?

    @abstractmethod
    def modify_field_gradient(
        self, constitutive_model, grad_u, theta, state_old, dt
    ):
        pass


class PlaneStrain(AbstractMechanicsFormulation):
    n_dimensions: int = 2

    def extract_stress(self, P):
        return P[0:2, 0:2]

    def modify_field_gradient(
        self, constitutive_model, grad_u, theta, state_old, dt
    ):
        return tensor_2D_to_3D(grad_u)


class PlaneStress(AbstractMechanicsFormulation):
    n_dimensions: int
    settings: scalar_root_find.Settings

    def __init__(self):
        self.n_dimensions = 2
        self.settings = scalar_root_find.get_settings()

    def displacement_gradient(self, grad_u_33, grad_u):
        grad_u = jnp.array([
            [grad_u[0, 0], grad_u[0, 1], 0.],
            [grad_u[1, 0], grad_u[1, 1], 0.],
            [0., 0., grad_u_33]
        ])
        return grad_u

    def extract_stress(self, P):
        return P[0:2, 0:2]

    def modify_field_gradient(
        self, constitutive_model, grad_u, theta, state_old, dt
    ):
        # With no out of plane shear, sigma_33 = P_33 * F_33 / J. So sigma_33
        # vanishes when P_33 = d(energy) / d(F_33) does, which takes a single
        # directional derivative rather than the whole stress tensor
        def energy(grad_u_33):
            return constitutive_model.energy(
                self.displacement_gradient(grad_u_33, grad_u),
                theta, state_old, dt
            )[0]

        def pk1_stress_33(grad_u_33):
            return jax.jvp(
                energy, (grad_u_33,), (jnp.ones_like(grad_u_33),)
            )[1]

        # start from the incompressible solution, clipped to the bracket below
        root_guess = 1. / small_matrix.det(jnp.eye(2) + grad_u) - 1.
        # TODO make below an option
        root_bracket = jnp.array([-0.99, 10.])

        root, _ = scalar_root_find.find_root(
            pk1_stress_33, root_guess, root_bracket, self.settings
        )
        grad_u = self.displacement_gradient(root, grad_u)
        return grad_u


class ThreeDimensional(AbstractMechanicsFormulation):
    n_dimensions: int = 3

    def extract_stress(self, P):
        return P

    def modify_field_gradient(
        self, constitutive_model, grad_u, theta, state_old, dt
    ):
        return grad_u


def _pk1_stress(constitutive_model, formulation, grad_u):
    """
    In plane components of the first Piola-Kirchhoff stress, only for models
    without state variables

    :param grad_u: displacement gradient, of the dimension of the problem
    """
    if constitutive_model.num_state_variables > 0:
        raise NotImplementedError(
            "Strong forms are not supported for path dependent models"
        )
    theta, dt = 60., 0.
    state = constitutive_model.initial_state()
    grad_u = formulation.modify_field_gradient(
        constitutive_model, grad_u, theta, state, dt
    )
    stress = jax.grad(
        lambda h: constitutive_model.energy(h, theta, state, dt)[0]
    )(grad_u)
    return formulation.extract_stress(stress)


class SolidMechanics(BaseEnergyFormPhysics, BaseStrongFormPhysics):
    field_value_names: tuple[str, ...]
    constitutive_model: any
    formulation: AbstractMechanicsFormulation

    def __init__(self, constitutive_model, formulation) -> None:
        # TODO clean this up below
        field_value_names = ("displ_x", "displ_y")
        super().__init__(field_value_names)
        if formulation.n_dimensions > 2:
            field_value_names = field_value_names + ("displ_z",)

        self.field_value_names = field_value_names
        self.constitutive_model = constitutive_model
        self.formulation = formulation

    def energy(self, params, x, t, u, grad_u, state_old, dt, *args):
        theta = 60.
        grad_u = self.formulation.modify_field_gradient(
            self.constitutive_model, grad_u, theta, state_old, dt
        )
        return self.constitutive_model.energy(
            grad_u, theta, state_old, dt, *args
        )

    @property
    def neumann_is_normal_derivative(self):
        # these are tractions
        return False

    @property
    def num_state_variables(self):
        return self.constitutive_model.num_state_variables

    def pk1_stress(self, grad_u):
        return _pk1_stress(self.constitutive_model, self.formulation, grad_u)

    def strong_form_neumann_bc(self, params, x, t, n, *args):
        """
        Traction, as a force per undeformed area
        """
        return self.pk1_stress(self.field_gradients(params, x, t, *args)) @ n

    def strong_form_residual(self, params, x, t, *args):
        """
        Negative divergence of the first Piola-Kirchhoff stress
        """
        def gradients(x):
            grad_u = self.field_gradients(params, x, t, *args)
            return grad_u, grad_u

        # The last axis is the direction of the second derivative. The stress
        # is differentiated separately, since it has more directions
        hess_u, grad_u = jax.jacfwd(gradients, has_aux=True)(x)

        def stress_derivative(j, dgrad_u):
            return jax.jvp(
                self.pk1_stress, (grad_u,), (dgrad_u,)
            )[1][:, j]

        return -jnp.sum(jax.vmap(stress_derivative, in_axes=(0, 2))(
            jnp.arange(x.shape[0]), hess_u
        ), axis=0)

    def update_var_name_to_method(self):
        new_pytree = super().update_var_name_to_method()

        var_name_to_method = new_pytree.var_name_to_method

        @eqx.filter_jit
        def _internal_force(p, d, t, u, s, dt, *args):
            return self.potential_energy_and_internal_force(
                p, d, t, u, s, dt, *args
            )[1]
        names = ("internal_force_x", "internal_force_y")
        if self.formulation.n_dimensions > 2:
            # names = (names, "internal_force_z")
            names = names + ("internal_force_z",)
        var_name_to_method["internal_force"] = {
            "method": _internal_force,
            "names": names
        }
        var_name_to_method["deformation_gradient"] = {
            "method": element_pp(
                self.constitutive_model.deformation_gradient,
                self,
                is_kinematic_method=True
            ),
            "names": _output_names("F", "full_tensor")
        }
        var_name_to_method["I1_bar"] = {
            "method": element_pp(
                self.constitutive_model.I1_bar,
                self,
                is_kinematic_method=True
            ),
            "names": _output_names("I1_bar", "scalar")
        }
        var_name_to_method["pk1_stress"] = {
            "method": element_pp(
                self.constitutive_model.pk1_stress,
                self,
                is_constitutive_method=True
            ),
            "names": _output_names("P", "full_tensor")
        }
        # special case handled just so parser doesn't break
        var_name_to_method["state_variables"] = {
            "method": element_pp(
                lambda x: x,
                self,
                is_state_method=True
            ),
            "names": tuple([
                f"state_variable_{n + 1}"
                for n in range(self.num_state_variables)
            ])
        }

        return new_pytree


class MixedSolidMechanics(BaseStrongFormPhysics):
    r"""
    Strong form where the first Piola-Kirchhoff stress is also an output of
    the network. The residuals are

    .. math::
      -L_i\frac{\partial P_{ij}}{\partial X_j} = 0, \quad
      \mathbf{P} - \mathbf{P}\left(\nabla\mathbf{u}\right) = 0

    These only have first derivatives, and tractions only depend on values.
    This trains far better than the strong form of ``SolidMechanics``, which
    has second derivatives of the displacement, when stresses are not smooth.

    The components of a ``DirichletBC`` are those of ``field_value_names``, and
    the components of a ``NeumannBC`` are those of the traction. The latter
    need a ``NeumannBCLoss``.

    :param length_scale: L above, which should be close to the size of the
        body. Forces do not balance over long distances if it is too small.
        Either one value, or one for each direction i that forces balance in.
        All derivatives in one direction of force have the same scale, since
        their sum would not be zero otherwise.
    :param shear_scale: factor for the part of the second residual without its
        mean diagonal
    :param pressure_scale: factor for the mean diagonal of the second residual.
        The same error in strain gives a much larger error in pressure than in
        shear stress if the bulk modulus is much larger than the shear modulus.
        The ratio of these factors can make up for this, e.g. 3 and 0.3 for a
        ratio of moduli of 10.
    """
    constitutive_model: any
    formulation: AbstractMechanicsFormulation
    # not an array, since those are trained
    length_scale: tuple[float, ...]
    shear_scale: float
    pressure_scale: float

    def __init__(
        self, constitutive_model, formulation,
        length_scale=1., shear_scale=1., pressure_scale=1.
    ):
        axes = "xyz"[:formulation.n_dimensions]
        super().__init__(
            tuple(f"displ_{i}" for i in axes)
            + tuple(f"P_{i}{j}" for i in axes for j in axes)
        )
        self.constitutive_model = constitutive_model
        self.formulation = formulation
        if jnp.ndim(length_scale) == 0:
            length_scale = (length_scale,) * formulation.n_dimensions
        if len(length_scale) != formulation.n_dimensions:
            raise ValueError(
                f"Expected {formulation.n_dimensions} length scales, but got "
                f"{len(length_scale)}"
            )
        self.length_scale = tuple(float(scale) for scale in length_scale)
        self.shear_scale = float(shear_scale)
        self.pressure_scale = float(pressure_scale)

    @property
    def neumann_is_normal_derivative(self):
        return False

    @property
    def n_fluxes(self):
        return self.formulation.n_dimensions

    def pk1_stress(self, grad_u):
        return _pk1_stress(self.constitutive_model, self.formulation, grad_u)

    def strong_form_neumann_bc(self, params, x, t, n, *args):
        nd = self.formulation.n_dimensions
        values = self.field_values(params, x, t, *args)
        return values[nd:].reshape((nd, nd)) @ n

    def strong_form_residual(self, params, x, t, *args):
        nd = self.formulation.n_dimensions

        def values(x):
            z = self.field_values(params, x, t, *args)
            return z, z

        gradients, z = jax.jacfwd(values, has_aux=True)(x)
        stress = z[nd:].reshape((nd, nd))
        divergence = jnp.trace(
            gradients[nd:].reshape((nd, nd, nd)), axis1=1, axis2=2
        )
        error = stress - self.pk1_stress(gradients[:nd])
        pressure_error = jnp.trace(error) / nd * jnp.eye(nd)
        error = self.shear_scale * (error - pressure_error) \
            + self.pressure_scale * pressure_error
        return jnp.hstack((
            -jnp.array(self.length_scale) * divergence, error.ravel()
        ))
