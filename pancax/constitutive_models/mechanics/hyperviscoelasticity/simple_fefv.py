from .base import Scalar, State, Tensor
from .base import HyperelasticModel, HyperViscoElastic
from .base import PronySeries, ShiftFactorModel
from jax import vmap
from ....math import small_matrix, tensor_math
import equinox as eqx
import jax
import jax.numpy as jnp


class SimpleFeFv(HyperViscoElastic):
    eq_model: HyperelasticModel
    prony_series: PronySeries = eqx.field(static=True)
    shift_factor_model: ShiftFactorModel = eqx.field(static=True)

    def dissipation(self, Dv, G, tau):
        eta = G * tau
        return eta * tensor_math.norm_of_deviator_squared(Dv)

    def energy(
        self,
        grad_u: Tensor, theta: Scalar, Z: State, dt: Scalar
    ) -> Scalar:
        # setup properties
        # a_T = self.shift_factor_model(grad_u, theta, Z, dt)
        a_T = 1.
        Gs = self.prony_series.moduli
        taus = a_T * self.prony_series.relaxation_times

        # extract states
        n_prony = self.num_prony_terms()
        Fvs_old = Z.reshape((n_prony, 3, 3))

        # new approach vmapinng over all branches
        psi_eq = self.equilibirum_branch(grad_u, theta)
        psi_neq, Fv_news = vmap(
            self.non_equilibrium_branch,
            in_axes=(None, 0, None, 0, 0, None)
        )(grad_u, Fvs_old, dt, Gs, taus, a_T)
        Z = Fv_news.ravel()
        return psi_eq + jnp.sum(psi_neq), Z

        # # kinematics
        # F = self.deformation_gradient(grad_u)
        # Fe_trials = vmap(lambda Fv_old: F @ jnp.linalg.inv(Fv_old))(Fvs_old)
        # Ce_trials = vmap(lambda Fe: Fe.T @ Fe)(Fe_trials)
        # Ee_trials = vmap(tensor_math.mtk_log_sqrt)(Ce_trials)

        # # update state
        # delta_Evs = vmap(self.state_increment, in_axes=(0, 0, 0, None))(
        #     Ee_trials, Gs, taus, dt
        # )
        # Ees = Ee_trials - delta_Evs
        # Dvs = delta_Evs / dt
        # Fvs_new = vmap(
        #     lambda Fv_old,
        # delta_Ev: jax.scipy.linalg.expm(delta_Ev) @ Fv_old,
        #     in_axes=(0, 0),
        # )(Fvs_old, delta_Evs)
        # Z = Fvs_new.ravel()

        # # constitutive calculation (energy and dissipation)
        # psi_eq, _ = self.equilibirum_branch(grad_u, theta)
        # psi_neq = jnp.sum(vmap(self.neq_strain_energy, in_axes=(0, 0))(
        #     Ees, Gs
        # ))
        # d = jnp.sum(vmap(self.dissipation, in_axes=(0, 0, 0))(Dvs, Gs, taus))
        # # psi_neq = 0.
        # # d = 0.
        # return psi_eq + psi_neq + d, Z
        # # return psi_eq + psi_neq, Z

    def equilibirum_branch(self, grad_u, theta):
        Z = jnp.zeros(0)
        dt = 0.
        return self.eq_model.energy(grad_u, theta, Z, dt)[0]

    def initial_state(self):
        # Fvs = vmap(lambda _: jnp.eye(3))(range(self.num_prony_terms()))
        Fvs = vmap(lambda _: jnp.eye(3))(jnp.arange(self.num_prony_terms()))
        return Fvs.ravel()

    def neq_strain_energy(self, Ee, G):
        return G * tensor_math.norm_of_deviator_squared(Ee)

    def non_equilibrium_branch(self, grad_u, Fv_old, dt, G, tau, a_T):
        tau = a_T * tau
        F = self.deformation_gradient(grad_u)
        Fe_trial = F @ small_matrix.inv(Fv_old)
        Ee_trial = tensor_math.mtk_log_sqrt(Fe_trial.T @ Fe_trial)
        delta_Ev = self.state_increment(Ee_trial, G, tau, dt)
        Ee = Ee_trial - delta_Ev
        Dv = delta_Ev / dt
        Fv_new = jax.scipy.linalg.expm(delta_Ev) @ Fv_old
        psi_neq = G * tensor_math.norm_of_deviator_squared(Ee)
        d = self.dissipation(Dv, G, tau)
        return psi_neq + d, Fv_new
        # return psi_neq, Fv_new

    @property
    def num_state_variables(self):
        return self.num_prony_terms() * 9

    # operates on a singel prony branch
    def state_increment(self, Ee_trial, G, tau, dt):
        Ee_trial_dev = tensor_math.dev(Ee_trial)
        integration_factor = 1.0 / (1.0 + dt / tau)
        return dt * integration_factor * Ee_trial_dev / tau
