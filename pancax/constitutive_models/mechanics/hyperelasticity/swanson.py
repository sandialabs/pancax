from ..base import HyperelasticModel
from ...properties import Property
import equinox as eqx
import jax.numpy as jnp


class Swanson(HyperelasticModel):
    r"""
    Swanson model truncated to 4 parameters

    $$
    \psi(\mathbf{F}) = K\left(J\ln J - J + 1\right) + \
    \frac{3}{2}A_1\left(\frac{\bar{I}_1}{3} - 1\right)^{P_1} + \
    \frac{3}{2}C_1\left(\frac{\bar{I}_1}{3} - 1\right)^{R_1}
    $$
    """

    bulk_modulus: Property
    A1: Property
    P1: Property
    B1: Property
    Q1: Property
    C1: Property
    R1: Property
    # hack because Swanson is a stupid model
    cutoff_strain: float = eqx.field(static=True)

    def energy(self, grad_u, theta, state_old, dt):
        K = self.bulk_modulus
        A1, P1 = self.A1, self.P1
        B1, Q1 = self.B1, self.Q1
        C1, R1 = self.C1, self.R1
        tau_cutoff = (1.0 / 3.0) * (3.0 + self.cutoff_strain**2) - 1.0

        # kinematics
        J, log_J, I_1_bar, I_2_bar = self.distortional_invariants(grad_u)
        tau_1 = (1.0 / 3.0) * I_1_bar - 1.0
        tau_2 = (1.0 / 3.0) * I_2_bar - 1.0
        tau_tilde_1 = tau_1 + tau_cutoff
        tau_tilde_2 = tau_2 + tau_cutoff

        # powers of tau_tilde share its logarithm. Zero is treated apart since
        # it is a valid value (undeformed with no cutoff) but log(0) isn't
        is_zero_1, is_zero_2 = tau_tilde_1 == 0.0, tau_tilde_2 == 0.0
        log_tau_1 = jnp.log(jnp.where(is_zero_1, 1.0, tau_tilde_1))
        log_tau_2 = jnp.log(jnp.where(is_zero_2, 1.0, tau_tilde_2))

        def power_1(n):
            return jnp.where(is_zero_1, 0.0, jnp.exp(n * log_tau_1))

        def power_2(n):
            return jnp.where(is_zero_2, 0.0, jnp.exp(n * log_tau_2))

        # constitutive
        W_vol = K * (J * log_J - J + 1.0)
        W_dev_tau = (
            3.0
            / 2.0
            * (
                A1 / (P1 + 1.0) * power_1(P1 + 1.0)
                + B1 / (Q1 + 1.0) * power_2(Q1 + 1.0)
                + C1 / (R1 + 1.0) * power_1(R1 + 1.0)
            )
        )
        W_dev_cutoff = (
            3.0
            / 2.0
            * (
                A1 / (P1 + 1.0) * (tau_cutoff ** (P1 + 1.0))
                + B1 / (Q1 + 1.0) * (tau_cutoff ** (Q1 + 1.0))
                + C1 / (R1 + 1.0) * (tau_cutoff ** (R1 + 1.0))
            )
        )
        W_dev = W_dev_tau - W_dev_cutoff
        return W_vol + W_dev, state_old
