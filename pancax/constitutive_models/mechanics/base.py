from abc import abstractmethod
from ..base import ConstitutiveModel, Scalar, Tensor
from ...math import small_matrix, tensor_math
from typing import Tuple
import jax
import jax.numpy as jnp


class MechanicsModel(ConstitutiveModel):
    def cauchy_stress(
        self,
        grad_u: Tensor, theta, state_old, dt, *args
    ) -> Tensor:
        F = self.deformation_gradient(grad_u)
        J = self.jacobian(grad_u)
        P, state_new = self.pk1_stress(grad_u, theta, state_old, dt, *args)
        return (1.0 / J) * P @ F.T, state_new

    def deformation_gradient(self, grad_u: Tensor) -> Tensor:
        F = grad_u + jnp.eye(3)
        return F

    @abstractmethod
    def energy(self, grad_u: Tensor, theta, state_old, dt, *args) -> Scalar:
        """
        This method returns the algorithmic strain energy density.
        """
        pass

    def invariants(self, grad_u: Tensor) -> Tuple[Scalar, Scalar, Scalar]:
        I1 = self.I1(grad_u)
        I2 = self.I2(grad_u)
        I3 = self.I3(grad_u)
        return jnp.array([I1, I2, I3])

    def distortional_invariants(
        self, grad_u: Tensor
    ) -> Tuple[Scalar, Scalar, Scalar, Scalar]:
        """
        Returns ``J, log(J), I1_bar, I2_bar``

        Prefer this over separate calls to ``jacobian``, ``I1_bar``, etc. in
        an energy. The compiler can merge repeated calls in the energy itself
        but not in its derivatives. Any outputs that aren't used are free.
        """
        F = self.deformation_gradient(grad_u)
        J = self.jacobian(grad_u)
        log_J = jnp.log(J)
        I1_bar = jnp.exp(-2.0 / 3.0 * log_J) * jnp.sum(F * F)
        I2_bar = jnp.exp(-4.0 / 3.0 * log_J) * self.I2(grad_u)
        return J, log_J, I1_bar, I2_bar

    def I1(self, grad_u: Tensor) -> Scalar:
        r"""
        Calculates the first invariant

        - **grad_u**: the displacement gradient

        $$
        I_1 = tr\left(\mathbf{F}^T\mathbf{F}\right)
        $$
        """
        F = self.deformation_gradient(grad_u)
        I1 = jnp.sum(F * F)
        return I1

    def I1_bar(self, grad_u: Tensor) -> Scalar:
        r"""
        Calculates the first distortional invariant

        - **grad_u**: the displacement gradient

        $$
        \bar{I}_1 = J^{-2/3}tr\left(\mathbf{F}^T\mathbf{F}\right)
        $$
        """
        return self.distortional_invariants(grad_u)[2]

    def I2(self, grad_u: Tensor) -> Scalar:
        F = self.deformation_gradient(grad_u)
        C = small_matrix.matmul(F.T, F)
        I1 = jnp.trace(C)
        # tr(C C) = C : C since C is symmetric
        return 0.5 * (I1**2 - jnp.sum(C * C))

    def I2_bar(self, grad_u: Tensor) -> Scalar:
        return self.distortional_invariants(grad_u)[3]

    def I3(self, grad_u: Tensor) -> Scalar:
        J = self.jacobian(grad_u)
        return J * J

    def jacobian(self, grad_u: Tensor) -> Scalar:
        r"""
        This simply calculate the jacobian but with guard rails
        to return nonsensical numbers if a non-positive jacobian
        is encountered during training.

        - **grad_u**: the displacement gradient

        $$
        J = det(\mathbf{F})
        $$
        """
        F = self.deformation_gradient(grad_u)
        J = small_matrix.det(F)
        # J = jax.lax.cond(J <= 0.0, lambda _: 1.0e3, lambda x: x, J)

        # if J <= 0.0:
        #     J = 1.0e3

        return J

    def log_strain(self, grad_u: Tensor) -> Tensor:
        F = self.deformation_gradient(grad_u)
        C = small_matrix.matmul(F.T, F)
        return tensor_math.mtk_log_sqrt(C)

    def pk1_stress(
        self,
        grad_u: Tensor, theta, state_old, dt, *args
    ) -> Tensor:
        return jax.jacfwd(self.energy, argnums=0)(
            grad_u, theta, state_old, dt, *args
        )


class HyperelasticModel(MechanicsModel):
    def initial_state(self):
        return jnp.zeros(0)

    @property
    def num_state_variables(self):
        return 0
