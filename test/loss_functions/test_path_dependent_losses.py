import pytest


# non-uniform on purpose
TIMES = [0.0, 0.1, 0.4, 1.0, 3.0]


@pytest.mark.parametrize("use_fori_loop", [False, True])
def test_time_step_sizes(use_fori_loop):
    """
    Each step must use its own dt. The load steps here just return dt * t.
    """
    from pancax.loss_functions import EnergyAndResidualLoss, EnergyLoss
    from pancax.loss_functions import EnergyResidualAndReactionLoss
    from types import SimpleNamespace
    import jax.numpy as jnp

    times = jnp.array(TIMES)
    problem = SimpleNamespace(
        times=times,
        global_data=SimpleNamespace(outputs=jnp.zeros(len(times)))
    )

    def make(base, wrap):
        class Loss(base):
            def field_values(self, params, problem, times):
                return jnp.zeros((len(times), 1, 1))

            def state_variable_init(self, problem):
                return jnp.zeros(1)

            def load_step(self, params, problem, t, us, dt, state, *args):
                return wrap(dt * t, state)

        return Loss(is_path_dependent=True, use_fori_loop=use_fori_loop)

    losses = [
        make(EnergyLoss, lambda pi, z: (pi, z)),
        make(EnergyAndResidualLoss, lambda pi, z: ((pi, z), 0.0)),
        make(EnergyResidualAndReactionLoss, lambda pi, z: ((pi, z), 0.0, 0.0))
    ]
    expected = jnp.sum(jnp.diff(times) * times[1:])
    for loss in losses:
        _, aux = loss.path_dependent_call(None, problem)
        assert jnp.allclose(aux["energy"], expected)


def test_norm_of_zero_residual_has_finite_gradient():
    from pancax.physics_kernels.base import _safe_norm
    import jax
    import jax.numpy as jnp
    assert jnp.array_equal(jax.grad(_safe_norm)(jnp.zeros(3)), jnp.zeros(3))
    x = jnp.array([3.0, 0.0, 4.0])
    assert jnp.allclose(_safe_norm(x), 5.0)
    assert jnp.allclose(jax.grad(_safe_norm)(x), x / 5.0)
