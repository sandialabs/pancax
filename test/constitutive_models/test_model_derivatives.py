"""
Checks that hold for all models: stresses against finite differences of the
energy, the viscous update against a matrix exponential and plane stress
"""
import pytest


def models():
    from pancax import BlatzKo, Gent, Hencky, NeoHookean, Swanson
    return {
        "blatz_ko": BlatzKo(1.0),
        "gent": Gent(10.0, 1.0, 8.0),
        "hencky": Hencky(10.0, 1.0),
        "neohookean": NeoHookean(10.0, 1.0),
        "swanson": Swanson(
            10.0, 0.93, -0.077, 0.1, -0.5, 0.104, 1.717, cutoff_strain=0.01
        )
    }


def viscoelastic_model():
    from pancax import NeoHookean, PronySeries, SimpleFeFv, WLF
    return SimpleFeFv(
        NeoHookean(10.0, 1.0),
        PronySeries(moduli=[1.0, 0.5], relaxation_times=[0.1, 1.0]),
        WLF(C1=17.44, C2=51.6, theta_ref=60.0)
    )


def grad_u():
    import jax.numpy as jnp
    return jnp.array([[0.2, 0.1, -0.05], [0.03, -0.1, 0.2], [0.1, 0.0, 0.15]])


NAMES = ["blatz_ko", "gent", "hencky", "neohookean", "swanson"]


@pytest.mark.parametrize("name", NAMES)
def test_energy_derivatives(name):
    from jax.test_util import check_grads
    import jax.numpy as jnp
    model = models()[name]
    check_grads(
        lambda g: model.energy(g, 60.0, jnp.zeros(0), 0.1)[0],
        (grad_u(),), order=2, modes=["fwd", "rev"]
    )


def test_distortional_invariants():
    import jax.numpy as jnp
    model = models()["neohookean"]
    F = grad_u() + jnp.eye(3)
    J = jnp.linalg.det(F)
    C = F.T @ F
    I2 = 0.5 * (jnp.trace(C)**2 - jnp.trace(C @ C))
    vals = model.distortional_invariants(grad_u())
    assert jnp.allclose(vals[0], J)
    assert jnp.allclose(vals[1], jnp.log(J))
    assert jnp.allclose(vals[2], J**(-2.0 / 3.0) * jnp.trace(C))
    assert jnp.allclose(vals[3], J**(-4.0 / 3.0) * I2)
    assert jnp.allclose(model.I1_bar(grad_u()), vals[2])
    assert jnp.allclose(model.I2_bar(grad_u()), vals[3])


def test_swanson_undeformed_without_cutoff():
    from pancax import Swanson
    import jax
    import jax.numpy as jnp
    model = Swanson(10.0, 0.9, 0.5, 0.1, 0.5, 0.1, 1.7, cutoff_strain=0.0)
    W, P = jax.value_and_grad(
        lambda g: model.energy(g, 60.0, jnp.zeros(0), 0.1)[0]
    )(jnp.zeros((3, 3)))
    assert jnp.allclose(W, 0.0)
    assert jnp.allclose(P, 0.0)


def test_viscous_update_matches_matrix_exponential():
    from pancax.math import tensor_math
    import jax
    import jax.numpy as jnp
    model = viscoelastic_model()
    F, dt = grad_u() + jnp.eye(3), 0.1
    _, state = model.energy(0.5 * grad_u(), 60.0, model.initial_state(), dt)
    _, state_new = model.energy(grad_u(), 60.0, state, dt)

    for n in range(2):
        G = model.prony_series.moduli[n]
        tau = model.prony_series.relaxation_times[n]
        Fv_old = model.extract_tensor(state, 9 * n)
        Fe = F @ jnp.linalg.inv(Fv_old)
        delta_Ev = model.state_increment(
            tensor_math.log_sqrt(Fe.T @ Fe), G, tau, dt
        )
        Fv_new = jax.scipy.linalg.expm(delta_Ev) @ Fv_old
        assert jnp.allclose(model.extract_tensor(state_new, 9 * n), Fv_new)
        assert jnp.allclose(jnp.linalg.det(Fv_new), 1.0)


def test_viscoelastic_derivatives():
    from jax.test_util import check_grads
    import jax.numpy as jnp
    model = viscoelastic_model()

    # two steps so that gradients also go through the state
    def energy(g, dt):
        psi_1, Z = model.energy(0.5 * g, 60.0, model.initial_state(), dt)
        psi_2, Z = model.energy(g, 60.0, Z, dt)
        return psi_1 + psi_2 + jnp.sum(Z * Z)

    check_grads(energy, (grad_u(), 0.1), order=1, modes=["rev"])


@pytest.mark.parametrize("name", NAMES + ["viscoelastic"])
def test_plane_stress(name):
    from jax.test_util import check_grads
    from pancax import PlaneStress
    import jax.numpy as jnp
    if name == "viscoelastic":
        model = viscoelastic_model()
    else:
        model = models()[name]
    state, form = model.initial_state(), PlaneStress()

    def full_grad(g):
        return form.modify_field_gradient(model, g, 60.0, state, 0.1)

    for scale in (0.0, 1.0, 3.0):
        g = scale * grad_u()[:2, :2]
        sigma, _ = model.cauchy_stress(full_grad(g), 60.0, state, 0.1)
        assert jnp.allclose(sigma[2, 2], 0.0, atol=1e-10)
        assert jnp.allclose(full_grad(g)[:2, :2], g)

    check_grads(full_grad, (grad_u()[:2, :2],), order=1, modes=["rev"])


def test_viscoelastic_zero_time_step():
    import jax.numpy as jnp
    model = viscoelastic_model()
    psi, state = model.energy(grad_u(), 60.0, model.initial_state(), 0.0)
    assert jnp.isfinite(psi)
    assert jnp.allclose(state, model.initial_state())


def test_vmapped_hencky_plane_stress_gradient():
    from pancax import PlaneStress
    import jax
    import jax.numpy as jnp
    model, form = models()["hencky"], PlaneStress()

    def energy(g):
        g = form.modify_field_gradient(model, g, 60.0, jnp.zeros(0), 0.1)
        return model.energy(g, 60.0, jnp.zeros(0), 0.1)[0]

    gs = jnp.stack([s * grad_u()[:2, :2] for s in (0.0, 0.5, 1.0)])
    grads = jax.vmap(jax.grad(energy))(gs)
    assert jnp.allclose(grads, jnp.stack([jax.grad(energy)(g) for g in gs]))
