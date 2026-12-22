from pancax import Adam, DirichletBC, EnergyAndResidualLoss, EnergyLoss
from pancax import ForwardProblem, LBFGS, NeoHookean, Parameters
from pancax import PlaneStrain, SolidMechanics, VariationalDomain
from pathlib import Path
import equinox as eqx
import jax
import jax.numpy as jnp
import pytest


@pytest.fixture(scope="module")
def problem():
    mesh_file = Path(__file__).parent / "mesh.g"
    domain = VariationalDomain(mesh_file, jnp.linspace(0., 1., 3))
    physics = SolidMechanics(
        NeoHookean(bulk_modulus=10., shear_modulus=1.), PlaneStrain()
    )
    bcs = [DirichletBC(component=0, nset_name="nset_1")]
    return ForwardProblem(domain, physics, dirichlet_bcs=bcs)


def make_params(problem, key):
    # small displacements, so no elements are inverted initially
    return Parameters(
        problem, key, dirichlet_bc_func=lambda x, t, z: 1.e-2 * t * z
    )


@pytest.mark.parametrize("n_ensemble", [None, 2])
def test_run_matches_step(problem, n_ensemble):
    key = jax.random.PRNGKey(0)
    if n_ensemble is not None:
        key = jax.random.split(key, n_ensemble)
    params = make_params(problem, key)
    opt = Adam(EnergyLoss(), learning_rate=1.e-3, has_aux=True)

    p_1, st_1 = params, opt.init(params)
    losses_1 = []
    for _ in range(5):
        p_1, st_1, loss = opt.step(p_1, st_1, problem)
        losses_1.append(loss[0])
    p_2, st_2, (losses_2, aux) = opt.run(params, opt.init(params), 5, problem)

    assert jnp.all(jnp.isfinite(losses_2))
    assert jnp.allclose(jnp.stack(losses_1), losses_2)
    assert aux["energy"].shape == losses_2.shape
    assert st_2.epoch == 5
    for a, b in zip(
        jax.tree_util.tree_leaves(eqx.filter(p_1, eqx.is_array)),
        jax.tree_util.tree_leaves(eqx.filter(p_2, eqx.is_array))
    ):
        assert jnp.allclose(a, b)


def test_run_bad_inputs(problem):
    params = make_params(problem, jax.random.PRNGKey(0))
    opt = Adam(EnergyLoss(), learning_rate=1.e-3, has_aux=True)
    with pytest.raises(ValueError):
        opt.run(params, opt.init(params), 0, problem)
    opt = LBFGS(EnergyLoss(), has_aux=True)
    with pytest.raises(NotImplementedError):
        opt.run(params, opt.init(params), 2, problem)


def test_energy_and_residual_loss_returns(problem):
    params = make_params(problem, jax.random.PRNGKey(0))
    loss, aux = EnergyAndResidualLoss()(params, problem)
    assert jnp.isfinite(loss)
    assert set(aux) == {"energy", "residual"}


# fewer points than a chunk, uneven chunks, one point per chunk
@pytest.mark.parametrize("chunk_size", [10**6, 7, 1])
def test_vmap_field_values_in_time(problem, chunk_size):
    params = make_params(problem, jax.random.PRNGKey(0))
    physics, xs, ts = problem.physics, problem.coords, problem.times

    def chunked(field):
        return physics.vmap_field_values_in_time(
            field, xs, ts, chunk_size=chunk_size
        )

    def reference(field):
        return jax.vmap(
            lambda t: physics.vmap_field_values(field, xs, t)
        )(ts)

    us, us_ref = chunked(params.fields), reference(params.fields)
    assert us.shape == (len(ts), len(xs), problem.n_dofs)
    assert jnp.allclose(us, us_ref, rtol=1e-12, atol=1e-14)

    grads, grads_ref = [
        eqx.filter_grad(lambda q: jnp.sum(jnp.sin(f(q))))(params.fields)
        for f in (chunked, reference)
    ]
    for a, b in zip(
        jax.tree_util.tree_leaves(grads), jax.tree_util.tree_leaves(grads_ref)
    ):
        assert jnp.allclose(a, b)


def test_energy_loss_forwards_extra_args(problem):
    class ScaledNeoHookean(NeoHookean):
        def energy(self, grad_u, theta, state_old, dt, scale):
            psi, state = super().energy(grad_u, theta, state_old, dt)
            return scale * psi, state

    params = make_params(problem, jax.random.PRNGKey(0))
    scaled = eqx.tree_at(
        lambda p: p.parameters.physics.constitutive_model, params,
        ScaledNeoHookean(bulk_modulus=10., shear_modulus=1.)
    )
    loss, _ = EnergyLoss()(params, problem)
    loss_scaled, _ = EnergyLoss()(scaled, problem, 2.)
    assert jnp.allclose(loss_scaled, 2. * loss)
