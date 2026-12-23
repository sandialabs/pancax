from pancax import Adam, DirichletBC, EnergyAndResidualLoss, EnergyLoss
from pancax import EnergyResidualAndReactionLoss, ForwardProblem
from pancax import InverseProblem, LBFGS, NeoHookean, NeumannBC, PlaneStrain
from pancax import Poisson, SolidMechanics
from pancax import ThreeDimensional, VariationalDomain
from pancax.networks import ResNet
from pancax.networks.base import create_ensemble
from pancax.networks.parameters import Parameters_v2
from pathlib import Path
import equinox as eqx
import jax
import jax.numpy as jnp
import pytest


MESHES = Path(__file__).parents[1] / "fem"
# side set: (axis, value) of the sides of the unit square and cube
SIDES = {
    2: {1: (1, 1.), 2: (0, 0.), 3: (1, 0.), 4: (0, 1.)},
    3: {1: (2, 1.), 2: (2, 0.), 3: (1, 0.), 4: (0, 0.), 5: (1, 1.), 6: (0, 1.)}
}
GRAD_U = jnp.array([[0.2, 0.1, -0.05], [0.05, -0.1, 0.1], [0.02, 0.04, 0.1]])


class ReactionData(eqx.Module):
    """
    Parts of GlobalData that losses use
    """
    outputs: jax.Array
    reaction_nodes: jax.Array
    reaction_dof: int


def make_domain(dim, times=(0., 0.5, 1.)):
    mesh = {2: "mesh_quad4.g", 3: "mesh_hex8.g"}[dim]
    return VariationalDomain(str(MESHES / mesh), jnp.array(times))


def mechanics(dim):
    formulation = PlaneStrain() if dim == 2 else ThreeDimensional()
    return SolidMechanics(
        NeoHookean(bulk_modulus=10., shear_modulus=1.), formulation
    )


def dirichlet(side, component=0, function=lambda x, t: 0.):
    return DirichletBC(
        component, function, nset_name=f"nset_{side}", sset_name=f"sset_{side}"
    )


def total_energy_gradient(problem, t, us):
    """
    Forces at the nodes, which are zero at an equilibrium
    """
    loss = EnergyLoss()
    state = loss.state_variable_init(problem)
    params = (None, problem.physics, None)
    return jax.grad(
        lambda us: loss.load_step(params, problem, t, us, 0.5, state)[0]
    )(us)


@pytest.mark.parametrize("dim", [2, 3])
def test_poisson_equilibrium(dim):
    a = jnp.array([1., -2., 0.5])[:dim]
    bcs = []
    for side, (axis, value) in SIDES[dim].items():
        flux = a[axis] * (2. * value - 1.)
        bcs.append(NeumannBC(f"sset_{side}", lambda x, t, flux=flux: flux * t))
    problem = ForwardProblem(
        make_domain(dim), Poisson(lambda x: 0.), neumann_bcs=bcs
    )
    us = 0.5 * (problem.coords @ a)[:, None]
    assert jnp.allclose(total_energy_gradient(problem, 0.5, us), 0.)
    assert jnp.max(jnp.abs(total_energy_gradient(problem, 1., us))) > 1.e-3


@pytest.mark.parametrize("dim", [2, 3])
def test_mechanics_equilibrium_with_tractions(dim):
    physics = mechanics(dim)
    grad_u = GRAD_U[:dim, :dim]
    pk1 = jax.grad(lambda h: physics.energy(
        None, None, 0., None, h, jnp.zeros(0), 0.5
    )[0])(grad_u)
    bcs = [
        NeumannBC(
            f"sset_{side}",
            lambda x, t, p=pk1[i, axis] * (2. * value - 1.): p, i
        )
        for side, (axis, value) in SIDES[dim].items() for i in range(dim)
    ]
    problem = ForwardProblem(make_domain(dim), physics, neumann_bcs=bcs)
    us = problem.coords @ grad_u.T
    assert jnp.max(jnp.abs(pk1)) > 0.1
    assert jnp.allclose(total_energy_gradient(problem, 1., us), 0.)


@pytest.mark.parametrize("loss", [
    EnergyLoss(), EnergyLoss(is_path_dependent=True),
    EnergyLoss(is_path_dependent=True, use_fori_loop=True)
])
def test_loss_subtracts_work(loss):
    key = jax.random.PRNGKey(0)
    bcs = [
        NeumannBC("sset_4", lambda x, t: t * x[1]),
        NeumannBC("sset_1", lambda x, t: 2., 1)
    ]
    losses, problems = [], []
    for neumann_bcs in ([], bcs):
        problem = ForwardProblem(
            make_domain(2), mechanics(2),
            dirichlet_bcs=[dirichlet(3, 0), dirichlet(3, 1)],
            neumann_bcs=neumann_bcs
        )
        params = Parameters_v2(
            key, problem, ResNet(3, 2, 10, 2, jax.nn.tanh, key)
        )
        value, _ = eqx.filter_jit(loss)(params, problem)
        losses.append(value)
        problems.append(problem)

    us = loss.field_values(params, problem, problem.times)
    works = [problem.boundary_work(t, u) for t, u in zip(problem.times, us)]
    assert abs(sum(works)) > 1.e-3
    assert jnp.allclose(losses[0] - losses[1], sum(works))


@pytest.mark.parametrize("dim", [2, 3])
def test_residual_and_reaction_with_tractions(dim):
    # side 3 is held, and the others have the tractions of a uniform stress
    physics = mechanics(dim)
    grad_u = GRAD_U[:dim, :dim]
    pk1 = jax.grad(lambda h: physics.energy(
        None, None, 0., None, h, jnp.zeros(0), 0.5
    )[0])(grad_u)
    bcs = [
        NeumannBC(
            f"sset_{side}",
            lambda x, t, p=pk1[i, axis] * (2. * value - 1.): p, i
        )
        for side, (axis, value) in SIDES[dim].items() for i in range(dim)
        if side != 3
    ]
    domain = make_domain(dim)
    data = ReactionData(
        jnp.zeros(3), jnp.asarray(domain.mesh.nodeSets["nset_3"]), 1
    )
    problem = InverseProblem(
        domain, physics, None, data,
        dirichlet_bcs=[dirichlet(3, i) for i in range(dim)], neumann_bcs=bcs
    )
    us = problem.coords @ grad_u.T
    params = (None, problem.physics, None)
    state = EnergyLoss().state_variable_init(problem)
    args = (params, problem, 1., us, 0.5, state)

    energy, _ = EnergyLoss().load_step(*args)
    (pi, _), residual = EnergyAndResidualLoss().load_step(*args)
    assert jnp.allclose(pi, energy)
    assert residual < 1.e-10
    (pi, _), residual, reaction = \
        EnergyResidualAndReactionLoss().load_step(*args)
    assert jnp.allclose(pi, energy)
    assert residual < 1.e-10
    # force on the held side only, without the loads on sides next to it
    axis, value = SIDES[dim][3]
    assert jnp.allclose(reaction, pk1[1, axis] * (2. * value - 1.))


@pytest.mark.parametrize("loss", [
    EnergyAndResidualLoss(), EnergyResidualAndReactionLoss(),
    EnergyResidualAndReactionLoss(is_path_dependent=True)
])
@pytest.mark.parametrize("has_load", [True, False])
def test_training_with_residual_losses(loss, has_load):
    key = jax.random.PRNGKey(0)
    domain = make_domain(2)
    bcs = [NeumannBC("sset_1", lambda x, t: 0.2 * t, 1)] if has_load else []
    problem = InverseProblem(
        domain, mechanics(2), None,
        ReactionData(
            jnp.zeros(3), jnp.asarray(domain.mesh.nodeSets["nset_3"]), 1
        ),
        dirichlet_bcs=[dirichlet(3, 0), dirichlet(3, 1)], neumann_bcs=bcs
    )
    params = Parameters_v2(
        key, problem, ResNet(3, 2, 10, 2, jax.nn.tanh, key)
    )
    opt = Adam(loss, learning_rate=1.e-3, has_aux=True)
    _, _, (losses, _) = opt.run(params, opt.init(params), 20, problem)
    assert jnp.all(jnp.isfinite(losses))
    assert losses[-1] < losses[0]


def test_unknown_component():
    with pytest.raises(ValueError, match="component 1"):
        ForwardProblem(
            make_domain(2), Poisson(lambda x: 0.),
            neumann_bcs=[NeumannBC("sset_1", component=1)]
        )


@pytest.mark.parametrize("n_ensemble", [None, 2])
def test_training_with_fluxes(n_ensemble):
    def exact(x):
        return jnp.sin(2. * x[0] + x[1])

    def f(x):
        return 5. * exact(x)

    def make_network(key):
        return ResNet(3, 1, 20, 1, jax.nn.tanh, key)

    key = jax.random.PRNGKey(0)
    if n_ensemble is None:
        physics, network = Poisson(f), make_network(key)
    else:
        key = jax.random.split(key, n_ensemble)
        physics = create_ensemble(Poisson, False, key, f)
        network = eqx.filter_vmap(make_network)(key)
    problem = ForwardProblem(
        make_domain(2, (0., 1.)), physics,
        dirichlet_bcs=[
            dirichlet(s, 0, lambda x, t: t * exact(x)) for s in (2, 3)
        ],
        neumann_bcs=[
            NeumannBC("sset_1", lambda x, t: jnp.cos(2. * x[0] + 1.)),
            NeumannBC("sset_4", lambda x, t: 2. * jnp.cos(2. + x[1]))
        ]
    )

    params = Parameters_v2(key, problem, network)
    opt = LBFGS(EnergyLoss(), has_aux=True)
    params, _, _ = opt.run(params, opt.init(params), 300, problem)

    def max_error(fields):
        us = jax.vmap(lambda x: fields(x, 1.)[0])(problem.coords)
        return jnp.max(jnp.abs(us - jax.vmap(exact)(problem.coords)))

    if n_ensemble is not None:
        max_error = eqx.filter_vmap(max_error)
    assert jnp.all(max_error(params.fields) < 2.e-2)
