from pancax import CollocationDomain, DirichletBC, ForwardProblem
from pancax import CombineLossFunctions, LBFGS, MixedSolidMechanics
from pancax import NeoHookean, NeumannBC, NeumannBCLoss, PlaneStrain
from pancax import PlaneStress, SolidMechanics, StrongFormResidualLoss
from pancax import ThreeDimensional
from pancax.networks import ResNet
from pancax.networks.parameters import Parameters_v2
from pathlib import Path
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest


MESHES = Path(__file__).parents[1] / "fem"
MODEL = NeoHookean(bulk_modulus=10., shear_modulus=1.)
# side set: (axis, value) of the sides of the unit square and cube
SIDES = {
    2: {1: (1, 1.), 2: (0, 0.), 3: (1, 0.), 4: (0, 1.)},
    3: {1: (2, 1.), 2: (2, 0.), 3: (1, 0.), 4: (0, 0.), 5: (1, 1.), 6: (0, 1.)}
}
GRAD_U = jnp.array([[0.2, 0.1, -0.05], [0.05, -0.1, 0.1], [0.02, 0.04, 0.1]])


class Params(eqx.Module):
    fields: any
    physics: any

    def __iter__(self):
        return iter((self.fields, self.physics, None))


def make_domain(dim, mesh=None):
    mesh = mesh or {2: "mesh_quad4.g", 3: "mesh_hex8.g"}[dim]
    return CollocationDomain(str(MESHES / mesh), jnp.array([0., 1.]))


def displacement(x, t):
    x = jnp.concatenate((x, jnp.zeros(3 - len(x))))[:len(x)]
    return 0.1 * t * jnp.sin(x + 2. * jnp.roll(x, 1))


@pytest.mark.parametrize("formulation", [
    PlaneStrain(), PlaneStress(), ThreeDimensional()
], ids=lambda f: type(f).__name__)
def test_residual_is_divergence_of_stress(formulation):
    physics = SolidMechanics(MODEL, formulation)
    nd = formulation.n_dimensions
    x = jnp.array([0.3, 0.6, 0.2])[:nd]

    def stress(x):
        return physics.pk1_stress(jax.jacfwd(displacement)(x, 1.))

    h = 1.e-5
    expected = -sum(
        (stress(x + h * e) - stress(x - h * e))[:, j] / (2. * h)
        for j, e in enumerate(jnp.eye(nd))
    )
    residual = physics.strong_form_residual(displacement, x, 1.)
    assert jnp.max(jnp.abs(expected)) > 0.1
    assert jnp.allclose(residual, expected, atol=1.e-6)

    # the mixed form is the same if the stress is that of the displacement
    scales = (3., 5., 7.)[:nd]
    mixed = MixedSolidMechanics(MODEL, formulation, length_scale=scales)

    def field(x, t):
        return jnp.hstack((displacement(x, t), stress(x).ravel()))

    residual = mixed.strong_form_residual(field, x, 1.)
    assert residual.shape == (nd + nd**2,) == (mixed.n_dofs,)
    assert jnp.allclose(
        residual[:nd], jnp.array(scales) * expected, atol=1.e-5
    )
    assert jnp.allclose(residual[nd:], 0.)
    n = jnp.arange(1., nd + 1.)
    assert jnp.allclose(
        mixed.strong_form_neumann_bc(field, x, 1., n),
        physics.strong_form_neumann_bc(displacement, x, 1., n)
    )


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("is_mixed", [True, False])
def test_uniform_stress_has_no_loss(dim, is_mixed):
    formulation = PlaneStrain() if dim == 2 else ThreeDimensional()
    grad_u = GRAD_U[:dim, :dim]
    pk1 = SolidMechanics(MODEL, formulation).pk1_stress(grad_u)
    physics_type = MixedSolidMechanics if is_mixed else SolidMechanics
    problem = ForwardProblem(
        make_domain(dim), physics_type(MODEL, formulation),
        neumann_bcs=[
            NeumannBC(
                f"sset_{side}",
                lambda x, t, p=pk1[i, axis] * (2. * value - 1.): p, i
            )
            for side, (axis, value) in SIDES[dim].items() for i in range(dim)
        ]
    )

    def field(x, t):
        us = grad_u @ x
        return jnp.hstack((us, pk1.ravel())) if is_mixed else us

    params = Params(field, problem.physics)
    for loss in (
        StrongFormResidualLoss(), StrongFormResidualLoss(area_weighted=True),
        NeumannBCLoss()
    ):
        assert loss(params, problem)[0] < 1.e-20
    wrong = Params(lambda x, t: 1.1 * field(x, t), problem.physics)
    assert NeumannBCLoss()(wrong, problem)[0] > 1.e-3


def test_tractions_are_not_built_in():
    key = jax.random.PRNGKey(0)
    problem = ForwardProblem(
        make_domain(2), MixedSolidMechanics(MODEL, PlaneStrain()),
        dirichlet_bcs=[
            DirichletBC(i, nset_name="nset_3", sset_name="sset_3")
            for i in range(2)
        ],
        neumann_bcs=[NeumannBC("sset_1", lambda x, t: 0.1 * t, 1)]
        + [NeumannBC(f"sset_{s}", component=i) for s, i in
           ((1, 0), (2, 0), (2, 1), (4, 0), (4, 1))]
    )
    params = Parameters_v2(
        key, problem, ResNet(3, 6, 20, 1, jax.nn.tanh, key)
    )
    assert not any(params.fields.has_neumann)
    loss = CombineLossFunctions(
        StrongFormResidualLoss(area_weighted=True), NeumannBCLoss()
    )
    opt = LBFGS(loss, has_aux=True)
    _, _, (losses, _) = opt.run(params, opt.init(params), 100, problem)
    assert losses[-1] < 0.05 * losses[0]


@pytest.mark.parametrize("dim", [2, 3])
def test_shear_and_pressure_scales(dim):
    formulation = PlaneStrain() if dim == 2 else ThreeDimensional()
    grad_u = GRAD_U[:dim, :dim]
    pk1 = SolidMechanics(MODEL, formulation).pk1_stress(grad_u)
    shear = jnp.arange(dim**2, dtype=float).reshape((dim, dim))
    shear = shear - jnp.trace(shear) / dim * jnp.eye(dim)
    physics = MixedSolidMechanics(
        MODEL, formulation, shear_scale=3., pressure_scale=0.5
    )

    def field(x, t):
        stress = pk1 + shear + 2. * jnp.eye(dim)
        return jnp.hstack((grad_u @ x, stress.ravel()))

    residual = physics.strong_form_residual(field, jnp.ones(dim), 1.)
    expected = 3. * shear + 1. * jnp.eye(dim)
    assert jnp.allclose(residual[:dim], 0.)
    assert jnp.allclose(residual[dim:], expected.ravel())


def test_length_scales():
    physics = MixedSolidMechanics(MODEL, PlaneStrain(), length_scale=2.)
    assert physics.length_scale == (2., 2.)
    # these must never be trained
    assert not any(
        eqx.is_array(x) for x in jax.tree_util.tree_leaves(physics)
    )
    with pytest.raises(ValueError, match="Expected 2 length scales"):
        MixedSolidMechanics(MODEL, PlaneStrain(), length_scale=(1., 2., 3.))


def test_flux_component_is_checked():
    # there are six fields, but only two tractions
    with pytest.raises(ValueError, match="component 2"):
        ForwardProblem(
            make_domain(2), MixedSolidMechanics(MODEL, PlaneStrain()),
            neumann_bcs=[NeumannBC("sset_1", component=2)]
        )


@pytest.mark.parametrize("mesh", ["mesh_1x.g", "mesh_quad4.g", "mesh_quad9.g"])
def test_nodal_volumes(mesh):
    domain = make_domain(2, mesh)
    area = np.prod(np.ptp(np.asarray(domain.coords), axis=0))
    assert jnp.allclose(jnp.sum(domain.nodal_volumes), area)
    assert jnp.all(domain.nodal_volumes > 0.)
