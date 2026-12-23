from pancax import Adam, CollocationDomain, DirichletBC, EnergyLoss
from pancax import ForwardProblem, LBFGS, NeumannBC, Poisson
from pancax import StrongFormResidualLoss, VariationalDomain
from pancax.distance_functions import _split_untrimmed
from pancax.distance_functions import distance_function
from pancax.distance_functions import get_boundary_entities
from pancax.distance_functions import merge_collinear_edges
from pancax.distance_functions import merge_coplanar_faces
from pancax.networks import ResNet, trial_function
from pancax.networks.base import create_ensemble
from pancax.networks.parameters import Parameters_v2
from pancax.physics_kernels import BaseStrongFormPhysics
from pathlib import Path
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest


MESHES = Path(__file__).parent / "fem"
# side set: (axis, value) of the sides of the unit square and cube
SIDES = {
    2: {1: (1, 1.), 2: (0, 0.), 3: (1, 0.), 4: (0, 1.)},
    3: {1: (2, 1.), 2: (2, 0.), 3: (1, 0.), 4: (0, 0.), 5: (1, 1.), 6: (0, 1.)}
}


class TwoFields(BaseStrongFormPhysics):
    def __init__(self):
        super().__init__(("u", "v"))

    def strong_form_residual(self, params, x, t, *args):
        return self.field_laplacians(params, x, t)


def make_domain(dim, domain_type=CollocationDomain, times=(0., 0.5, 1.)):
    mesh = {2: "mesh_quad4.g", 3: "mesh_hex8.g"}[dim]
    return domain_type(str(MESHES / mesh), jnp.array(times))


def make_network(dim, n_dofs, key=jax.random.PRNGKey(0)):
    return ResNet(dim + 1, n_dofs, 10, 2, jax.nn.tanh, key)


def side_points(dim, side, n=20):
    """
    Points on a side, away from its edges, and the outward normal
    """
    axis, value = SIDES[dim][side]
    xs = jax.random.uniform(
        jax.random.PRNGKey(side), (n, dim), minval=0.05, maxval=0.95
    )
    normal = jnp.zeros(dim).at[axis].set(2. * value - 1.)
    return xs.at[:, axis].set(value), normal


def u_bc(x, t):
    return jnp.sin(2. * x[0]) + x[1] * t


def flux_bc(x, t):
    return 1. + jnp.cos(3. * x[0] + x[1]) * t


def dirichlet(side, component=0):
    return DirichletBC(
        component, u_bc, nset_name=f"nset_{side}", sset_name=f"sset_{side}"
    )


def neumann(side, component=0):
    return NeumannBC(f"sset_{side}", flux_bc, component)


def check_bcs(field, dim, component, dirichlet_sides, neumann_sides):
    @jax.jit
    def values(xs, t):
        return jax.vmap(lambda x: field(x, t)[component])(xs)

    @jax.jit
    def gradients(xs, t):
        return jax.vmap(lambda x: jax.jacfwd(field)(x, t)[component])(xs)

    for t in (0., 0.7):
        for side in dirichlet_sides:
            xs, _ = side_points(dim, side)
            us = values(xs, t)
            assert jnp.allclose(us, jax.vmap(lambda x: u_bc(x, t))(xs))
        for side in neumann_sides:
            xs, normal = side_points(dim, side)
            dudn = gradients(xs, t) @ normal
            assert jnp.allclose(dudn, jax.vmap(lambda x: flux_bc(x, t))(xs))


@pytest.mark.parametrize("dim", [2, 3])
def test_side_sets_merge_to_one_side(dim):
    domain = make_domain(dim)
    coords = np.asarray(domain.coords)
    for side, (axis, value) in SIDES[dim].items():
        entities = get_boundary_entities(domain, [f"sset_{side}"])
        if dim == 2:
            shapes = merge_collinear_edges(entities.edges_2d, coords)
        else:
            shapes = merge_coplanar_faces(list(entities.quad_faces_3d), coords)
        assert len(shapes) == 1
        assert len(shapes[0]) == 2 * (dim - 1)
        assert np.allclose(shapes[0][:, axis], value)


def test_merge_keeps_shapes_that_are_not_flat_or_convex():
    # an L of three squares, and an edge pair with a corner
    xs = np.array([
        [0, 0, 0], [1, 0, 0], [2, 0, 0], [0, 1, 0], [1, 1, 0], [2, 1, 0],
        [0, 2, 0], [1, 2, 0]
    ], dtype=float)
    faces = [np.array(f) for f in ([0, 1, 4, 3], [1, 2, 5, 4], [3, 4, 7, 6])]
    assert len(merge_coplanar_faces(faces, xs)) == 3
    assert len(merge_coplanar_faces(faces[:2], xs)) == 1
    segments = merge_collinear_edges(
        np.array([[1, 2], [0, 1], [2, 5]]), xs[:, :2]
    )
    assert len(segments) == 2


@pytest.mark.parametrize("dim", [2, 3])
def test_distance_function_is_normalized(dim):
    phi = distance_function(
        make_domain(dim), [f"sset_{side}" for side in SIDES[dim]]
    )
    for side in SIDES[dim]:
        xs, normal = side_points(dim, side)
        assert jnp.allclose(jax.vmap(phi)(xs), 0.)
        assert jnp.allclose(jax.vmap(jax.grad(phi))(xs) @ normal, -1.)
    xs = jax.random.uniform(jax.random.PRNGKey(0), (100, dim))
    assert jnp.all(jax.vmap(phi)(xs) > 0.)


@pytest.mark.parametrize("dim, dirichlet_sides, neumann_sides", [
    (2, [3], []),
    (2, [1, 3, 4], []),
    (2, [], [2]),
    (2, [3], [4]),  # sides that touch
    (2, [2, 3], [1, 4]),
    (2, [], [1, 2, 3, 4]),
    (3, [2], [1, 6]),
    (3, [1, 2, 3], [4, 5, 6])
])
@pytest.mark.parametrize("n_outputs", [1, 2])
@pytest.mark.filterwarnings("ignore:Networks for problems")
def test_bcs_hold_for_any_network(
    dim, dirichlet_sides, neumann_sides, n_outputs
):
    problem = ForwardProblem(
        make_domain(dim), Poisson(lambda x: 1.),
        dirichlet_bcs=[dirichlet(side) for side in dirichlet_sides],
        neumann_bcs=[neumann(side) for side in neumann_sides]
    )
    params = Parameters_v2(
        jax.random.PRNGKey(0), problem, make_network(dim, n_outputs)
    )
    check_bcs(params.fields, dim, 0, dirichlet_sides, neumann_sides)


def test_bcs_differ_by_component():
    problem = ForwardProblem(
        make_domain(2), TwoFields(),
        dirichlet_bcs=[dirichlet(1, 0), dirichlet(2, 1), dirichlet(3, 1)],
        neumann_bcs=[neumann(3, 0), neumann(4, 0), neumann(1, 1)]
    )
    params = Parameters_v2(jax.random.PRNGKey(0), problem, make_network(2, 4))
    check_bcs(params.fields, 2, 0, [1], [3, 4])
    check_bcs(params.fields, 2, 1, [2, 3], [1])


def test_nodal_coefficients_match_direct_evaluation(monkeypatch):
    # store derivatives even though there are only a few sides
    monkeypatch.setattr(trial_function, "MIN_SHAPES_FOR_NODAL_DERIVATIVES", 0)
    problem = ForwardProblem(
        make_domain(2), TwoFields(),
        dirichlet_bcs=[dirichlet(1, 0), dirichlet(2, 1)],
        neumann_bcs=[neumann(3, 1)]
    )
    params = Parameters_v2(jax.random.PRNGKey(0), problem, make_network(2, 4))
    field, nodal = params.fields.split_nodal()
    nodes = params.fields.smooth_nodes
    # all but the corner of sides 2 and 3, which is the only one where two
    # sides with conditions on the same field meet
    is_corner = jnp.all(problem.coords == 0., axis=1)
    assert jnp.array_equal(nodes, jnp.flatnonzero(~is_corner))
    for leaf in jax.tree_util.tree_leaves(nodal):
        assert jnp.all(jnp.isfinite(leaf[nodes]))

    @jax.jit
    def errors(x, nodal):
        local = field.at_node(x, nodal)
        return [
            jnp.max(jnp.abs(d(local)(x, 0.7) - d(field)(x, 0.7)))
            for d in (lambda f: f, jax.jacfwd, jax.hessian)
        ]

    for n in nodes[::50]:
        at_n = jax.tree_util.tree_map(lambda a: a[n], nodal)
        assert max(errors(problem.coords[n], at_n)) < 1.e-8

    loss, _ = StrongFormResidualLoss()(params, problem)
    expected = jnp.mean(jnp.array([
        jax.vmap(lambda x: jnp.square(
            problem.physics.strong_form_residual(field, x, t)
        ))(problem.coords[nodes]).mean() for t in problem.times
    ]))
    assert jnp.allclose(loss, expected)


@pytest.mark.parametrize("func", [
    jnp.tanh, jnp.sin, jax.nn.softplus, jax.nn.swish, jax.nn.gelu,
    lambda x: jax.lax.cond(True, jnp.sin, jnp.cos, x)  # not in Taylor mode
])
def test_laplacian_matches_hessian(func):
    W = jax.random.normal(jax.random.PRNGKey(0), (2, 3))

    def field(x, t):
        return func(W @ x) * t + jnp.prod(x)

    x = jnp.array([0.3, -0.2, 0.5])
    physics = TwoFields()
    expected = jnp.trace(
        physics.field_hessians(field, x, 0.7), axis1=1, axis2=2
    )
    assert jnp.allclose(physics.field_laplacians(field, x, 0.7), expected)


@pytest.mark.parametrize("n_ensemble", [None, 2])
@pytest.mark.parametrize("is_strong", [True, False])
def test_training_static_problem(is_strong, n_ensemble):
    # t = 0, where the network must still have an effect
    domain_type = CollocationDomain if is_strong else VariationalDomain
    loss = StrongFormResidualLoss() if is_strong else EnergyLoss()
    key = jax.random.PRNGKey(0)
    if n_ensemble is None:
        physics = Poisson(lambda x: 1.)
        network = make_network(2, 2)
    else:
        key = jax.random.split(key, n_ensemble)
        physics = create_ensemble(Poisson, False, key, lambda x: 1.)
        network = eqx.filter_vmap(lambda k: make_network(2, 2, k))(key)
    problem = ForwardProblem(
        make_domain(2, domain_type, (0.,)), physics,
        dirichlet_bcs=[dirichlet(3)], neumann_bcs=[neumann(4)]
    )
    params = Parameters_v2(key, problem, network)
    opt = Adam(loss, learning_rate=1.e-3, has_aux=True)
    new_params, _, (losses, _) = opt.run(params, opt.init(params), 20, problem)
    assert jnp.all(losses[-1] < losses[0])

    # these are known, not trained
    old, new = params.fields.nodal, new_params.fields.nodal
    assert eqx.tree_equal(old, new)
    # Neumann conditions stay natural in energy forms
    assert params.fields.has_neumann == [is_strong]


def test_dirichlet_bcs_need_side_sets():
    problem = ForwardProblem(
        make_domain(2), Poisson(lambda x: 1.),
        dirichlet_bcs=[DirichletBC(0, nset_name="nset_1")]
    )
    with pytest.raises(ValueError, match="sset_name"):
        Parameters_v2(jax.random.PRNGKey(0), problem, make_network(2, 1))


def test_number_of_network_outputs():
    problem = ForwardProblem(
        make_domain(2), Poisson(lambda x: 1.), neumann_bcs=[neumann(1)]
    )
    key = jax.random.PRNGKey(0)
    with pytest.warns(UserWarning, match="2 outputs"):
        Parameters_v2(key, problem, make_network(2, 1))
    with pytest.raises(ValueError, match="got 3"):
        Parameters_v2(key, problem, make_network(2, 3))


def test_distance_to_sides_of_a_notch():
    # not convex, so the sides of the notch have to be trimmed
    segments = np.array([[[0.5, 1.], [0.5, 0.5]], [[1., 0.], [0., 0.]]])
    coords = np.array([[0., 0.], [1., 0.], [1., 1.], [0.5, 1.], [0.5, 0.5]])
    points, _, trimmed = _split_untrimmed(segments, coords)
    assert np.allclose(points, segments[1, 0])
    assert np.allclose(trimmed, segments[:1])


def test_poisson_with_mixed_bcs():
    def exact(x, t):
        return jnp.sin(2. * x[0] + x[1])

    problem = ForwardProblem(
        make_domain(2, times=(0.,)), Poisson(lambda x: 5. * exact(x, 0.)),
        dirichlet_bcs=[
            DirichletBC(0, exact, nset_name=f"nset_{n}", sset_name=f"sset_{n}")
            for n in (2, 3)
        ],
        neumann_bcs=[
            NeumannBC("sset_1", lambda x, t: jnp.cos(2. * x[0] + 1.)),
            NeumannBC("sset_4", lambda x, t: 2. * jnp.cos(2. + x[1]))
        ]
    )
    key = jax.random.PRNGKey(0)
    params = Parameters_v2(
        key, problem, ResNet(3, 2, 20, 1, jax.nn.tanh, key)
    )
    opt = LBFGS(StrongFormResidualLoss(), has_aux=True)
    params, _, _ = opt.run(params, opt.init(params), 300, problem)
    us = problem.physics.vmap_field_values(params.fields, problem.coords, 0.)
    expected = jax.vmap(exact, in_axes=(0, None))(problem.coords, 0.)
    assert jnp.max(jnp.abs(us[:, 0] - expected)) < 5.e-3


@pytest.mark.parametrize("p_order", [1, 2])
def test_triangle_meshes(p_order):
    domain = CollocationDomain(
        str(MESHES / "mesh_1x.g"), jnp.array([0., 1.]), p_order=p_order
    )
    for name, sides in domain.mesh.sideSets.items():
        conns = np.asarray(domain.mesh.conns)
        faces = np.asarray(domain.mesh.parentElement.faceNodes)
        nodes = np.unique([conns[e][faces[s]] for e, s in np.asarray(sides)])
        phis = jax.vmap(distance_function(domain, [name]))(domain.coords)
        assert np.allclose(phis[nodes], 0., atol=1.e-12)
        assert np.all(np.delete(np.asarray(phis), nodes) > 1.e-6)
