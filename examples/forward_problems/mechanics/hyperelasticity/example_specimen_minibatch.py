# Same problem as example_specimen_strong_form.py, but with
#   - the strong form of SolidMechanics, i.e. second derivatives of the
#     displacement, which is the only field
#   - minibatches of nodes and load steps, and Adam
#   - tractions that are zero by construction, so residuals are the only loss
# Run example_specimen_fem.jl first, which writes the mesh, and
# example_specimen_compare.py afterwards to compare with it.
#   pancax -i example_specimen_minibatch.py -v
from pancax import *
from pancax.networks.parameters import Parameters_v2
import equinox as eqx
import numpy as np
import time

##################
# for reproducibility
##################
key = random.PRNGKey(10)

##################
# file management
##################
mesh_file = find_mesh_file('specimen.g')
pp = PostProcessor(mesh_file, 'exodus')

##################
# problem setup, units are mm and MPa
##################
times = jnp.linspace(0.0, 1.0, 6)
domain = CollocationDomain(mesh_file, times)
physics = SolidMechanics(
  NeoHookean(bulk_modulus=10.0, shear_modulus=1.0), PlaneStrain()
)
# boundary conditions are in the field below
problem = ForwardProblem(domain, physics)


##################
# distances to smooth parts of the free boundary and their outward normals
##################
# These are exact, since the normal is not defined at nodes between the
# straight sides that the mesh has around the hole and notches
def circle(x, y, radius):
  center = jnp.array([x, y])

  def distance_and_normal(x):
    r = jnp.linalg.norm(x - center)
    return r - radius, (center - x) / r

  return distance_and_normal


free_boundaries = [
  circle(0.0, 0.0, 2.0),
  circle(-6.0, 3.0, 1.5),
  circle(6.0, 3.0, 1.5),
  lambda x: (x[0] + 6.0, jnp.array([-1.0, 0.0])),
  lambda x: (6.0 - x[0], jnp.array([1.0, 0.0]))
]


def ratio(a, b):
  # a / (a + b), or zero if both are
  is_zero = a + b <= 1.0e-12
  return jnp.where(is_zero, 0.0, a / jnp.where(is_zero, 1.0, a + b))


##################
# displacement with all boundary conditions built in
##################
def free_surface_stretch(surface_stretch):
  """
  Stretch normal to a surface without traction, for isotropic materials
  """
  def newton_step(surface_stretch, stretch):
    def normal_stress(stretch):
      grad_u = jnp.diag(jnp.array([surface_stretch - 1.0, stretch - 1.0]))
      return physics.pk1_stress(grad_u)[1, 1]

    stress, dstress = jax.jvp(
      normal_stress, (stretch,), (jnp.ones_like(stretch),)
    )
    return stretch - stress / dstress

  fixed = jax.lax.stop_gradient(surface_stretch)
  stretch = fixed ** -0.8
  for _ in range(4):
    stretch = newton_step(fixed, stretch)
  # From a converged solution, two steps have the right first three
  # derivatives. These are for the residual and its gradient
  stretch = jax.lax.stop_gradient(stretch)
  for _ in range(2):
    stretch = newton_step(surface_stretch, stretch)
  return stretch


class SpecimenField(eqx.Module):
  r"""
  With networks N and M, and the distance phi_D to the top and bottom,

    v = g + t phi_D N
    u = v + \sum_j psi_j (dv/dn_j - h_j + t phi_j M)

  This has the form in ``solution_structure`` in pancax/distance_functions.py,
  where du/dn = h_j on free boundary j. But h is not given here. It is what
  makes the traction zero for the derivative of v along the boundary. Fibers
  normal to a free surface stay normal to it if the material is isotropic, so
  only their stretch has to be solved for.
  """
  network: ResNet
  # the correction psi_j only acts close to each boundary
  width: float = eqx.field(static=True)

  def __call__(self, x, t):
    t = jnp.reshape(t, ())

    def distance_to_ends(x):
      return (x[1] + 12.0) * (12.0 - x[1]) / 24.0

    def dirichlet_field(x):
      z = t * self.network(
        jnp.array([x[0] / 12.0 + 0.5, x[1] / 24.0 + 0.5, t])
      )
      g = jnp.array([0.0, 2.4 * t * (x[1] + 12.0) / 24.0])
      v = g + distance_to_ends(x) * z[:2]
      return v, (v, z[2:])

    grad_v, (u, m) = jax.jacfwd(dirichlet_field, has_aux=True)(x)
    boundaries = [func(x) for func in free_boundaries]
    for j, (phi, n) in enumerate(boundaries):
      psi = phi * ratio(distance_to_ends(x), phi)
      psi = psi * jnp.exp(-(phi / self.width) ** 2)
      for k, (phi_k, _) in enumerate(boundaries):
        if k != j:
          psi = psi * ratio(phi_k ** 2, phi ** 2)

      # deformed tangent, and the vector normal to it
      tangent = jnp.array([-n[1], n[0]])
      tangent = tangent + grad_v @ tangent
      normal = jnp.array([tangent[1], -tangent[0]])
      stretch = jnp.linalg.norm(normal)
      h = free_surface_stretch(stretch) * normal / stretch - n
      u = u + psi * (grad_v @ n - h + phi * m)
    return u


##################
# ML setup
##################
# two outputs for each displacement. The first layer varies quickly over the
# specimen, since networks are slow to learn the stress concentrations if not
network = ResNet(3, 4, 50, 2, jax.nn.tanh, key)
key_w, key_b = random.split(key)
weight = random.uniform(key_w, (50, 3), minval=-5.0, maxval=5.0)
bias = random.uniform(key_b, (50,), minval=-2.5, maxval=2.5)
network = eqx.tree_at(
  lambda n: (n.layers[0].weight, n.layers[0].bias), network,
  (weight, bias - 0.5 * jnp.sum(weight, axis=1))
)
# small outputs, so no elements start out inverted
network = eqx.tree_at(
  lambda n: (n.layers[-1].weight, n.layers[-1].bias), network,
  replace_fn=lambda x: 0.05 * x
)
field = SpecimenField(network, width=1.5)
params = Parameters_v2(key, problem, ResNet(3, 2, 5, 1, jax.nn.tanh, key))
params = eqx.tree_at(lambda p: p.parameters.fields, params, field)

##################
# collocation points
##################
# The same nodes as in example_specimen_strong_form.py, but without corners,
# where conditions on two sides meet, and t = 0, where the field is zero
coords = np.asarray(problem.coords)
corners = np.array([
  [x, y] for x in (-6.0, 6.0) for y in (-12.0, 1.5, 4.5, 12.0)
])
distances = np.linalg.norm(coords[:, None] - corners[None], axis=2)
nodes = np.flatnonzero(np.min(distances, axis=1) > 1.0e-6)
xs, ts = problem.coords[nodes], times[1:]

# Residuals count less within 4 mm of free boundaries. Without this the
# specimen is stretched at one end, and is almost free of stress elsewhere,
# since that is the easiest way to have small residuals next to the hole
to_boundary = jax.vmap(
  lambda x: jnp.min(jnp.array([func(x)[0] for func in free_boundaries]))
)(xs)
weights = domain.nodal_volumes[nodes] * \
  jnp.clip(to_boundary / 4.0, 0.03, 1.0) ** 2
weights = weights / jnp.mean(domain.nodal_volumes[nodes])

n_points = len(xs) * len(ts)
n_batches = 10
batch_size = n_points // n_batches


def residual_loss(params, problem, batch):
  field, physics, _ = params
  nodes, steps = batch % len(xs), batch // len(xs)
  residuals = jax.vmap(
    lambda x, t: physics.strong_form_residual(field, x, t)
  )(xs[nodes], ts[steps])
  # half of the height, so residuals are stresses
  loss = jnp.mean(weights[nodes, None] * (12.0 * residuals) ** 2)
  return loss, dict(residual=loss)


n_epochs = 4500
opt = Adam(
  UserDefinedLossFunction(residual_loss), learning_rate=5.0e-3, has_aux=True,
  clip_gradients=True, decay_rate=0.01, transition_steps=60000
)
# only the network is trained
filter_spec = jax.tree_util.tree_map(lambda _: False, params)
filter_spec = eqx.tree_at(
  lambda p: p.parameters.fields, filter_spec,
  jax.tree_util.tree_map(lambda _: True, params.fields)
)
opt_st = opt.init(params, filter_spec)


@eqx.filter_jit
def run_epochs(params, opt_st, key, n_epochs):
  """
  Each epoch goes through all points once, in a new random order
  """
  arrays, static = eqx.partition((params, opt_st), eqx.is_array)

  def step(arrays, batch):
    params, opt_st = eqx.combine(arrays, static)
    params, opt_st, (loss, _) = opt.step(params, opt_st, problem, batch)
    return eqx.filter((params, opt_st), eqx.is_array), loss

  def epoch(arrays, key):
    batches = random.permutation(key, n_points)[:n_batches * batch_size]
    return jax.lax.scan(
      step, arrays, batches.reshape((n_batches, batch_size))
    )

  arrays, losses = jax.lax.scan(epoch, arrays, random.split(key, n_epochs))
  params, opt_st = eqx.combine(arrays, static)
  return params, opt_st, jnp.mean(losses, axis=1)


# tractions on the hole are zero before any training
angles = jnp.linspace(0.0, 2.0 * jnp.pi, 100)
normals = -jnp.column_stack((jnp.cos(angles), jnp.sin(angles)))
tractions = jax.vmap(
  lambda n: physics.strong_form_neumann_bc(params.fields, -2.0 * n, 1.0, n)
)(normals)
print(f'largest traction on the hole = {jnp.max(jnp.abs(tractions)):.1e}')

##################
# train network
##################
start = time.perf_counter()
for epoch in range(0, n_epochs, 50):
  key, subkey = random.split(key)
  params, opt_st, losses = run_epochs(params, opt_st, subkey, 50)
  if (epoch + 50) % 250 == 0:
    print(
      f'epoch {epoch + 50} step {(epoch + 50) * n_batches} '
      f'loss = {losses[-1]:.3e} '
      f'time = {time.perf_counter() - start:.0f} s', flush=True
    )

##################
# post-processing
##################
pp.init(params, problem, 'output_specimen_minibatch.e',
  node_variables=['field_values'], element_variables=[]
)
pp.write_outputs(params, problem)
pp.close()
