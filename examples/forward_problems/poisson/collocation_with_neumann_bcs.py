# Strong form with Dirichlet and Neumann boundary conditions that are both
# satisfied by construction, following Sukumar and Srivastava (2022). The only
# term in the loss is the residual of the PDE.
#
# The exact solution is u = sin(2x + y) on the unit square.
from pancax import *
from pancax.networks.parameters import Parameters_v2

key = random.PRNGKey(10)
mesh_file = find_mesh_file("mesh_quad4.g")
domain = CollocationDomain(mesh_file, jnp.linspace(0.0, 0.0, 1))


def exact(x, t):
  return jnp.sin(2. * x[0] + x[1])


physics = Poisson(lambda x: 5. * exact(x, 0.))
dbcs = [
  DirichletBC(component=0, function=exact, nset_name="nset_2", sset_name="sset_2"),  # x = 0
  DirichletBC(component=0, function=exact, nset_name="nset_3", sset_name="sset_3"),  # y = 0
]
# du/dn, with n pointing outward
nbcs = [
  NeumannBC("sset_4", lambda x, t: 2. * jnp.cos(2. * x[0] + x[1])),  # x = 1
  NeumannBC("sset_1", lambda x, t: jnp.cos(2. * x[0] + x[1])),  # y = 1
]
problem = ForwardProblem(domain, physics, dirichlet_bcs=dbcs, neumann_bcs=nbcs)
# Two outputs for one field. The second one is used next to Neumann boundaries,
# and lowers the error by more than an order of magnitude
network = ResNet(3, 2, 50, 2, jax.nn.tanh, key)
params = Parameters_v2(key, problem, network)

opt = LBFGS(StrongFormResidualLoss(), has_aux=True)
opt_st = opt.init(params)
u_exact = jax.vmap(exact, in_axes=(0, None))(problem.coords, 0.)
for epoch in range(0, 2000, 200):
  params, opt_st, (loss, _) = opt.run(params, opt_st, 200, problem)
  u = physics.vmap_field_values(params.fields, problem.coords, 0.)[:, 0]
  error = jnp.linalg.norm(u - u_exact) / jnp.linalg.norm(u_exact)
  print(f"{epoch + 200} loss = {loss[-1]:.3e} relative error = {error:.3e}", flush=True)
  # no more progress can be made, e.g. due to round-off in single precision
  if opt_st.opt_state.done:
    break

pp = PostProcessor(mesh_file, 'exodus')
pp.init(params, problem, 'output.e', node_variables=['field_values'])
pp.write_outputs(params, problem)
pp.close()
