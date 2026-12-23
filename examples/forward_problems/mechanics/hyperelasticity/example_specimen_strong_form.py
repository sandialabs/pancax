# Same problem as example_specimen_energy.py, but with the strong form. Run
# example_specimen_fem.jl first, which writes the mesh, and
# example_specimen_compare.py afterwards to compare with it.
#   pancax -i example_specimen_strong_form.py -v
from pancax import *
from pancax.networks.parameters import Parameters_v2
import equinox as eqx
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
# The stress is also an output of the network. With SolidMechanics instead, i.e.
# with second derivatives of the displacement, training stalls at a solution
# that misses the stress concentrations. The length is half of the height. The
# scales make up for the bulk modulus being ten times the shear modulus, and
# lower the error by about 40 % on average.
physics = MixedSolidMechanics(
  NeoHookean(bulk_modulus=10.0, shear_modulus=1.0), PlaneStrain(),
  length_scale=12.0, shear_scale=3.0, pressure_scale=0.3
)
dirichlet_bcs = [
  DirichletBC(component=0, nset_name='bottom', sset_name='bottom'),
  DirichletBC(component=1, nset_name='bottom', sset_name='bottom'),
  DirichletBC(component=0, nset_name='top', sset_name='top'),
  DirichletBC(
    component=1, function=lambda x, t: 2.4 * t,
    nset_name='top', sset_name='top'
  ),
]
# zero tractions, which are not natural here
neumann_bcs = [NeumannBC('free', component=0), NeumannBC('free', component=1)]
problem = ForwardProblem(
  domain, physics, dirichlet_bcs=dirichlet_bcs, neumann_bcs=neumann_bcs
)

##################
# ML setup
##################
# Two displacements and four stresses. The first layer varies quickly over the
# specimen, since networks are slow to learn the stress concentrations if not.
network = ResNet(3, 6, 50, 2, jax.nn.tanh, key)
key_w, key_b = random.split(key)
weight = random.uniform(key_w, (50, 3), minval=-20.0, maxval=20.0)
bias = random.uniform(key_b, (50,), minval=-10.0, maxval=10.0)
network = eqx.tree_at(
  lambda n: (n.layers[0].weight, n.layers[0].bias), network,
  (weight, bias - 0.5 * jnp.sum(weight, axis=1))
)
# small outputs, so no elements start out inverted
network = eqx.tree_at(
  lambda n: (n.layers[-1].weight, n.layers[-1].bias), network,
  replace_fn=lambda x: 0.05 * x
)
params = Parameters_v2(key, problem, network)

loss_function = CombineLossFunctions(
  # the mesh is much finer around the hole and notches
  StrongFormResidualLoss(area_weighted=True),
  NeumannBCLoss(weight=10.0)
)
opt = LBFGS(loss_function, has_aux=True, history_length=300)
opt_st = opt.init(params)

##################
# train network
##################
start = time.perf_counter()
for epoch in range(0, 20000, 500):
  params, opt_st, (loss, aux) = opt.run(params, opt_st, 500, problem)
  print(
    f"{epoch + 500} loss = {loss[-1]:.3e} "
    f"residual = {aux['residual'][-1]:.3e} "
    f"traction = {aux['neumann_bc'][-1]:.3e} "
    f'time = {time.perf_counter() - start:.0f} s', flush=True
  )
  # no more progress can be made
  if opt_st.opt_state.done:
    break

##################
# post-processing
##################
pp.init(params, problem, 'output_specimen_strong_form.e',
  node_variables=['field_values'], element_variables=[]
)
pp.write_outputs(params, problem)
pp.close()
