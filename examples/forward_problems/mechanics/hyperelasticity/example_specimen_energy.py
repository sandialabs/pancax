# Tensile specimen with a hole and two notches, by minimizing the energy.
# Run example_specimen_fem.jl first, which writes the mesh, and
# example_specimen_compare.py afterwards to compare with it.
#   pancax -i example_specimen_energy.py -v
from pancax import *
from pancax.networks.parameters import Parameters_v2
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
domain = VariationalDomain(mesh_file, times, q_order=2)
physics = SolidMechanics(
  NeoHookean(bulk_modulus=10.0, shear_modulus=1.0), PlaneStrain()
)
# the rest of the boundary is free, which is natural for energies
dirichlet_bcs = [
  DirichletBC(component=0, nset_name='bottom', sset_name='bottom'),
  DirichletBC(component=1, nset_name='bottom', sset_name='bottom'),
  DirichletBC(component=0, nset_name='top', sset_name='top'),
  DirichletBC(
    component=1, function=lambda x, t: 2.4 * t,
    nset_name='top', sset_name='top'
  ),
]
problem = ForwardProblem(domain, physics, dirichlet_bcs=dirichlet_bcs)

##################
# ML setup
##################
network = ResNet(3, 2, 50, 2, jax.nn.tanh, key)
params = Parameters_v2(key, problem, network)
opt = LBFGS(EnergyLoss(), has_aux=True, history_length=300)
opt_st = opt.init(params)

##################
# train network
##################
start = time.perf_counter()
for epoch in range(0, 10000, 500):
  params, opt_st, (loss, aux) = opt.run(params, opt_st, 500, problem)
  print(
    f'{epoch + 500} energy = {loss[-1]:.6f} '
    f'time = {time.perf_counter() - start:.0f} s', flush=True
  )
  # no more progress can be made
  if opt_st.opt_state.done:
    break

##################
# post-processing
##################
pp.init(params, problem, 'output_specimen_energy.e',
  node_variables=['field_values', 'internal_force'],
  element_variables=['pk1_stress']
)
pp.write_outputs(params, problem)
pp.close()
