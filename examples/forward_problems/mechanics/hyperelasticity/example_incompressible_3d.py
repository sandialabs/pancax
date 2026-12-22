# Single precision is enough for this problem and is much faster:
#   pancax -i example_incompressible_3d.py -p single -v
from pancax import *

##################
# for reproducibility
##################
key = random.PRNGKey(10)

##################
# file management
##################
mesh_file = find_mesh_file('mesh_hex8.g')
pp = PostProcessor(mesh_file)

##################
# domain setup
##################
times = jnp.linspace(0.0, 1.0, 11)
domain = VariationalDomain(mesh_file, times, q_order=2)

##################
# physics setup
##################
dirichlet_bc_func = UniaxialTensionLinearRamp(
  final_displacement=1.0, length=1.0, direction='y', n_dimensions=3
)
model = NeoHookean(
  bulk_modulus=1000.0,
  shear_modulus=1.,
)
formulation = ThreeDimensional()
physics = SolidMechanics(model, formulation)
ics = [
]
dirichlet_bcs = [
  DirichletBC(component=0, nset_name="nset_3", sset_name="sset_3"),
  DirichletBC(component=1, nset_name="nset_3", sset_name="sset_3"),
  DirichletBC(component=2, nset_name="nset_3", sset_name="sset_3"),
  DirichletBC(component=0, nset_name="nset_5", sset_name="sset_5"),
  DirichletBC(component=1, nset_name="nset_5", sset_name="sset_5"),
  DirichletBC(component=2, nset_name="nset_5", sset_name="sset_5")
]
neumann_bcs = [
]

##################
# problem setup
##################
problem = ForwardProblem(domain, physics, ics, dirichlet_bcs, neumann_bcs)

##################
# ML setup
##################
loss_function = EnergyLoss()
params = Parameters(
  problem, key, 
  dirichlet_bc_func=dirichlet_bc_func,
  seperate_networks=False
)

##################
# train network
##################
opt = Adam(loss_function, learning_rate=1.0e-3, has_aux=True, clip_gradients=False)
opt_st = opt.init(params)
for epoch in range(0, 5000, 100):
  params, opt_st, losses = opt.run(params, opt_st, 100, problem)
  loss, aux = losses
  print(epoch + 100, loss[-1], flush=True)

##################
# post-processing
##################
pp.init(params, problem, 'output.e', 
  node_variables=[
    'field_values'
    # 'displacement',
    # 'internal_force'
  ], 
  element_variables=[
    # 'element_cauchy_stress',
    # 'element_displacement_gradient',
    # 'element_deformation_gradient',
    # 'element_invariants',
    # 'element_pk1_stress'
  ]
)
pp.write_outputs(params, problem)
pp.close()
