# Single precision is enough for this problem and is much faster:
#   pancax -i example_incompressible_2d.py -p single -v
from pancax import *
from pancax.networks.parameters import Parameters_v2

##################
# for reproducibility
##################
key = random.PRNGKey(10)
# key = random.split(key, 8) # comment this to not use an ensemble

##################
# file management
##################
mesh_file = find_mesh_file('mesh_quad4.g')
pp = PostProcessor(mesh_file, 'exodus')

##################
# domain setup
##################
times = jnp.linspace(0.0, 1.0, 11)
domain = VariationalDomain(mesh_file, times, q_order=2)
# domain = DeltaPINNDomain(mesh_file, times, n_eigen_values=20, q_order=2)

##################
# physics setup
##################
dirichlet_bc_func = UniaxialTensionLinearRamp(
  final_displacement=1.0, length=1.0, direction='y', n_dimensions=2
)
model = NeoHookean(
  bulk_modulus=1000.0,
  shear_modulus=1.,
)
physics = SolidMechanics(model, PlaneStrain())
# physics = SolidMechanics(model, PlaneStress())

dirichlet_bcs = [
  DirichletBC(component=0, nset_name="nset_1", sset_name="sset_1"),
  DirichletBC(component=1, function=lambda x, t: 1.0 * t, nset_name="nset_1", sset_name="sset_1"),
  DirichletBC(component=0, nset_name="nset_3", sset_name="sset_3"),
  DirichletBC(component=1, nset_name="nset_3", sset_name="sset_3"),
]

##################
# problem setup
##################
problem = ForwardProblem(domain, physics, dirichlet_bcs=dirichlet_bcs)

##################
# ML setup
##################
loss_function = EnergyLoss()
params = Parameters(
  problem, key, 
  dirichlet_bc_func=dirichlet_bc_func,
  seperate_networks=False
)
# To impose the BCs with distance functions instead, use the lines below with
# learning_rate=1.0e-4 and 10000 epochs. Starting at 1.0e-3 gives NaNs.
network = ResNet(3, 2, 50, 2, jax.nn.tanh, key)
params = Parameters_v2(key, problem, network)
print(params)

##################
# train network
##################
# opt = Adam(loss_function, learning_rate=1.0e-3, has_aux=True, clip_gradients=False)
opt = LBFGS(loss_function, has_aux=True)
opt_st = opt.init(params)

for epoch in range(0, 10000, 100):
  params, opt_st, losses = opt.run(params, opt_st, 100, problem)
  loss, aux = losses
  print(epoch + 100, loss[-1], flush=True)


# # now try planestress after pre-training
# physics = SolidMechanics(model, PlaneStress())
# problem = ForwardProblem(domain, physics, ics, dirichlet_bcs, neumann_bcs)
# params = eqx.tree_at(lambda x: x.physics, params, physics)

# opt = Adam(loss_function, learning_rate=1.0e-3, has_aux=True, clip_gradients=False)
# opt, opt_st = opt.init(params)

# for epoch in range(25000):
#   params, opt_st, loss = opt.step(params, opt_st, problem)
#   if epoch % 1 == 0:
#     print(epoch, flush=True)
#     print(loss, flush=True)

##################
# post-processing
##################
pp.init(params, problem, 'output.e', 
  node_variables=[
    'field_values',
    'internal_force'
  ], 
  element_variables=[
    'deformation_gradient',
    'I1_bar',
    'pk1_stress'
  ]
)
pp.write_outputs(params, problem)
pp.close()
