# Compares the outputs of example_specimen_energy.py,
# example_specimen_strong_form.py and example_specimen_minibatch.py with those
# of example_specimen_fem.jl
#   pancax -i example_specimen_compare.py -v
from matplotlib.tri import Triangulation
from pancax import *
from pathlib import Path
from scipy.spatial import cKDTree
import matplotlib
import netCDF4 as nc
import numpy as np
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def read(file_name):
  with nc.Dataset(file_name) as f:
    f.set_auto_mask(False)
    names = [
      b''.join(n).decode().strip('\0 ') for n in f['name_nod_var'][:]
    ]
    coords = np.column_stack((f['coordx'][:], f['coordy'][:]))
    us = np.stack([
      f[f'vals_nod_var{names.index(n) + 1}'][:]
      for n in ('displ_x', 'displ_y')
    ], axis=-1)
    return coords, f['time_whole'][:], us


# used to get the energy of all solutions, interpolated on this mesh
problem = ForwardProblem(
  VariationalDomain(
    find_mesh_file('specimen.g'), jnp.linspace(0.0, 1.0, 6), q_order=2
  ),
  SolidMechanics(
    NeoHookean(bulk_modulus=10.0, shear_modulus=1.0), PlaneStrain()
  )
)
state = EnergyLoss().state_variable_init(problem)


@jax.jit
def energy(us):
  return problem.physics.potential_energy(
    problem.physics, problem.domain, 1.0, us, state, 0.2
  )[0]


def relative_error(us, reference):
  return np.linalg.norm(us - reference) / np.linalg.norm(reference)


coords, times, fem = read('output_specimen_fem.e')
assert np.allclose(coords, problem.coords)
coords_refined, _, refined = read('output_specimen_fem_refined.e')
distances, nodes = cKDTree(coords_refined).query(coords)
assert np.max(distances) < 1.e-8
refined = refined[:, nodes]

solutions = {'FEM': fem, 'FEM, refined': refined}
for name in ('energy', 'strong_form', 'minibatch'):
  if Path(f'output_specimen_{name}.e').is_file():
    xs, ts, us = read(f'output_specimen_{name}.e')
    assert np.allclose(xs, coords) and np.allclose(ts, times)
    solutions[f"PINN, {name.replace('_', ' ')}"] = us

print('Errors are relative L2 norms of displacements at all nodes and times')
print(
  f"{'':20s}{'vs FEM':>10s}{'vs refined':>12s}{'max [mm]':>10s}"
  f"{'energy':>10s}"
)
for name, us in solutions.items():
  print(
    f'{name:20s}{relative_error(us, fem):10.2%}'
    f'{relative_error(us, refined):12.2%}'
    f'{np.max(np.linalg.norm(us - refined, axis=-1)):10.4f}'
    f'{energy(jnp.asarray(us[-1])):10.5f}'
  )
print(
  'max is the largest error vs refined. The energy is that at t = 1 of the\n'
  'displacements interpolated on this mesh, where FEM has the lowest possible'
)

# vertical displacements and errors of each PINN
pinns = [name for name in solutions if name.startswith('PINN')]
fig, axes = plt.subplots(
  1, 1 + 2 * len(pinns), figsize=(3.2 * (1 + 2 * len(pinns)), 5.5),
  squeeze=False, layout='constrained'
)
triangles = np.asarray(problem.conns)
panels = [('FEM u_y [mm]', fem[-1], fem[-1][:, 1], 'viridis')]
errors = {
  name: np.linalg.norm(solutions[name][-1] - fem[-1], axis=1)
  for name in pinns
}
for name in pinns:
  us = solutions[name][-1]
  panels.append((f'{name}\nu_y [mm]', us, us[:, 1], 'viridis'))
  panels.append((f'{name}\n|error| vs FEM [mm]', us, errors[name], 'magma'))
for ax, (title, us, values, cmap) in zip(axes[0], panels):
  limits = dict(vmin=0.0, vmax=2.4) if cmap == 'viridis' else {}
  image = ax.tripcolor(
    Triangulation(*(coords + us).T, triangles), values,
    shading='gouraud', cmap=cmap, **limits
  )
  ax.set_aspect('equal')
  ax.axis('off')
  ax.set_title(title, fontsize=10)
  fig.colorbar(image, ax=ax, shrink=0.7)
fig.savefig('specimen_comparison.png', dpi=150)
