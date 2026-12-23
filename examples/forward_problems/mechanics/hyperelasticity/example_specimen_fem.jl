# Meshes the specimen in mesh/specimen.geo and solves it with Cthonios. This is
# identical to the problem in example_specimen_energy.py and
# example_specimen_strong_form.py, and has to be run before them since it writes
# their mesh. The environment needs the packages below, and gmsh has to be
# installed.
#   julia --project=<environment> example_specimen_fem.jl
using ConstitutiveModels, Cthonios, FiniteElementContainers, TimerOutputs

const mesh_dir = joinpath(@__DIR__, "mesh")

function solve(mesh_file, output_file)
  physics = (; block_1 = SolidMechanics(PlaneStrain(), Hyperelastic(NeoHookean())))
  properties = Dict("block_1" => Dict{String, Any}(
    "density" => 1.0, "bulk modulus" => 10.0, "shear modulus" => 1.0
  ))
  fixed(x, t) = 0.0
  pull(x, t) = 2.4 * t
  dirichlet_bcs = [
    DirichletBC("displ_x", fixed; nodeset_name = "bottom"),
    DirichletBC("displ_y", fixed; nodeset_name = "bottom"),
    DirichletBC("displ_x", fixed; nodeset_name = "top"),
    DirichletBC("displ_y", pull; nodeset_name = "top"),
  ]
  sim = SingleDomainSimulation(
    QuasiStaticObjective, mesh_file, output_file, TimeStepper(0.0, 1.0, 5),
    physics, properties; dirichlet_bcs = dirichlet_bcs
  )
  o = Cthonios.get_objective(sim)
  u, p = Cthonios.get_unknowns_and_parameters(sim)
  timer = TimerOutput()
  solver = ImplicitSolver(
    TrustRegionSolver(o, u, p, timer),
    CholeskyPreconditioner(o, u, p, timer),
    TangentPredictor(o, u, p, Val{:gmres}(), timer);
    timer = timer
  )
  @time Cthonios.run!(solver, o, u, p, sim.mesh, output_file)
  residual = sqrt(sum(abs2, Cthonios.gradient(o, u, p)))
  println("$(length(u)) unknowns, |R| = $residual, energy = $(Cthonios.value(o, u, p))")
end

mktempdir() do dir
  # The refined mesh splits each triangle into 16. It has all the nodes of the
  # original mesh and the same boundary, so its solution can be compared there
  meshes = [joinpath(dir, "mesh_$n.msh") for n in 0:2]
  run(`gmsh -v 2 -2 $(joinpath(mesh_dir, "specimen_free.geo")) -o $(meshes[1])`)
  run(`gmsh -v 2 -refine $(meshes[1]) -o $(meshes[2])`)
  run(`gmsh -v 2 -refine $(meshes[2]) -o $(meshes[3])`)

  mesh_file = joinpath(mesh_dir, "specimen.g")
  FiniteElementContainers.write_to_file(
    UnstructuredMesh(meshes[1]), mesh_file; force = true
  )
  refined_file = joinpath(dir, "specimen_refined.g")
  FiniteElementContainers.write_to_file(UnstructuredMesh(meshes[3]), refined_file)

  solve(mesh_file, joinpath(@__DIR__, "output_specimen_fem.e"))
  solve(refined_file, joinpath(@__DIR__, "output_specimen_fem_refined.e"))
end
