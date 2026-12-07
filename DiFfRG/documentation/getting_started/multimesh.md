# Several grids

Normally all FE functions of a model live on one mesh. Two situations call for more than one:

- **Different resolution.** One field needs a fine grid and another one does not, e.g. a potential
  u(ρ) with a sharp structure next to a smooth Yukawa coupling h(ρ). *Split* puts each field of one
  model on its own grid over the same field space.
- **Different field spaces.** Two models live on unrelated grids, possibly with different schemes,
  and only exchange extractors (e.g. a value at the other model's minimum) and variables.
  *Composite* couples them.

Both are thin front-ends of `MultiMesh::Assembler`, which hands the timesteppers one system made of
the dofs of all grids. They work with every timestepper and with snapshots. For now they are serial
only (`RectangularMeshSerial`), with fixed meshes (no adaptation).

## Split: one model on several grids

The model is written exactly as for a single grid. The discretization type assigns its FE functions
to grids, each with its own scheme and mesh:

```cpp
using Discretization = Split::Discretization<Model,
    Split::Grid<CG::Discretization, RectangularMeshSerial<1>, "u">,
    Split::Grid<CG::Discretization, RectangularMeshSerial<1>, "h">>;
using Assembler = Split::Assembler<Discretization>;

RectangularMeshSerial<1> mesh_u{Config::ConfigurationMesh<1>(MultiMesh::grid_config(config, "u"))};
RectangularMeshSerial<1> mesh_h{Config::ConfigurationMesh<1>(MultiMesh::grid_config(config, "h"))};
Discretization discretization(mesh_u, mesh_h, config);
Assembler assembler(discretization, model, config);
TimeStepperSUNDIALS_IDA<Assembler> time_stepper(config, assembler, data_out);

MultiMesh::FlowingVariables initial_condition(assembler);
initial_condition.interpolate();
time_stepper.run(initial_condition, 0., t_final);
```

Each grid reads its parameters from `/discretization`, overridden by `/discretization/grids/<label>`.
The label of a grid is the names of its fields joined by `_`:

```toml
[discretization]
fe_order = 3
[discretization.grid]            # every grid without an override, here "u"
x_grid = "0:1e-4:1e-2"
[discretization.grids.h]         # grid "h"
fe_order = 2
[discretization.grids.h.grid]
x_grid = "0:1e-3:1e-2"
```

**What each grid sees.** Every grid carries all fields of the model, but owns only some. The
equation of a field is assembled on the grid that owns it. There, the other fields are transferred
from the grid that owns them (`MultiMesh::l2_transfer`): projected in L2 onto this grid's finite
elements cell by cell, and averaged where cells share a dof. A field in the reading grid's space is
transferred exactly: the coarse h on a nested fine grid of the same or higher order is h itself. A
finer field is averaged over the cells of the reading grid, so the coarse grid sees u smoothed over
its cells. A field of cell averages (KT, or DG of order 0) is projected as its linear reconstruction,
with the central slopes between neighbouring cells, unlimited: a finer reading grid would otherwise
resolve the steps between the cells.

The jacobian includes the couplings between the grids exactly. Grid 0, the first one, locates the
EoM and computes the extractors, with all fields available.

**Skipping work.** The equations of the fields a grid does not own are not used. A model whose
`evaluate_batch` is expensive per component may skip component `c` if
`!out.requested_component(c)` (CG and DG grids request only their own fields).

**Output.** Grid 0 writes the main series (`/FE` in HDF5, `<run>.pvd`) with all fields at its
resolution, and the readouts. Every other grid writes its fields to the series named after its label
(HDF5 group `/<label>`, `<run>_<label>.pvd`); in Python, `get_fem_from_hdf5(file, series="h")` reads
it.

## Composite: models on unrelated grids

```cpp
const auto config_u = MultiMesh::grid_config(config, "mesons");
const auto config_v = MultiMesh::grid_config(config, "diquarks");
RectangularMeshSerial<1> mesh_u{Config::ConfigurationMesh<1>(config_u)};
RectangularMeshSerial<2> mesh_v{Config::ConfigurationMesh<2>(config_v)};
CG::Discretization<Mesons, RectangularMeshSerial<1>> discretization_u(mesh_u, config_u);
FV::Discretization<Diquarks, RectangularMeshSerial<2>> discretization_v(mesh_v, config_v);

Composite::Assembler assembler(config, Composite::part(discretization_u, mesons, "mesons"),
                               Composite::part(discretization_v, diquarks, "diquarks"));
MultiMesh::FlowingVariables initial_condition(assembler);
initial_condition.interpolate();
```

The grids may use different schemes (CG, DG, KT) and have different dimensions. Each grid's
parameters are again `MultiMesh::grid_config(config, label)`. All models declare the same
`ExtractorDescriptor` and `VariableDescriptor`. Each extractor is computed by the one model that names
it in

```cpp
static constexpr std::array owned_extractors{"sigma0"};
```

at that model's own EoM, and every model sees all of them in the `extractors` of its solution tuple.
Only the owning model's `extract` is called, so a model must not rely on state that `extract` sets as a
side effect; read the extractors from the tuple instead. The `dt_variables` of the first model
evolves the variables, and only its readouts are written; the `dt_variables` of the others are not
used. The model states in snapshots are prefixed with the grid labels.

## KT grids

KT grids work in both front-ends, with these points to keep in mind:

- On a KT grid, the fields it does not own get a wave-speed block of their own, so their fluxes do not
  enter the dissipation of the fields it owns. Split onto identical KT grids therefore reproduces the
  single KT grid only if the model's `wave_speed_blocks` already separate the fields of different grids.
- The ghost cells of all fields, also those owned by other grids, come from the model's
  `apply_boundary_stencil`.
- Other grids read a KT field through its unlimited linear reconstruction (see above), which overshoots
  next to a shock.
- KT neither differentiates its extractors nor its residual by them, as on a single grid, and computes
  all components.

LDG grids are not supported.
