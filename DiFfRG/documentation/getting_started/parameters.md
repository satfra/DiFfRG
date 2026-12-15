# Parameter reference

Every key the library reads from the parameter file, with its default. Keys are addressed by their path, both in
C++ (`json.get_double("/timestepping/output_dt")`) and on the command line (`-sd /timestepping/output_dt=0.05`).
The `/physical` section belongs to the model and is not listed here.

A missing key falls back to its default. For keys marked *(warns)* the default is a poor guess for most flows, and
the run warns once when it uses it. `./app --generate-parameter-file` writes a `parameter.toml` containing the
commonly used keys at their defaults (`--gen-json` for JSON).

## Command line

| flag | effect |
| --- | --- |
| `-p <file>` | Parameter file. `.toml`/`.tml` is read as TOML, anything else as JSON. Default: `parameter.json`, else `parameter.toml`. |
| `-sd`, `-si`, `-sb`, `-ss` `<path>=<value>` | Override a double, integer, boolean or string parameter. An existing key keeps its type; a missing one is created with a warning. |
| `--generate-parameter-file`, `--gen-toml`, `--gen-json` | Write a default parameter file named like the parameter file and exit. An existing file is never replaced. |
| `--restart <snapshot.h5>` | Continue from a snapshot, taking the configuration from it; see [Snapshots](snapshots.md). Cannot be combined with `-p`. |
| `--snapshots-k <k1,k2,...>`, `--snapshots-t <t1,t2,...>`, `--stop-after-last-snapshot` | Set the snapshot schedule from the command line. |
| `--help` | Print the usage. |

## `/discretization`

| key | type | default | meaning |
| --- | --- | --- | --- |
| `fe_order` | uint | 3 *(warns)*; 0 for FV | Polynomial degree of the finite elements. |
| `overintegration` | uint | 0 | Extra quadrature points per direction in the assembly. |
| `output_subdivisions` | uint | 1 | Sub-cells per cell in the VTK output. |
| `threads` | uint | 0 | CPU threads for assembly and CPU integrators; 0 = automatic. See [CPU threads](mpi.md#cpu-threads) for what overrides it. |
| `EoM_abs_tol` | double | 1e-12 | Componentwise residual tolerance of the direct constrained EoM search. |
| `EoM_max_iter` | uint | 100 | Newton iterations per search seed; 0 returns the mesh vertex closest to the origin. |
| `EoM_patch_order` | uint | 0 | Optional FV local polynomial refinement: 0 off, 2 quadratic, 3 cubic. |
| `EoM_patch_radius` | double | 7 | Radius in local cell widths of the patch around each coarse root; supports cubic upper-side fits with the default buffer away from domain edges. |
| `EoM_patch_direction` | array | `[]` | Empty selects the upper side in every coordinate. A nonzero vector selects its positive half-plane. An all-zero vector selects a centred patch and requires `EoM_patch_skip_layers = 0`. |
| `EoM_patch_skip_layers` | uint | 1 | Exclusion buffer in local cell widths: applied separately in every coordinate for the default upper patch, or in the projected direction for an explicit nonzero vector. |
| `EoM_patch_parity` | array | `[]` | Rows are state components, columns coordinates: -1 odd, +1 even about zero, 0 unrestricted. Apply only known model symmetries. |
| `EoM_armijo_coefficient` | double | 1e-4 | Sufficient-decrease coefficient of the EoM line search, in (0, 1). |
| `EoM_max_backtracks` | uint | 20 | Step halvings allowed in the EoM line search. |

The direct EoM search supports rectangular field-space meshes. Assemblers obtain the physical search domain
from the mesh configuration, before any origin-centering extension below zero. Boundary detection uses a fixed
internal tolerance scaled to the domain width and coordinate roundoff. In the interior it solves all EoM components;
on an edge it solves the tangential components and checks the normal sign. FV/DG states use a continuous vector
readout reconstructed from the state components, retaining explicit coordinate-dependent source terms and numerical
curl. No scalar potential is reconstructed. Multiple candidates are ranked by direct line integrals of the EoM
from the physical lower corner to each candidate, split at cell interfaces. For a conservative field these are
potential differences; with curl this is a path convention, not a unique thermodynamic ordering. The sampled
search is not certified to find every root and throws
if it finds no locally admissible candidate. Residual tolerance is not an estimate of discretization error.

The optional FV refinement always fits exact polynomial cell averages to the FV values, independently for each
state component, then solves the same constrained EoM within
one cell width of the coarse root. It evaluates explicit source terms after fitting. It reduces polynomial degree
when the patch is underdetermined; an empty/unsupported patch or unsuccessful refinement leaves the coarse result.
FE data, including ordinary DG0, do not use this cell-average refinement. Assemblers identify FV data automatically.
Standalone `get_EoM_result` calls identify their source with `EoMDataKind`; the default is FE.
`EoMResult.local_fit` exposes the polynomial, per-component degrees and fit residuals. `EoMResult.hessian` contains
the symmetric derivative of the first field-space-dimension state components at `search_point`, from that same fit
(or the coarse vector readout when no fit is accepted), without a scalar-potential solve. This assumes those
components represent the potential gradient; model coordinate/source factors and wave-function normalization
must still be applied. Model extractors and readouts receive the standard FE value and derivative slots;
these use the assembler's reconstruction rather than the optional root-local fit. No extra potential slots
or automatic scalar potential output series are provided.

For a fully supported cubic fit, `hessian_fit_difference` compares it with a quadratic fit on the same patch. This
is a consistency indicator, not a certified error bound. By default, every vertex of a fitting cell must satisfy
`x[d] >= root[d] + h[d]` in every coordinate, where `h[d]` is the local root-cell width. This selects the upper
branch with one full cell width of separation in each coordinate. The radius restricts cell centres in the metric
scaled by these widths. A one-sided patch does not automatically detect arbitrary kinks; explicit directions
can select another physical branch.
When the coarse root is displaced from a kink, a positive `EoM_patch_skip_layers` can exclude the mixed cells;
increase `EoM_patch_radius` if necessary to retain enough independent samples beyond that buffer.

For example, two raw gradient components that are respectively odd/even and even/odd in two coordinates can use:

```json
"EoM_patch_order": 3,
"EoM_patch_parity": [[-1, 1], [1, -1]]
```

These entries belong under `discretization`. The parity is imposed on the raw state, before explicit-breaking
terms in `Model::EoM`; it does not impose zero curl. Continuous FE evaluation remains native.

### `/discretization/grid`

| key | type | default | meaning |
| --- | --- | --- | --- |
| `x_grid` | string | *(warns)* | Cells along axis 0: comma-separated blocks `start:step:stop`, e.g. `"0:1e-4:1e-2, 1e-2:1e-3:1"`. |
| `y_grid`, `z_grid` | string | *(warns)* | The same for axes 1 and 2; only read in 2D / 3D. |
| `refine` | uint | 0 | Global refinements of the initial mesh. |

### `/discretization/adaptivity`

Only used if `main` passes an `HAdaptivity` to the timestepper (see [Tutorial 7](../tutorials/tut7.md)).

| key | type | default | meaning |
| --- | --- | --- | --- |
| `start_adapt_at` | double | 0 | RG time of the first adaptation. |
| `adapt_dt` | double | 0.2 | RG time between adaptations. |
| `level` | uint | 0 | Maximum refinement level of a cell, counted from the coarse grid (so with `grid/refine` = r, only `level` > r refines); 0 disables adaptation. Cells are coarsened down to the coarse grid, also below `grid/refine`. |
| `indicator` | string | `"auto"` | `"curvature"`: $h_K^2\,\lvert\partial^2 u\rvert/(\max u - \min u)$ per cell, about 8 times the relative resolution error; `"model"`: the model's `cell_indicator`/`face_indicator`; `"auto"`: the model's if it defines one, else curvature. |
| `predict` | bool | true | Add each cell's indicator growth since the previous adaptation, so that forming structures are refined one adaptation earlier. |
| `marking` | string | `"tolerance"` | `"tolerance"`: refine cells above `tolerance`, coarsen below `coarsen_tolerance`; `"fraction"`: refine/coarsen fixed fractions of the total indicator at every adaptation. |
| `tolerance` | double | 3e-4 | `"tolerance"`: refine cells with a larger indicator. |
| `coarsen_tolerance` | double | `tolerance` / 8 | `"tolerance"`: coarsen cells with a smaller indicator. |
| `refine_percent` | double | 0.1 | `"fraction"`: fraction of the total indicator whose cells are refined. |
| `coarsen_percent` | double | 0.05 | `"fraction"`: fraction of the total indicator whose cells are coarsened. |
| `coarsen_buffer` | uint | 2 | Layers of cells around a refined cell that are not coarsened. |
| `coarsen_age` | uint | 10 | Cells created by the last that many mesh changes are not coarsened. |

### `/discretization/batched`

| key | type | default | meaning |
| --- | --- | --- | --- |
| `max_stacked_points` | uint | ≈ 256 MB of AD data (FEM), 16 MB (KT) | Points per stacked evaluation when computing Jacobians with `evaluate_batch`, see [Tutorial 6](../tutorials/tut6.md). |

## `/timestepping`

| key | type | default | meaning |
| --- | --- | --- | --- |
| `output_dt` | double | 0.1 | RG-time interval between output frames. |
| `final_time` | double | — | Not read by the library; by convention the end time applications pass to `run()`. |
| `timeout_minutes` | uint | 0 | Wall-time limit in minutes, counted from `DiFfRG::Init`; 0 disables it. When it is exceeded, the run is aborted on all ranks without writing a final snapshot. |

### `/timestepping/implicit`

Read by IDA, ESDIRK and the FE part of the IDA hybrids.

| key | type | default | meaning |
| --- | --- | --- | --- |
| `abs_tol` | double | 1e-13 *(warns)* | Absolute local error tolerance. |
| `rel_tol` | double | 1e-7 *(warns)* | Relative local error tolerance. |
| `dt` | double | 1e-4 | Initial step. |
| `minimal_dt` | double | 1e-14 | Smallest step. IDA: a stepper stuck below it aborts the run; ESDIRK: steps of this size are accepted regardless of the error estimate and Newton convergence, but 10 such steps in a row abort the run (unless `minimal_dt` = `maximal_dt` fixes the step). |
| `maximal_dt` | double | 1 | Largest step. |
| `max_non_linear_iterations` | uint | 3 | Newton iterations per IDA step attempt. |
| `iterative_refinement` | bool | true | Refine every `UMFPack` solve iteratively (not ESDIRK). |
| `esdirk_method` | string | `esdirk4` | ESDIRK: `euler`, `trbdf2`, `esdirk4` or `esdirk5`. |
| `local_tolerance_refresh` | double | 4 | For models with per-dof tolerances: IDA adopts new tolerances when one would be tighter or looser than the current one by more than this factor. |
| `jacobian_diagnostics` | bool | false | Write `<run>_jacobian_diagnostics.csv`, see [Output](output.md#diagnostics). |

Debugging aids for IDA, all off by default: `ida_callback_trace` (print every failed callback at verbosity ≥ 5,
with `ida_callback_trace_min_t`, `ida_callback_trace_max_lines`, `ida_callback_trace_successes`) and
`ida_error_dof_diagnostics` (report the `ida_error_dof_diagnostics_top_n` dofs with the largest error on rejected
steps).

### `/timestepping/explicit`

Read by the explicit steppers and the variable part of the hybrids (IDA + Boost, ESDIRK).

| key | type | default | meaning |
| --- | --- | --- | --- |
| `dt` | double | 0.01 *(warns)* | Fixed-step steppers: the step. BoostRK and ESDIRK's `rk45`/`rk78`: the initial step. ABM: the largest step. |
| `minimal_dt` | double | 1e-16 | Smallest step of the ABM error control (BoostABM, IDA + ABM, ESDIRK with `abm`). |
| `maximal_dt` | double | 1e16 | Largest explicit step. |
| `abs_tol` | double | 1e-3 *(warns)* | Absolute local error tolerance. |
| `rel_tol` | double | 1e-3 *(warns)* | Relative local error tolerance. |
| `error_control` | bool | true | ABM, ESDIRK: adapt the step to the tolerances; `false` uses `dt` throughout. |
| `detect_stuck` | bool | true | BoostRK: abort when the step size collapses. |
| `method` | string | `abm` | ESDIRK: explicit method for the variables, `abm`, `rk45` or `rk78`. |
| `coupling` | string | `half_step_ahead` | Hybrids: how far the variables run ahead of the FE solution, `trailing`, `half_step_ahead` or `lookahead` (IDA + ABM only). IDA + RK only supports, and defaults to, `trailing`. |

Every stepper that reads this section throws unless `minimal_dt <= dt <= maximal_dt` in it.

### `/timestepping/snapshots`

See [Snapshots and restarts](snapshots.md).

| key | type | default | meaning |
| --- | --- | --- | --- |
| `k` | list of doubles | none | RG scales at which to write snapshots; needs `/physical/Lambda`. |
| `t` | list of doubles | none | RG times at which to write snapshots. |
| `snap_to_output_grid` | bool | true | Move snapshots onto the nearest output time. |
| `stop_after_last` | bool | false | End the run after the last snapshot. |

## `/integration`

Read by the momentum integrators when they are constructed.

| key | type | default | meaning |
| --- | --- | --- | --- |
| `x_order` | uint | 32 *(warns)* | Quadrature order of the radial loop-momentum integral. |
| `cos1_order`, `cos2_order`, `phi_order` | uint | 8 *(warns)* | Quadrature orders of the angular integrals, for integrators that have them. |
| `x_extent_tolerance` | double | 1e-5 *(warns)* | Relative tolerance for choosing the upper end of the radial integral, beyond which the regulator insertion is negligible. |
| `jacobian_quadrature_factor` | double | 0.8 | Factor on all orders for the AD (Jacobian) evaluations. |
| `vacuum_quad_size` | uint | 64 | Size of the frequency quadrature in vacuum integrals, and of the integrated tail of the hybrid rule. |
| `matsubara_precision_factor` | double | 1 | Accuracy factor for numerical Matsubara sums: multiplies the reach of the Monien rule and the number of exactly summed modes of the hybrid rule. |
| `min_matsubara_size`, `max_matsubara_size` | uint | 8, 128 | Bounds on the number of frequency nodes. Beyond `max_matsubara_size` the sum is replaced by the T = 0 integral if the summand's lightest scale (`set_light_E()`, default k) is at least 30 T, and otherwise by the hybrid rule: the lowest modes summed exactly, the rest integrated. |
| `force_exact_matsubara_sum` | bool | kernel's choice | Allow (`true`) or forbid (`false`) the exact frequency sum, overriding the generated kernel. |
| `matsubara_extent_margin` | double | 1 | Factor on the frequency cutoff of the exact sum. |
| `map_quantum`, `map_verbose` | double, bool | 0, false | Distribution of `map()` over MPI ranks, see [MPI](mpi.md). |

Lattice integrators additionally read `/integration/lattice/{N_t, N_s, a_t, a_s}` (required) and, for kernels with a
regulator window, `/integration/lattice/x_extent_tolerance` (default 1e-10; see `IntegratorLat`).

## `/output`

See [Output](output.md).

| key | type | default | meaning |
| --- | --- | --- | --- |
| `folder` | string | `"./"` | Directory of all output. |
| `name` | string | `"output"` | Prefix of all output files. |
| `field_directory` | string | value of `name` | Subdirectory of `folder` for the VTK frames. |
| `vtk` | bool | true | Write VTK output. |
| `hdf5` | bool | true | Write HDF5 output. |
| `json` | bool | false | Also write `<name>.log.json` with the parameters when HDF5 is on. |
| `verbosity` | int | 0 | Console progress, 0–5, see [Output](output.md#verbosity). |
| `log_level` | int | 2 | Lowest severity written to `<name>.log`: 0 trace, 1 debug, 2 info, 3 warn, 4 error. |
| `max_pending_frames` | uint | 2 | VTK frames that may be queued for writing. |
| `log_queue_size` | uint | 8192 | Capacity of the asynchronous log queue. |

## Environment variables

| variable | meaning |
| --- | --- |
| `DiFfRG_NUM_THREADS` | CPU thread count; overrides everything else, see [CPU threads](mpi.md#cpu-threads). |
| `DIFFRG_MAP_VERBOSE`, `DIFFRG_MAP_QUANTUM`, `DIFFRG_MAP_VERIFY_EVERY` | Distribution of `map()` over MPI ranks, see [MPI](mpi.md). |

## Ignored keys

`/discretization/mesh_workers`, `/discretization/batch_size` and `/discretization/kokkos_threads` are no longer
used; the run warns if it finds them. A `/restart` section in a parameter file is an error: use `--restart`.
