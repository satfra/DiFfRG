# Changelog

## Version 2.0

Upgrading from 1.1: derivations need FunKit and generated flows must be regenerated; application code needs the
changes listed under "Breaking".

### Breaking

- Momentum integration runs on Kokkos. The CUDA/OpenACC/QMC integrators are replaced by quadrature integrators for
  vacuum, finite T and the lattice (`physics/integration/`), templated on the execution space (`TBB_exec`,
  `GPU_exec`, `KokkosHost_exec`).
- Interpolators (`LinearInterpolator1D/2D/3D/ND`, new `SplineInterpolator1D[Stack]`) hold their data on host and
  device and evaluate on either side. The CUDA texture interpolators `TexLinearInterpolator*` are removed.
- Applications call `DiFfRG::Init(argc, argv)` first; it owns MPI and Kokkos and returns the `ConfigurationHelper`.
  `OutputSession<Assembler>` replaces `DataOutput<dim, VectorType>`.
- Each type of the simulation chain is parametrised by the previous one:
  `CG::Discretization<Model, RectangularMesh<dim>>`, `CG::Assembler<Discretization>`,
  `TimeStepperSUNDIALS_IDA<Assembler>`.
- Assemblers evaluate the model in batches (`evaluate_batch`). The default forwards to the per-point `flux`/`source`,
  so most models need no change. Removed: the dDG assembler (use `DG`), `def::AD_dual` and the per-point AD jacobian
  classes (`def::AD`, `def::FE_AD` remain). `/discretization/batch_size` is ignored.
- The Mathematica package derives flows with FunKit instead of QMeS and does not load without it.
- IDA enforces `/timestepping/implicit/minimal_dt` and `maximal_dt`. Use `minimal_dt` <= 1e-8, or IDA can fail at
  t = 0.
- With HDF5 output on, `<name>.log.json` is no longer written (the configuration is in the file's `/config` group);
  `/output/json = true` brings it back.
- Custom timesteppers override `run_segment(ic, t_start, t_stop)` instead of `run()`.
- Removed `TimeStepperTRBDF2` and `TimeStepperImplicitEuler`: use `TimeStepperESDIRK` with
  `/timestepping/implicit/esdirk_method` = `trbdf2` or `euler` (or the default `esdirk4`).
- Removed `TimeStepperSUNDIALS_ARKode`, `TimeStepperSUNDIALS_IDA_ARKode`, the hand-written `FlowEquations` helpers
  (use generated flows), `string_to_double_array` (use `common/csv.hh`) and the `rapidcsv` dependency.
- `build.sh` is replaced by `install_diffrg.sh`.
- `IntegratorLat`: the `q0_symmetric` constructor argument and `/integration/lattice/q0_symmetric` are removed. A kernel
  declares its symmetries as traits (`lattice_even`, `lattice_antiperiodic`, `lattice_permutation_blocks`,
  `lattice_regulated`), which `MakeKernel` emits (option `"LatticeSymmetries"`, `"KernelTraits"`).

### Added

- MPI: FEM and FV flows are distributed over ranks (PETSc linear algebra, `RectangularMeshSerial`/`Parallel`; LDG is
  serial only), momentum integrals over ranks and GPUs.
- `TimeStepperESDIRK`: adaptive ESDIRK methods (`euler`, `trbdf2`, `esdirk4`, `esdirk5`), variables integrated
  explicitly. More robust than IDA at loose tolerances; IDA stays faster on stiff flows.
- Snapshots and restarts: `/timestepping/snapshots/{k,t}` save the full state, `--restart <file>` continues from it,
  e.g. for scans in T and μ (`documentation/getting_started/snapshots.md`).
- Fields on several grids (`discretization/multimesh/`): `Split` puts the fields of one model on separate meshes,
  `Composite` couples models on unrelated meshes.
- HDF5 output (`<name>.h5`) with the configuration in `/config`, `finished`/`crashed` attributes, and additional field
  series (`frame.fields("name")`).
- TOML parameter files, next to JSON.
- Structured progress output, chosen by `/output/verbosity` (0-5).
- `map_points()` on the quadrature integrators: one integral at many points in one launch (Tutorial 6).
- Codegen: kernel body groups (large kernels compile up to 5x faster), hoisting of loop-invariant kernel parts,
  `"MapPoints"` wrappers, `kernel()` body in its own `kernel_impl.hh` (faster builds). `MakeKernel` rejects unknown
  options.
- `/timestepping/explicit/error_control` (default on): adaptive step size for the ABM stepper of the variables.
- `/timestepping/explicit/coupling` (`trailing`, `half_step_ahead` (default), `lookahead`): how far the variables
  run ahead of the FE part in the hybrid steppers.
- `EoM(x, u, variables)`; `/discretization/EoM_cache_per_time` reuses the EoM location within one time step.
- Model traits `use_derivatives`, `use_hessians`, `use_diffusion_flux` to skip unneeded work.
- FV: recovery of a continuous mass Hessian at nonanalytic points
  (`/discretization/raw_potential_recover_mass_hessian`).
- `FocusedLogCoordinates1D`, `FocusedRootCoordinates1D`: grids clustered around a point (the latter is cheaper to
  invert on GPUs).
- `/timestepping/implicit/jacobian_diagnostics`, `/discretization/batched/max_stacked_points`, compile definition
  `DIFFRG_MATSUBARA_SIGN_LOOP` (halves the code of finite-T kernels).
- Installation: `install_diffrg.sh` wizard, pre-built dependency bundles (`install-diffrg-deps.sh`; Linux x86-64-v3
  CPU, CUDA (sm_70+) and Open MPI variants, experimental macOS arm64), `-DDiFfRG_CUDA_ARCH`, `-DMARCH`.
- Lattice momentum sums (`IntegratorLat`, d = 1-4): antiperiodic axes, exact symmetry orbits, a regulator window
  (`/integration/lattice/x_extent_tolerance`), `map_points()` and kernel groups; 10-1000x faster for batched work.
  Examples `QuarkMesonLatticeLPA` and `QuarkMesonLatticeLPAprime` (the quark-meson model on a 4D lattice with SLAC
  quarks), `ONLatticeLPA` and `ONLatticeLPAprime` (the O(N) model on a 4D lattice, KT, with an external field).
- Tutorial 9 (NumTracer kernels). The documentation is one Sphinx site.

### Changed

- CPU parallelism is TBB only (Kokkos host space: `Serial`; `-DKOKKOS_THREADS=ON` restores Kokkos threads). The
  thread count comes from `DiFfRG_NUM_THREADS` > scheduler allocation (affinity mask, SLURM) >
  `/discretization/threads` > `OMP_`/`DEAL_II_`/`KOKKOS_NUM_THREADS`, with a warning on conflicts.
- One CSV dialect for C++, Python and Julia (`common/csv.hh`): comments and blank lines skipped, non-numbers read as
  NaN, locale-independent.
- Faster EoM search, extractors and UMFPACK refactorization.
- KT: the extractors come from a cubic fit to the 4^d cells around the extractor point, smooth as it moves across
  cells (was the cell's limited slope and 3-point curvature, which jump there and slowed IDA down several-fold in
  LPA' flows). Readouts are unchanged.
- The quadrature inventory goes into the run log instead of `<name>_quadrature.log`.
- The Python package lives in `DiFfRG/python` and is pip-installable.
- Requires GCC >= 12 (as nvcc host compiler: not GCC 13).

### Fixed

- Finite-T Matsubara sums beyond `max_matsubara_size` lost the thermal contribution of light modes
  (k << T << `typical_E`). New: `set_light_E()` and a hybrid sum/integral rule.
- Starting at `t_start > 0` works with every stepper; explicit steppers end exactly at `t_stop`.
- `HAdaptivity` read an uninitialised value before its first adaptation.
- `DiFfRG.phasediagram.get_command` without a folder did not set the output name.

## Version 1.1.0

### Changed

- Fully rebuilt build system as a CMake superbuild. Git submodules and the `external/` build scripts are gone; dependencies are now orchestrated by the top-level `CMakeLists.txt` via CPM/`ExternalProject`.
- Boost (>= 1.80), TBB (>= 2021) and SUNDIALS (>= 5.4.0) now use a compatible system copy automatically if found, otherwise build the bundled one. Controllable via `build.sh -b/-t/-s <prefix>` (or `-DBOOST_DIR`/`-DTBB_DIR`/`-DSUNDIALS_DIR`) and the `BUILD_BOOST`/`BUILD_TBB`/`BUILD_SUNDIALS` env vars.
- Compiler is selected via `CC`/`CXX`/`FC` and propagated to all dependencies.
- `build.sh` now auto-detects a sensible `-j` thread count and gains `-f` (full, non-interactive build).
- `doxygen-awesome-css` is vendored directly instead of being a submodule.

### Added

- Containers (Debian 13, Fedora 41, Rocky Linux 9, Ubuntu 24.04) and scripts to cross-test the build on other environments.

### Fixed

- Forgotten dependency on CPM source data caused by accidentally `INTERFACE` include directories.
- Attempted assignment to a `const` member inside a copy constructor.

## Version 1.0.1

### Fixed

- There was a bug with TaskFlow internally in deal.ii. Fixed for now by simply disabling taskflow in deal.ii.
- deal.ii changed its interface for dealii::SolutionTransfer. Adapted the corresponding methods.

### Changed

- The FlowingVariables classes are now in separate namespaces. For finite elements, use DiFfRG::FE::FlowingVariables, for pure variable systems use DiFfRG::FlowingVariables.
