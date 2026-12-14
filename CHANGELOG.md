# Changelog

## Version 2.0

### Changed

- The pre-built CUDA dependency bundle is built for sm_70 (Volta) instead of sm_75, so it also runs on V100s.
  This only affects the bundle's own Kokkos and deal.II kernels; DiFfRG and applications are still compiled for
  the GPU in use via `DiFfRG_CUDA_ARCH`. The installer offers Volta, which needs a CUDA 12 toolkit (CUDA 13
  dropped it).
- **Breaking:** every assembler (CG, DG, LDG, KT-FV) evaluates the model in batches: it gathers the
  solution at all quadrature points (or face traces), calls the model's `evaluate_batch(out, batch)` once for
  all of them, and scatters the results; no `MeshWorker::mesh_loop` remains. The default `evaluate_batch` calls
  the per-point `flux`, `source` and `diffusion_flux` in a parallel loop, so a model that does not override it
  keeps working. A model that overrides it evaluates its momentum integrals for all points with one
  `map_points()` call, on the CPU or the GPU (Tutorial 6). Jacobians of a `def::AD` model are the forward AD of
  `evaluate_batch`, with all seed directions stacked into one batch.
  **Migration:** none for most models. Changes a model can notice:
  - The dDG assembler is removed: DG now hands the model the same inputs as CG. CG and DG drop `"fe_hessians"`
    (and `"fe_derivatives"`) when the model declares `use_hessians = false`
    (`use_derivatives = false`); reading an absent entry does not compile (`tuple_has<name, Solution>`
    tests for one). **Migration:** replace `dDG::Assembler` by `DG::Assembler`; a DG model that reads only the
    values should declare `static constexpr bool use_derivatives = false`, otherwise its jacobian
    carries unused derivative seeds.
  - `def::AD_dual` is removed, and with it the per-point AD jacobian classes (`def::ADjacobian_flux`,
    `_source`, `_flux_source`, `_numflux`, `_boundary_numflux`). `def::AD` and `def::FE_AD` keep working; a
    model with hand-written per-point jacobians and without `def::AD` is evaluated per point as before.
  - `/discretization/mesh_workers` and `/discretization/batch_size` are ignored, with a warning.
  - `ldg_flux_source_batch<k>` is named `ldg_evaluate_batch<k>`.
- **Added:** `map_points(dest, args...)` on the vacuum and finite-temperature quadrature integrators: the
  integral at `dest.size()` points in one launch, each argument either shared or one value per point (a
  `PointSpan` or `std::vector`). Rank-local, unlike `map()`. `MakeKernel[..., "MapPoints" -> True]` emits the
  wrappers (`CT_map_points.cc`, `AD_map_points.cc`).
- A generated flow keeps the body of `kernel()` in `kernel_impl.hh`, which only the sources that evaluate the kernel
  include (`src/CT_*.cc`, `src/AD_*.cc`). `kernel.hh` still holds the complete kernel class, with `kernel()` declared,
  so `<Name>.hh`, `src/constructor.cc` and everything that includes the flows no longer compile the integrand. The
  declaration returns a group's `MultiValue`, or the `"ComputeType"` with the `Integrator_p2` and `Integrator_fT_p2`
  integrators, which convert the kernel value to it anyway; otherwise (`IntegratorLat`, `Integrator_fT`, `auto`
  parameters as with AD) it stays `auto`. **Migration:** regenerate the flows, NumTracer flows with a NumTracer that
  writes the same layout. A script that replaces a flow's `kernel.hh` by a class with the bodies inside must split it
  with `SplitKernelHeader` (from the package of `MakeKernel`), or the build fails with `kernel()` defined twice.
- **Added:** kernel body groups for kernels that otherwise take too long or too much memory to compile.
  `MakeKernel` writes a large body as groups of about 600 kB of statements, non-inlined member function templates of
  a struct that `kernel.hh` declares in the class, so that nvcc optimises several functions instead of one. The
  default, `"KernelBodyGroups" -> Automatic`, groups bodies above 2 MB; `True` groups every body, `False` none. A
  3.7 MB kernel then compiles in 5.4 instead of 27 CPU minutes, with 6.3 instead of 10.1 GB. A group does not reuse
  what other groups computed: grouped finite-temperature kernels run 5-8% slower on V100/A100/A30/H100; Yang-Mills
  kernels, whose spills become short-range, run between 15% faster and 2% slower. Below 2 MB grouping saves no
  compile time. A body that fits one group stays one function. Threshold and group size are options of
  `SplitKernelHeader`; NumTracer takes all three from `SetOptions[SplitKernelHeader, ...]`.
- **Added:** `/discretization/batched/max_stacked_points` bounds the points of one stacked AD evaluation.
- **Added:** hoisted finite-temperature kernels. A kernel that also provides `pre()`/`post()` and a `pre_reads`
  mask (`kernel_has_pre`, emitted by NumTracer with `"Hoist" -> True`) has the part of its integrand that depends
  only on the radial momentum, the frequency and the shared arguments evaluated once per (radial node, frequency
  node) instead of at every quadrature point: in `map()`, `get()` and `map_points()` of `QuadratureIntegrator_fT`.
  The table is reused across calls while its inputs are unchanged (`set_pre_table_reuse`). Same results; on
  QuarkMeson full_p `-25..-30 %` on the momentum-grid maps and `5..14x` on the potential's `map_points()`.
- **Added:** hoisted vacuum kernels. `QuadratureIntegrator` (and through it `Integrator_p2`, `_p2_1ang`,
  `_p2_4D_2ang`, `_p2_4D_3ang`) evaluates the `pre()` of a `kernel_has_pre` kernel once per node of the first
  integration variable, in `get()`, `map()` and `map_points()` on Kokkos execution spaces; `set_hoist(false)`
  turns it off. `kernel_has_pre` and the pre() table now live in `physics/integration/hoist.hh`, shared with
  `QuadratureIntegrator_fT`.
- **Added:** `FocusedRootCoordinates1D(N, start, stop, center, root_depth)`, a grid clustered around `center` like
  `FocusedLogCoordinates1D`, uniform in \(t = r/(1+r)\), \(r = (y/\text{center})^{2^{-m}}\). Its inverse map takes
  m square roots and one division instead of two logarithms and a square root, so a lookup on it is cheaper on
  GPUs (FP64, RTX 4070: radial transform 4.6-7x, spline-stack lookup 2.3-2.7x; the finite-T QuarkMeson map
  kernels 16-29% faster). Aliases `FocusedRootCoordinates`, `FocusedRootLin[Lin][Periodic]Coordinates`,
  `FocusedRoot{Bosonic,Fermionic}Coordinates1DFiniteT`.
- **Added:** a model's `EoM` may take the variables as a third argument, `EoM(x, u, variables)`, e.g. for an
  explicit-breaking term rescaled by a flowing \(Z\). The assemblers then hand it the variables of the state they
  assemble or write out; before, such a model had to cache them in mutable state from `extract()`, which runs
  after the EoM search, so its EoM lagged one call behind. The EoM functions given to `readouts_multiple` may
  take them as well. `AbstractAssembler::needs_restart` takes the variables as a third argument.
- **Added:** `/discretization/EoM_cache_per_time` (default `false`). When set, the assemblers locate the EoM and
  the extractor point once per time passed to `set_time()` and reuse them for all further residuals and jacobians
  at that time (e.g. the Newton iterations of one implicit step); the extractors are still read from each state.
  A new time, `reinit()`, a restart requested by `needs_restart` and loading a model state search afresh.
- The EoM search and the extractor sample are faster, with the same results. Point location and candidate ranking
  use an R-tree of the cell boxes (1D: the cells in order) instead of deal.II's linear-time searches, at a cost
  independent of the grading (a 1D KT residual with 16k cells: EoM search 1.1 s -> 2 ms); with the default model
  EoM (u_0) the candidate search skips Q1 cells in which u_0 has no zero; the ranking integrals run in parallel and
  share their pieces in 1D (equal up to roundoff); the averaged readout of a DG state of degree >= 1 and the cells,
  centres and order of the extractor sample are kept with the mesh, and DG0/FV sample values are read from the
  dofs. Extract of a 1D KT residual with an `extractor_point` on a strongly graded 16k-cell grid: 4.7 ms -> 1.3 ms
  (CG Q1 8.1 -> 1.4 ms, DG Q1 12.3 -> 2.6 ms).
- **Added:** FE functions on several grids (`discretization/multimesh/`, documentation page "Several grids").
  `Split::Discretization`/`Split::Assembler` put the fields of one unchanged model on grids of their own, e.g. u on
  a fine and h on a coarse mesh, each with its own scheme (CG, DG, KT); a field is read on another grid as its
  cell-wise L2 projection onto that grid (a KT field: of its linear reconstruction), and the jacobian couples the
  grids exactly. On a KT grid, the fields of other grids get a wave-speed block of their own.
  `Composite::Assembler` couples models on unrelated grids through shared extractors (`owned_extractors`) and
  variables. Both build on
  `MultiMesh::Assembler`, which works with every timestepper and with snapshots (serial, fixed meshes); the grids
  may differ in dimension. Supporting changes: `BatchOutput::requested_component(c)` tells a model which
  components the assembler reads; `SnapshotSpatialState::parts` holds the states of further grids (optional
  `grids` group in the snapshot file); `OutputFrame::fields<d>(name)` writes a field series on a mesh of another
  dimension than the session's; the Python FE readers (`get_fem_from_hdf5`, ...) take a `series` argument.
- **Added:** interpolator `update()` with unchanged spline data returns without rebuilding or copying, and every
  data change advances a process-wide epoch (`physics/interpolation/data_epoch.hh`).
- **Added:** compile definition `DIFFRG_MATSUBARA_SIGN_LOOP` evaluates the +-frequency pair as a loop, halving the
  code of finite-temperature kernels (for instruction-fetch-bound GPUs; off by default).
- **Added:** Tutorial 9, momentum-dependent flows with NumTracer: installing NumTracer, `MakeNTKernelDiFfRG` and
  `MakeNTKernelGroupDiFfRG`, and the codegen options for speed (kernel groups, `"SharedGrids"`, hoisting,
  `"PointArguments"`), with a benchmark of each.
- The four assemblers share one implementation of the EoM search, extractors, readouts, variables, constraints,
  mass matrix and timings (`internal::AssemblerCore`). Visible changes: the KT readouts see the unlimited
  3-point `"fe_hessians"` the KT extractors already saw (they were zero); KT reports the variables' residual time
  and `jac eval` in its summary; `reinit()` forgets the EoM and extractor cells of the previous mesh; LDG agrees
  on an extractor-cell change across ranks as CG and DG do.
- The batched assemblers report the wall time of their stages (`residual_phase_times()`,
  `jacobian_phase_times()`, an `AssemblyPhaseTimes`: extract, gather, evaluate, scatter).
- **Breaking** for custom timesteppers: `AbstractTimestepper::run(ic, t_start, t_stop)` is now a
  non-virtual driver (it implements snapshots and restarts), and the time stepping itself moves to
  the pure virtual `run_segment(ic, t_start, t_stop)`, which must return the accepted state at
  exactly `t_stop`. **Migration:** rename the `run(AbstractFlowingVariables&, ...)` override to
  `run_segment` and add `using Base::run;` if the class declares other `run` overloads. Calling
  `time_stepper.run(...)` is unchanged.
- `OutputSession::write_frame` drops a frame whose time equals that of the previous frame, so a
  flow split into segments does not write its boundary frames twice.
- CSV reading and writing are unified in `DiFfRG/common/csv.hh`, which documents the one dialect
  DiFfRG uses and which `CsvOutput`, `CSVReader` and `ExternalDataInterpolator` all go through. The
  Julia and Python analysis readers follow the same rules, so a file written by a run loads
  identically in all three languages: `#` comment lines and blank lines are skipped, a cell that is
  not a finite number reads back as `NaN` instead of raising, rows whose field count does not match
  the header are skipped, and quoted header names, CRLF endings and a UTF-8 BOM are accepted.
  Numbers are parsed with `std::from_chars`, so read-in no longer depends on the global locale.
- **Removed:** the third-party `rapidcsv` dependency, together with the CPM fetch that installed it
  into the bundle. It was also the last third-party header in the public include path pulled in by
  `csv_reader.hh`, so every translation unit including `DiFfRG.hh` compiles less.
- **Removed:** `string_to_double_array` from `DiFfRG/common/utils.hh`, a fourth ad-hoc CSV line
  parser with no callers. Use `split_csv_line` and `parse_csv_cell` from `DiFfRG/common/csv.hh`.
- **Breaking:** the application-facing discretization, assembler, timestepper and output-session
  types are keyed on one another instead of repeating the linear algebra:
  `CG::Discretization<Model, RectangularMesh<dim>>`, `CG::Assembler<Discretization>`,
  `TimeStepperSUNDIALS_IDA<Assembler>`, `OutputSession<Assembler>`. The spelled-out parameter
  lists live on the `_impl` classes, whose instantiations stay closed in the library.
  **Migration:** collapse the aliases, e.g.
  `TimeStepperSUNDIALS_IDA<VectorType, SparseMatrixType, dim, UMFPack>` becomes
  `TimeStepperSUNDIALS_IDA<Assembler>`; `OutputSession<dim, VectorType>` becomes
  `OutputSession<Assembler>` (anything exposing `dim` and `VectorType` works, e.g. the
  discretization).
- Every progress line of the run reporter carries a `wall=` column with the total wall time elapsed
  in the run, restoring the cumulative timing that the old `calc_t` column reported.
- The `QuadratureProvider`'s quadrature inventory is written into the run log, `<output name>.log`, rather than into a
  separate `<output name>_quadrature.log`.
- **Breaking:** Kokkos' host execution space is now `Kokkos::Serial`. DiFfRG's CPU parallelism is
  TBB -- the assemblers' loops are `tbb::parallel_for`, and every production flow
  instantiates its CPU integrators with `TBB_exec` -- so the Kokkos `std::threads` backend was a
  second pool of spinning workers contending for the same cores, which deal.II also dispatched its
  own vector kernels into. Build with `-DKOKKOS_THREADS=ON` to restore it.
- **Breaking:** `Threads_exec` / `Threads_memory` are renamed to `KokkosHost_exec` /
  `KokkosHost_memory`, which is what they are now that the backend behind them is Serial.
  **Migration:** rename the alias; nothing else changes. Generated flows follow automatically --
  codegen maps a `"Device" -> "Threads"` kernel to `KokkosHost_exec` (via `DeviceExecSpace[]` in
  the `TemplateParameterGeneration` package); `TBB` and `GPU` kernels are unchanged.
- **Breaking:** `/discretization/kokkos_threads` is removed. There is one CPU thread pool and
  `/discretization/threads` sizes it. DiFfRG warns if the key is still present.
- The CPU thread count is resolved from a documented precedence order, and DiFfRG warns loudly on
  stderr when several settings disagree: `DiFfRG_NUM_THREADS` > the launcher's allocation (the CPU
  affinity mask, else `SLURM_CPUS_PER_TASK` / `SLURM_JOB_CPUS_PER_NODE` / `SLURM_CPUS_ON_NODE`) >
  `/discretization/threads` > `OMP_NUM_THREADS` / `DEAL_II_NUM_THREADS` / `KOKKOS_NUM_THREADS` >
  automatic. `DEAL_II_NUM_THREADS` previously capped every one of these silently, from inside
  deal.II; it is now removed from the environment where it would undercut a higher-priority setting.
- The resolved budget is published as `DiFfRG::n_threads()` (`DiFfRG/common/threads.hh`) and is what
  the map scheduler's host/device split sizes itself against. Prefer it
  to `dealii::MultithreadInfo::n_threads()`, which is a mutable static that any `set_thread_limit()`
  call rewrites.
- **Breaking:** the interpolators (`LinearInterpolator1D/2D/3D`, `LinearInterpolatorND`,
  `SplineInterpolator1D`, `SplineInterpolator1DStack`) no longer take a memory-space template
  parameter. One object now holds its data on both host and device, `update()` leaves both current,
  and the call operator evaluates on whichever side it is invoked from. **Migration**: delete the third
  template argument, e.g. `SplineInterpolator1D<double, Coordinates1D, GPU_memory>` becomes
  `SplineInterpolator1D<double, Coordinates1D>`. A single generated flow set can now be driven
  through `GPU_exec` and `TBB_exec` without changing the interpolator declarations.
- **Breaking:** `CPU()`, `GPU()` and `get_on<MemorySpace>()` are removed, along with the lazily
  allocated twin object they returned. Call the interpolator directly instead; a host-side
  `interpolator(x)` now reads the host mirror rather than requiring `interpolator.CPU()(x)`.
  The `is_interpolator` concept no longer requires `get_on<>`.
- **Breaking:** Interpolator's `data()` is now `const` and returns `const NT *`. Writing through it would have left
  the device buffers (and, for the splines, the coefficients) stale, and there is no longer a public
  way to push such an edit. Route mutations through `update()`.
- `update()` is now a single overload taking a raw pointer; the `Kokkos::View` overload had no
  callers outside the removed twin refresh. It performs one host-side fill and one device copy
  behind a single fence, instead of the previous two fences per call.
- `operator[]` on the rank-2 and rank-3 interpolators is now explicitly row-major, matching the
  order `update()` takes its input in, independently of the mirror's Kokkos layout.
- `other_memory_space_t` is removed from `common/kokkos.hh`; the interpolators were its only users.
- IDA now enforces `/timestepping/implicit/minimal_dt` and `maximal_dt` as step-size bounds; deal.II's wrapper
  never set them. A `minimal_dt` above the first steps IDA takes makes the run fail at t=0 with `IDA_ERR_FAIL`:
  where m²(ρ) crosses zero near a grid node, IDA starts with steps around 1e-7. **Migration:** use a
  `minimal_dt` of 1e-8 or smaller; the tutorials and examples now do.
- **Breaking:** `/timestepping/explicit/coupling_mode` (int) is replaced by `/timestepping/explicit/coupling`
  (string), read by all hybrid steppers: `trailing` (was 0), `half_step_ahead` (was 1, the default) or `lookahead`
  (was 2, IDA + ABM only). Unknown values throw instead of acting as 0. The old key throws in every stepper that
  reads `/timestepping/explicit`, the explicit ones included; parameter files written by
  `--generate-parameter-file` before contain `coupling_mode = 1`. `TimeStepperSUNDIALS_IDA_BoostRK` implements only
  `trailing`, its default, and throws on anything else. **Migration:** 0/1/2 →
  `"trailing"`/`"half_step_ahead"`/`"lookahead"`; with IDA + BoostRK and with the purely explicit steppers delete
  the key.
- The ABM stepper of the variables (`TimeStepperBoostABM` and the ABM hybrids) evaluates the variables' flow less
  often after a start below its step size, i.e. after every model restart with error control, where the hybrids
  restart at an eighth of the step. The Runge-Kutta start steps now double while their error is below 1/64. A
  doubling now waits until the history still holds 8 points at the doubled size: before, the first doubling after
  a start dropped the stepper back into its Runge-Kutta start for three steps, at 6 evaluations each instead of 2.
  On model problems a restart costs 30-75 fewer evaluations of the flow.

### Added

- `TimeStepperESDIRK`: adaptive ESDIRK methods for the FE part, chosen by `/timestepping/implicit/esdirk_method`:
  `euler` (implicit Euler), `trbdf2` (TR-BDF2), `esdirk4` (the default, ESDIRK4(3)6L[2]SA of Kennedy & Carpenter)
  and `esdirk5` (the implicit part of their ARK5(4)8L[2]SAb). As in IDA, each stage solves `m(u, du/dt) + R(u) = 0`
  with `du/dt` read off the stage formula. Newton starts from an extrapolation of the last step's stages (keeping
  the iterates off a nearby propagator pole), keeps its matrix across stages and steps, and stops on a
  contraction-rate estimate. Variables are integrated by an explicit method with its own step size
  (`/timestepping/explicit/method` = `abm`, `rk45` or `rk78`) and coupled as in the IDA hybrids
  (`/timestepping/explicit/coupling` = `half_step_ahead` or `trailing`). Mesh adaptation, model restarts, MPI and
  the model's per-dof absolute tolerances (`abs_tolerances`, re-read before every step) are supported. IDA remains
  faster on stiff flows (ONfiniteT: 1.1-1.5x at the same accuracy, more at tight tolerances), since the stages of an
  ESDIRK method are only second-order accurate and on stiff problems it falls short of its order. ESDIRK is more
  robust at loose tolerances: on 16 perturbed ONfiniteT runs (start step, mesh adaptation) at rel_tol 1e-5 IDA fails
  9, ESDIRK none. At `/timestepping/implicit/minimal_dt` a step is accepted whatever its error; after 10 such steps in
  a row the run fails, as IDA does, instead of crawling on (unless `minimal_dt` = `maximal_dt` fixes the step).

- Model traits `use_derivatives`, `use_hessians`, `use_diffusion_flux`: `static constexpr bool`
  members of `AbstractModel`, all true; a model declares one again with false to skip work it does not need.
  `use_diffusion_flux = false` makes KT skip the diffusion reconstruction, evaluation and jacobian.
  **Breaking:** KT's opt-in `source_uses_hessians` is replaced: a KT source now gets `"fe_hessians"` unless the
  model sets `use_hessians = false`.
- Flow snapshots and restarts. `/timestepping/snapshots/k` (or `/t`) makes a run write its complete
  state, including the full parameter tree, at those RG scales to `<run>_snapshot_<nnn>.h5`, and
  `--restart <file>` makes a later run continue from such a snapshot instead of starting at Λ. A
  restarted run takes its configuration from the snapshot and reads no parameter file; `-sd` & co.
  override it, and every override is printed at the start. Restarting from one of the run's own
  snapshots continues that run with its snapshot schedule, e.g. after a wall-time limit; a restart
  into another output starts without one. No run ever overwrites an existing snapshot. This is meant for parameter scans
  whose parameters only matter below some scale (T and μ in a phase diagram), for IR debugging, and
  for continuing runs cut off by a wall-time limit. A snapshot holds the spatial state cell by cell,
  so it is independent of the dof numbering and of the MPI rank count and can rebuild an adapted
  mesh; it also holds the variables, the adaptation schedule, and history-dependent model state
  through the new optional model methods `save_state(ModelState&)` / `load_state(const ModelState&)`.
  Snapshots are taken at segment boundaries -- `run()` splits the flow there -- because only there
  does every stepper, including the IDA + explicit hybrids, hold its exact accepted state. New CLI
  flags `--restart`, `--snapshots-k`, `--snapshots-t`, `--stop-after-last-snapshot`; Python helpers
  `DiFfRG.file_io.list_snapshots/find_snapshot/snapshot_info` and `phasediagram.make_seed` /
  `run_point(..., restart=)`; Mathematica `SnapshotInfo`, `ListSnapshots`. See
  `documentation/getting_started/snapshots.md`, including when a restart with a changed
  configuration is physically meaningful.
- `-DDiFfRG_CUDA_ARCH=<list>` selects the GPU compute capabilities the library and every
  application are compiled for (`90`, or `80;90` for one binary covering both), independently
  of the dependency bundle. It defaults to the GPUs found on the build machine, and the
  installer asks for it (`--cuda-arch`). Previously the architecture was whatever the bundle
  happened to be built with, so on any other GPU the driver JIT-compiled every kernel at
  startup — which DiFfRG's generated flow kernels cannot afford, being large enough to
  overflow the driver's JIT cache and be recompiled on every run. The shipped CUDA bundle's
  floor moved to sm_75 accordingly: it now only sets the architecture of Kokkos' and deal.II's
  own kernels, not of anything the user compiles.
  `DiFfRG::Init()` reports the resolved architecture and suppresses Kokkos' now-misleading
  startup warning about it -- that one line only; other Kokkos warnings still appear.
- **Breaking:** the old `install.sh` is removed (its former curl one-liner URL now 404s).
  `install_diffrg.sh` replaces it entirely: the wizard for easy installs, its
  `--mode source` path (or driving the superbuild directly with CMake) for everything
  `install.sh` did, including the `THREADS`/`FOLDER`/`MPI` knobs as flags.
- An interactive installer, `install_diffrg.sh`: a curl-able wizard covering the typical
  choices (pre-built dependency bundle vs. full self-build, prefix, build folder, MPI/GPU/
  MUMPS/documentation features, optional copy of examples and tutorials, optional install
  of the Mathematica package into the Wolfram applications directory) with command-line
  flags for scripted use. The superbuild now forwards `DiFfRG_MATHEMATICA_INSTALL_DIR`
  to the library build so the package installs in one pass.
- The timestepper `LinearSolver` template-template parameters are variadic
  (`template <typename...>`) instead of two-argument: `GMRES` carries a defaulted third
  parameter, which GCC's relaxed matching (P0522) tolerated but AppleClang rejects.
  Fixes compilation on macOS.
- `std::format` replaced by `fmt::format` (spdlog's bundled fmt) in the two places it was
  used, restoring GCC 12 compatibility: the compiler floor is GCC >= 12 everywhere, except
  nvcc host compilation where GCC 13 is excluded by an nvcc/libstdc++-13 bug (12 and >= 14
  both validated against the CUDA bundle).
- A CUDA dependency bundle variant (`linux-x86_64-v3-cuda12`, sm_75/Turing floor with PTX
  forward-compatibility for newer GPUs) plus its `release-deps-linux-cuda` workflow;
  the wizard offers it when an NVIDIA GPU is detected. deal.II's nvcc-wrapper shim now
  installs into `bundled/bin` and self-relocates instead of recording a build-tree path.
- On-demand release workflows (`release-deps-linux`, `release-deps-macos`): build the
  pre-built dependency bundles on GitHub runners with the same scripts as a local release
  build, validate them, and upload workflow artifacts (optionally attached to a draft
  `deps-v*` release for manual publishing). The macOS/Apple-Silicon path is experimental.
- Pre-built binary dependency bundles: `install-diffrg-deps.sh` downloads a relocatable
  tarball of the full dependency superbuild (deal.II, Kokkos, Boost, TBB, SUNDIALS, HDF5, ...)
  from GitHub Releases (`deps-v*` tags), so only the DiFfRG library itself is compiled locally.
  Linux x86_64, CPU-only, compiled for `x86-64-v3` (AVX2+FMA), glibc ≥ 2.34. The release
  pipeline lives in `containers/release/`.
- A `MARCH` string option supersedes the binary `NATIVE` switch: `-DMARCH=x86-64-v3` (or any
  `-march=` value, or `none`) is threaded through every bundled dependency — including Boost,
  which previously received no architecture flag at all, so `NATIVE=ON` source builds now
  compile bundled Boost with `-march=native` too. `NATIVE=ON/OFF` keeps working unchanged.
- MPI support: FEM and FV flows can be distributed over ranks. In an MPI build a plain
  `RectangularMesh<dim>` is a partitioned triangulation and the linear algebra follows it (PETSc
  vectors and matrices); `RectangularMeshSerial<dim>` pins a mesh serial and
  `RectangularMeshParallel<dim>` names the partitioned one explicitly. Mesh and vector type must
  agree -- a mismatch would be silently wrong at runtime, so it is rejected at compile time with a
  `static_assert` naming the cause. LDG is structurally serial and requires
  `RectangularMeshSerial<dim>`. Output stays on rank 0: the timesteppers refresh ghosted
  `SolutionView` replicas outside `write_frame`, so no rank enters a collective the others never
  reach. Momentum integration distributes over ranks (and GPUs) through the SPMD `MapScheduler`,
  which splits the external grid plan-driven and bitwise-reproducibly.
- Structured runtime progress reporting: timesteppers, solvers and assemblers submit
  `ProgressEvent`s through their `ReportPort` instead of formatting console text.
  `/output/verbosity` selects what is shown -- 0 nothing, 1 residual/timestep work, 2 adds
  Jacobian, linear-solver and solver diagnostics, 3 adds factorization and output work. Levels
  1--4 are aggregated to at most one line per topic per second in both the console and the run
  log; 5 prints every event. Assemblers return a structured `SummaryEvent` from `summary()`,
  reported automatically when a run drains its output.
- Additional field series can be written next to the primary fields: `frame.fields("name")`
  returns a sink whose data goes to `<run>_name.pvd`/VTUs and, with HDF5 on, to
  `/name/<six-digit frame>` groups inside the single `<run>.h5`. Series names are one safe path
  component; `FE`, `potential`, `eom_potential`, `scalars`, `maps` and `coordinates` are reserved.
- FV runs can recover a continuous mass Hessian at nonanalytic interfaces:
  `/discretization/raw_potential_recover_mass_hessian` (default off) reconstructs it from the
  DG0 gradient models, with `/discretization/raw_potential_mass_hessian_jump_threshold` enabling
  one-sided recovery across Hessian jumps and `/discretization/raw_potential_order` selecting the
  reconstruction order. The order is also honored on the cached reconstruction path and
  invalidates the cached potential system when it changes (previously the cached path silently
  used order 2).
- The Mathematica tests run on AUMP (vendored under `Mathematica/AUMP`), which launches every test
  leaf in a fresh `wolframscript` kernel; the old `TestRunner.m` is gone. Run them via the
  `mathematica-test` build target (registered with ctest as `mathematica_tests`) or directly
  through `AUMP/Runner.wls` with `--init Mathematica/DiFfRG/Tests/init.m`.
- Every HDF5 file a run writes now carries its configuration as a browsable `/config` group -- one
  subgroup per configuration section, one attribute per leaf -- so a run's parameters can be read
  with the same tools that read its data (`h5ls -r out.h5/config`,
  `f["/config/physical"].attrs["Lambda"]`) instead of parsing JSON. This covers the run-level
  `<name>.h5` and any secondary file obtained from `OutputSession::hdf5(name)`. HDF5 has no boolean
  type, so booleans appear as 0/1 ints, arrays as their serialized JSON, and nulls are omitted.
- `/output/json` (default `false`) forces the `<name>.log.json` copy of the configuration to be
  written.
- `/timestepping/implicit/jacobian_diagnostics` (default `false`) switches the Jacobian diagnostics
  tables on. They used to be written unconditionally, which is not free: every Jacobian build paid a
  full sweep over the assembled matrix and, with a factorizing linear solver, a condition estimate
  costing several extra triangular solves. With the switch off none of that work happens and no
  `<run>_jacobian_diagnostics.csv` is created.
- HDF5 files record how their run ended, in two root attributes written when the output session
  closes. `finished` is 0 from the moment the file is created and becomes 1 once the session has
  flushed and closed everything, so a run that never got that far -- SIGKILL, OOM, node eviction --
  is still marked 0. `crashed` says whether the session closed because an exception was unwinding
  through it: a timestepper that gave up leaves `finished = 1, crashed = 1`, because its output
  *was* written out properly, it just stopped early. The three readable states are therefore
  `(0, 0)` killed or still running, `(1, 0)` ran to completion, `(1, 1)` stopped early but closed
  cleanly. `/scalars/time` tells you how far it got.
- `hdf5lib`'s `Group` gains `has_attribute`, `delete_attribute` and `overwrite_attribute`. The
  last is deliberately separate from `write_attribute`, which still fails on a name that is
  already taken -- for most attributes a second write is a bug, and that throw is what catches it.

### Removed

- **Breaking:** the `configuration_json` root attribute is no longer written to HDF5 files. The
  configuration is now in the `/config` group instead. **Migration:** replace
  `json.loads(f.attrs["configuration_json"])["physical"]["Lambda"]` with
  `f["/config/physical"].attrs["Lambda"]`.
- **Breaking:** `<name>.log.json` is no longer written when HDF5 output is on, since `/config`
  already records the configuration. **Migration:** read it from the `.h5` file, or set
  `/output/json` to `true` to get the file back. `SimulationData1D.params`
  (`DiFfRG/python/DiFfRG/file_io/vtk.py`) is `None` when the file is absent rather than raising.
- **Breaking:** `def::RhoSymmetricLinearExtrapolationBoundaries` is removed. **Migration:** use
  `def::FVDefaultBoundaries`, which it already was an alias of.
- **Breaking:** `TimeStepperTRBDF2` and `TimeStepperImplicitEuler` are removed. **Migration:** use
  `TimeStepperESDIRK` with `/timestepping/implicit/esdirk_method` = `"trbdf2"` or `"euler"`, or better the default
  `"esdirk4"`. Results differ within the tolerance: TR-BDF2 now uses the embedded error estimate of Hosea & Shampine
  instead of the one of Bank et al., implicit Euler solves `m(u, (u - u_n)/h) + R(u) = 0` instead of
  `m(u) - m(u_n) + h R(u) = 0` (the same if `m = M du/dt` with `M` independent of `u`), and frames are interpolated
  by cubic Hermite polynomials instead of linearly. In the Jacobian diagnostics, `stepper_kind` 3 and 4 are gone
  (ESDIRK is 5), and `stage` is the index of the implicit ESDIRK stage, from 1; `ImplicitTimestepperStage` is
  removed.


### Fixed

- The blocking `get(NT &dest, ...)` of `QuadratureIntegrator`, `QuadratureIntegrator_fT` and `IntegratorLat` on
  `GPU_exec` and `KokkosHost_exec` can be called from several threads on one instance (it locks; the cost is within
  noise). Concurrent calls used to share one result buffer and the hoisted-kernel and point tables, giving wrong
  results or heap corruption. Copies of an integrator no longer share these buffers, the `map()` caches or the
  Matsubara nodes of `QuadratureIntegrator_fT`: an original and its copy used in turn at different arguments read
  each other's tables, and `set_T()` on a copy changed the original. The asynchronous `get()` overloads and
  `map()` must still not run concurrently on one instance.
- `MakeKernel` and `MakeKernelGroup` abort on an option they do not know (`MakeKernel::UnknownOption`) instead of
  generating without it.
- Finite-T frequency sums no longer lose the thermal content of a light scale when the node budget runs out.
  Beyond `max_matsubara_size` the integrators replaced the Matsubara sum by the T = 0 integral, judged only by
  the heavy scale `typical_E`, so a summand with a scale below T next to one far above it (k << T << typical_E,
  or a mode near convexity restoration) was off by up to O(1). They now ask for the lightest scale as well
  (new `set_light_E()`, default k; `all_set_light_E()` and the generated flows classes forward it): the T = 0
  integral is used only if that scale is at least 30 T, and otherwise the new hybrid rule
  (`MatsubaraQuadrature::reinit_hybrid`), which sums the lowest modes exactly and integrates the rest, with
  Euler-Maclaurin corrections at the junction (relative error ~2e-10, within the node budget). Within the
  budget, and for summands whose light and heavy scales agree, the rule is unchanged.
  Test: `tests/physics/integration/finiteT/matsubara_two_scale.cc`.
- The KT assembler's per-dof absolute tolerances (`Model::abs_tolerances`) also work with distributed vectors.
  An MPI build silently fell back to the uniform `abs_tol`; the reconstruction now reads a replica of the state
  (`SolutionView`).
- The implicit residual and jacobian timings of the IDA hybrids (`TimeStepperSUNDIALS_IDA_BoostABM`,
  `_BoostRK`) no longer include the explicit steps. Those run lazily inside the IDA callbacks, when the variables
  are served, and were counted both as explicit and as implicit time.
- The IDA statistics line counts over the whole run. A restart (mesh adaptation, tolerance refresh, retry after a
  failure) recreates IDA, which zeroed its residual, setup and failure counters while the step count carried on.
- The EoM potential reconstruction keeps its cells, faces and per-thread FE scratch with the cached system instead
  of rebuilding them for every solve: 4 ms per solve on 32 threads for a 61-cell mesh before, 0.1 ms now.
- Faster potential reconstruction on large meshes. Results change only at roundoff level, by as much as the
  previous solver changed between BLAS thread counts:
  - The EoM and the raw potential share one cached system (DoFs, matrix, factorization) when their orders agree,
    the default; it was built and factorized twice. An unchanged right-hand side reuses the previous solve.
  - The factorization uses a nested-dissection ordering (half the flops of UMFPACK's AMD here) and no iterative
    refinement, which made a solve 3x as expensive.
  - Per call, the face terms of the right-hand side (zero for a continuous potential) are skipped, and the DG0
    gradient recovery keeps its patches and fits with the system; building them was quadratic in the cell count.
  - The minimum search samples the potential in parallel.

  2D KT app, 256² cells (263k potential DoFs), one thread for BLAS: raw potential alone 8.5 s -> 5.0 s on a new
  mesh and 0.73 s -> 0.16 s per output frame; EoM and raw potential together 16.8 s -> 5.1 s and 1.41 s -> 0.30 s.
- `UMFPack` keeps its symbolic analysis (the fill-reducing ordering) while the pattern of nonzero matrix entries
  stays the same and only refactorizes numerically; on ONfiniteT this made the (since removed) TR-BDF2 stepper
  2-5% faster.
- The timesteppers report the duration of every linear solve, also of a direct solver, which reports no iteration
  count; before, UMFPACK solves were not reported at all. Progress durations are fractional milliseconds (they were
  truncated to whole ones, so every sub-millisecond callback read 0).
- Starting a flow at `t_start > 0` now works with every stepper. SUNDIALS IDA labelled the initial
  frame t = 0 and applied its t = 0 special cases (stuck detection, error-dof monitor) to
  `t_start`, and the IDA + BoostRK/ABM hybrids wrote no initial frame at all.
- The explicit steppers end exactly at `t_stop`: ExplicitEuler overshot by up to one step and
  returned the state of the step *before* the last one, BoostABM overshot whenever `t_stop - t_start`
  was not a multiple of `dt` (it now uses the largest equal step `<= dt`), and BoostRK's
  variables-only path overshot and labelled its first post-step state as `t_start`.
- `HAdaptivity` read its uninitialised `last_adapt` on the first adaptation check; it now starts at
  -inf, so the first adaptation happens as soon as `start_adapt_at` is reached.
- `DiFfRG.phasediagram.get_command` without a folder passed the run name as `-o`, which the
  executables ignore; it now sets `/output/name`.
- MPI runs whose model calls `map()` in `extract()` hung at the first output frame. `OutputSession::write_frame`
  ran its contributor (attach_data_output, and with it the readouts and `extract()`) on rank 0 only, so rank 0
  entered the collective `map()` alone; model state changed in `extract()` also drifted between ranks. The
  contributor now runs on every rank, on a frame that discards its output on ranks other than 0.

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
