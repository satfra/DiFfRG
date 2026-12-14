# Models in Python

The `DiFfRG.model` package defines a model in Python. Its hooks (flux, source, initial condition, ...) are
ordinary Python functions; they are traced symbolically, printed as C++, compiled against the installed DiFfRG
and run from Python. The result is read back from the run's HDF5 file.

It covers models whose hooks are closed-form expressions: LPA-type flows with analytic threshold functions,
flowing variables and extractors. Momentum integrals and generated flow kernels are not supported (yet); use
the C++ interface and the Mathematica code generation for those.

## Requirements

An installed DiFfRG (see [installation](installation.md)) and CMake >= 3.27. The package looks in
`$DiFfRG_DIR` and then in `~/.local/share/DiFfRG`; `DiFfRG.check_toolchain()` reports what it found.

```shell
pip install -e DiFfRG/python --config-settings editable_mode=compat
```

`editable_mode=compat` matters when Python runs from the repository root: there, the C++ folder `DiFfRG/` would
otherwise shadow the package (`module 'DiFfRG' has no attribute 'Model'`).

## Example: the quark-meson model in LPA

The same model as [tutorial 2](../tutorials/tut2.md):

```python
import numpy as np
import DiFfRG as dm
from DiFfRG.model.physics import lB, lF

model = dm.Model("QM_LPA", dim=1, functions=["u"])
model.parameters(Nf=2, Nc=3, muq=0.0, m2Phi=0.0, lambdaPhi=72, hPhi=7.2)

@model.initial_condition
def initial_condition(x, sol):
    return {"u": sol.params.m2Phi + sol.params.lambdaPhi / 2 * x[0]}

@model.flux
def flux(x, sol):
    p, k, rho = sol.params, sol.k, x[0]
    m2_sigma = sol.functions.u + 2 * rho * sol.derivatives.u[0]
    pion = (p.Nf**2 - 1) * lB(0, sol.functions.u / k**2, k, p.T, 4)
    sigma = lB(0, m2_sigma / k**2, k, p.T, 4)
    quark = -4 * p.Nc * p.Nf * lF(0, p.hPhi**2 * rho / p.Nf / k**2, k, p.T, p.muq, 4)
    return {"u": [k**4 / (4 * np.pi**2) * (pion + sigma + quark)]}

flow = model.build(discretization="CG", stepper="IDA")   # compiles once, then cached

params = flow.parameters()
params.physical.update(Lambda=0.6, T=0.01)
params.discretization.grid.x_grid = "0:5e-5:5e-3, 5e-3:1e-3:1e-2"
params.timestepping.final_time = 5.0

result = flow.run(params)
final = result.functions["u"].final()        # final.t, final.x, final.values
```

## Hooks

The hooks mirror the C++ hooks of `def::AbstractModel` (see [models](models.md)), with the same sign
conventions: the field-space PDE is $m_i + \nabla\cdot F_i + s_i = 0$, and `dt_variables` returns
$-\partial_t v_a$.

| Decorator | Signature | Returns |
|---|---|---|
| `initial_condition` (required) | `(x, sol)` | `{function: value}` |
| `mass` | `(x, sol)` | `{function: m}`; omitted components keep $m_i = \partial_t u_i$ |
| `flux` | `(x, sol)` | `{function: [F_0, ..., F_{dim-1}]}` |
| `source` | `(x, sol)` | `{function: s}` |
| `diffusion_flux` (KT only) | `(x, sol)` | `{function: [D_0, ...]}` |
| `eom` | `(x, sol)` | `[e_0, ..., e_{dim-1}]`; its root is the EoM point |
| `extract` | `(x0, sol)` | `{extractor: value}`, at the EoM point `x0` |
| `dt_variables` | `(sol)` | `{variable: -dt v}` |
| `initial_condition_variables` | `(sol)` | `{variable: value}` |
| `readout` | `(x0, sol)` | `{name: value}`, written to `/scalars` of the HDF5 file |

Components a hook does not return are zero (except for `mass`). `x[i]` is the i-th field-space coordinate.

### What `sol` contains

| Entry | Meaning |
|---|---|
| `sol.functions.u` | $u(x)$ |
| `sol.derivatives.u[i]` | $\partial_i u$ (always indexed, also in 1D) |
| `sol.hessians.u[i][j]` | $\partial_i\partial_j u$ |
| `sol.time_derivatives.u` | $\partial_t u$ (only in `mass`) |
| `sol.variables.v`, `sol.extractors.e` | variables and extractors |
| `sol.params.name` | parameters, including `Lambda` and `T` |
| `sol.k`, `sol.t` | RG scale $k = \Lambda e^{-t}$ and RG time |

Each hook only sees the entries it may read; the error message lists them. Array-valued components are
indexed: with `variables={"Z": 32}`, the entries are `sol.variables.Z[0]` ... `sol.variables.Z[31]`.

### Writing hooks

Hooks are called once with symbolic values. Use numpy for mathematics: `np.sqrt`, `np.exp`, `np.tanh`,
`np.where(condition, a, b)`, `np.pi`, ... (`DiFfRG.model.supported_numpy_functions()` lists them). The
`math` module, `float()` and Python `if` on these values do not work, since the values are only known when
the compiled flow runs; the error says what to use instead. Fixed-count Python loops are fine and are unrolled.
`DiFfRG.model.physics` adds the Litim threshold functions `lB`, `lF` and the distributions `nB`, `nF`.

The Jacobians are computed by automatic differentiation in C++, as for hand-written models.

## Parameters

| | Name fixed by | Value |
|---|---|---|
| `Lambda` | DiFfRG | runtime, required |
| `T` | DiFfRG | runtime, default 0 |
| model parameters | `model.parameters(...)` | runtime; the value given there is the default |
| numerics (`discretization`, `timestepping`, `output`) | DiFfRG | runtime, with defaults |

`model.parameters("Nc", Nf=2)` declares `Nc` without and `Nf` with a default; numbers are doubles, use
`model.parameter("n", 4, cpp_type="uint")` for other types (they enter hooks as doubles). Changing a default
does not recompile.

`flow.parameters()` returns the full parameter tree. Entries are read and set as attributes
(`params.physical.T = 0.1`) or paths (`params["/physical/T"]`); unknown names and wrong types are errors, and
entries shown as `<unset>` must be set before `flow.run(params)`. `flow.run(params, verbose=True)` shows the
simulation's output while it runs; a failed run raises `RunError`.

## Building

`model.build(...)` takes only compile-time choices:

| Option | Values |
|---|---|
| `discretization` | `"CG"`, `"DG"`, `"KT"` |
| `stepper` | `"IDA"`, `"IDA_ABM"` (FE functions implicit, variables explicit) |
| `jacobian` | `"AD"` (default), `"FE_AD"` (extractors frozen in the Jacobian) |
| `kt_boundaries` | KT only: `"default"`, `"origin_odd"` |

Builds are cached in `~/.cache/DiFfRG/builds` (or `$DIFFRG_CACHE_DIR`), keyed on the generated sources, the
options and the installed DiFfRG; a reinstall of DiFfRG triggers a rebuild. Compiling takes about a minute and
several GB of memory; `$DIFFRG_BUILD_JOBS` limits the parallel jobs. Compiler errors are reported with the
hook they come from.

`flow.export(directory, params)` writes the generated C++ project and a `parameter.toml`, to continue the
model by hand in C++.

## C++ inside a Python model

For what is not an expression:

- `dm.cpp("code", reads=[...])`: a C++ expression inside a traced hook.
- `model.cpp_hook(name, body, reads=[...])`: a whole hook body in C++.
- `model.cpp_members(code)`: extra member functions, e.g. `extractor_point` or helper functions.
- `model.cpp_include(header)`: an extra header.

In C++ the solution has the names of the hook in the generated `model.hh`: `fe_functions[idxf("u")]`,
`fe_derivatives[idxf("u")][0]`, `variables[idxv("v")]`, `extractors[idxe("e")]` in most hooks, `u_i[...]` and
`dt_u_i[...]` in `mass`, `u[...]` in `eom`; everywhere `prm.<parameter>`, `k`, `t`, `x`. `reads` lists the
solution entries the code uses; without it, nothing that could be read is skipped.

## Results

`flow.run(params)` returns a `Result`:

- `result.functions["u"]`: all output steps; `[i]` and `.final()` give a frame with `t`, `x` (nodes) and
  `values`.
- `result.scalars`: the readouts over the output steps, plus `"time"`; `result.k` is the RG scale there.
- `result.params`: the parameters of the run; `result.finished` (reached the final time) / `result.crashed`.
