"""Small models shared by the tests."""

import numpy as np

import DiFfRG as dm
from DiFfRG.model.physics import lB, lF


def qm_lpa():
    """The quark-meson model of Tutorials/tut2."""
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

    return model


def burgers(dim=1):
    model = dm.Model("Burgers", dim=dim, functions=["u"])
    model.parameters(nu=0.01)

    @model.initial_condition
    def initial_condition(x, sol):
        return {"u": np.sin(np.pi * x[0])}

    @model.flux
    def flux(x, sol):
        u = sol.functions.u
        return {"u": [u**2 / 2 - sol.params.nu * sol.derivatives.u[d] for d in range(dim)]}

    return model


# The kink detector of Tutorials/tut5, as C++ members: too procedural for a traced hook.
TUT5_SHOCK_DETECTOR = r"""
template <int d, typename NT> Point<d> extractor_point(const Point<d> &EoM, const SolutionSample<d, NT> &sample) const
{
  const auto shock = find_lowest_shock(sample);
  if (!shock) return EoM;
  return sample[std::min(*shock + prm.offset_cells, sample.size() - 1)].point;
}

static double median_of(std::vector<double> &values)
{
  if (values.empty()) return 0.;
  const size_t middle = values.size() / 2;
  std::nth_element(values.begin(), values.begin() + middle, values.end());
  return values[middle];
}

template <int d, typename NT> std::optional<size_t> find_lowest_shock(const SolutionSample<d, NT> &sample) const
{
  const size_t n = sample.size();
  if (n < 2 * (prm.width + prm.gap) + 3) return std::nullopt;
  std::vector<double> slope(n - 1);
  for (size_t i = 0; i + 1 < n; ++i)
    slope[i] = (sample[i + 1].values[0] - sample[i].values[0]) / (sample[i + 1].point[0] - sample[i].point[0]);
  std::vector<double> left, right, neighbourhood;
  std::vector<double> step(n, 0.), variation(n, 0.);
  for (size_t i = prm.width + prm.gap; i + prm.width + prm.gap < n; ++i) {
    left.assign(slope.begin() + (i - prm.width - prm.gap), slope.begin() + (i - prm.gap));
    right.assign(slope.begin() + (i + prm.gap), slope.begin() + (i + prm.gap + prm.width));
    step[i] = std::abs(median_of(right) - median_of(left));
    const size_t vlo = i - std::min(i, size_t(prm.gap));
    const size_t vhi = std::min(i + prm.gap + 1, slope.size() - 1);
    for (size_t j = vlo; j < vhi; ++j)
      variation[i] += std::abs(slope[j + 1] - slope[j]);
  }
  for (size_t i = prm.edge_cells + prm.width + prm.gap; i + prm.width + prm.gap < n; ++i) {
    if (!(step[i] > 0.)) continue;
    if (std::abs(sample[i + prm.width + prm.gap].cell_width - sample[i - prm.width - prm.gap].cell_width) >
        1e-12 * sample[i].cell_width)
      continue;
    const size_t lo = i - prm.width, hi = std::min(i + prm.width + 1, n);
    if (*std::max_element(step.begin() + lo, step.begin() + hi) > step[i]) continue;
    const size_t wlo = i - std::min(i, size_t(prm.window)), whi = std::min(i + prm.window + 1, n);
    neighbourhood.assign(step.begin() + wlo, step.begin() + whi);
    if (!(step[i] > prm.contrast * median_of(neighbourhood))) continue;
    if (!(variation[i] > prm.locality * step[i])) continue;
    return i;
  }
  return std::nullopt;
}
"""


def tut5():
    """O(N) in d = 3 with Litim regulator, KT, a variable and extractors: Tutorials/tut5."""
    model = dm.Model("ON_Shock", dim=1, functions=["u"], variables=["A"], extractors=["m2Sigma_x", "rho_x"])
    model.parameters("N", "lambda2", "lambda4", "lambda6", "contrast", "locality")
    for name in ("gap", "width", "window", "edge_cells", "offset_cells"):
        model.parameter(name, cpp_type="uint")

    def loop(k, m2):
        return k**5 / (6 * np.pi**2 * (k**2 + m2))

    @model.initial_condition
    def initial_condition(x, sol):
        p = sol.params
        return {"u": p.lambda2 + 2 * p.lambda4 * x[0] + 4 * p.lambda6 * x[0] ** 2}

    @model.initial_condition_variables
    def initial_condition_variables(sol):
        return {"A": 0.0}

    @model.flux
    def flux(x, sol):
        return {"u": [(sol.params.N - 1) * loop(sol.k, sol.functions.u)]}

    @model.diffusion_flux
    def diffusion_flux(x, sol):
        m2_sigma = sol.functions.u + 2 * x[0] * sol.derivatives.u[0]
        return {"u": [loop(sol.k, m2_sigma)]}

    @model.extract
    def extract(x0, sol):
        return {"m2Sigma_x": sol.functions.u + 2 * x0[0] * sol.derivatives.u[0], "rho_x": x0[0]}

    @model.dt_variables
    def dt_variables(sol):
        return {"A": -sol.extractors.m2Sigma_x}

    @model.readout
    def readout(x0, sol):
        m2_pi = sol.functions.u
        return {
            "k": sol.k,
            "rho_EoM": x0[0],
            "sigma_EoM": np.sqrt(2 * x0[0]),
            "m^2_pi(EoM)": m2_pi,
            "m^2_sigma(EoM)": m2_pi + 2 * x0[0] * sol.derivatives.u[0],
            "rho_extract": sol.extractors.rho_x,
            "m^2_sigma(extract)": sol.extractors.m2Sigma_x,
            "A": sol.variables.A,
        }

    model.cpp_include("algorithm", "optional", "vector")
    model.cpp_members(TUT5_SHOCK_DETECTOR, reads=())
    return model


def every_hook(discretization):
    """A two-function model using every hook, to check that each compiles on each discretization."""
    model = dm.Model("EveryHook", dim=1, functions=["u", "w"], variables=["c"], extractors=["u0"])
    model.parameters(a=1.0)

    @model.initial_condition
    def initial_condition(x, sol):
        return {"u": 0.1 + x[0], "w": 0.0}

    @model.mass
    def mass(x, sol):
        return {"w": sol.functions.w}  # algebraic: w = -source

    @model.flux
    def flux(x, sol):
        return {"u": [sol.k**5 / (1 + sol.functions.u) - 1e-3 * sol.derivatives.u[0]]}

    @model.source
    def source(x, sol):
        curvature = sol.hessians.u[0][0] if discretization != "KT" else sol.derivatives.u[0]
        return {"u": 1e-3 * sol.variables.c * curvature, "w": -np.where(sol.functions.u > 0, sol.functions.u, 0.0)}

    if discretization == "KT":
        model.diffusion_flux(lambda x, sol: {"u": [-1e-3 * sol.derivatives.u[0]]})

    @model.eom
    def eom(x, sol):
        return [sol.functions.u - 0.1 * sol.variables.c]

    @model.extract
    def extract(x0, sol):
        return {"u0": sol.functions.u}

    @model.dt_variables
    def dt_variables(sol):
        return {"c": -sol.params.a * sol.extractors.u0}

    @model.initial_condition_variables
    def initial_condition_variables(sol):
        return {"c": sol.params.a}

    @model.readout
    def readout(x0, sol):
        return {"x0": x0[0], "c": sol.variables.c, "u0": sol.extractors.u0}

    return model
