"""O(N) model in d = 3 with a Litim regulator, on the Kurganov-Tadmor finite-volume scheme.

u = d_rho V flows as a conservation law: the N - 1 Goldstone modes give the advective flux, the radial mode
(whose mass contains d_rho u) the diffusive one. A flowing variable A integrates m^2_sigma at the EoM, and
the readouts land in the HDF5 output. See Tutorials/tut5 for the same model in C++.
"""
import numpy as np

import DiFfRG as dm

model = dm.Model("ON_KT", dim=1, functions=["u"], variables=["A"], extractors=["m2_sigma"])
model.parameters(N=2.0, lambda2=0.04857, lambda4=-0.5, lambda6=1.0)


def loop(k, m2):
    """One mode's contribution to the flux: Litim regulator in d = 3."""
    return k**5 / (6 * np.pi**2 * (k**2 + m2))


@model.initial_condition
def initial_condition(x, sol):
    p, rho = sol.params, x[0]
    return {"u": p.lambda2 + 2 * p.lambda4 * rho + 4 * p.lambda6 * rho**2}


@model.flux
def flux(x, sol):
    return {"u": [(sol.params.N - 1) * loop(sol.k, sol.functions.u)]}


@model.diffusion_flux
def diffusion_flux(x, sol):
    return {"u": [loop(sol.k, sol.functions.u + 2 * x[0] * sol.derivatives.u[0])]}


@model.extract
def extract(x0, sol):
    return {"m2_sigma": sol.functions.u + 2 * x0[0] * sol.derivatives.u[0]}


@model.dt_variables
def dt_variables(sol):
    return {"A": -sol.extractors.m2_sigma}  # returns -dt A, so dt A = m2_sigma


@model.readout
def readout(x0, sol):
    return {"sigma": np.sqrt(2 * x0[0]), "m2_sigma": sol.extractors.m2_sigma, "A": sol.variables.A}


if __name__ == "__main__":
    flow = model.build(discretization="KT", stepper="IDA_ABM")
    params = flow.parameters()
    params.physical.Lambda = 1.0
    params.discretization.grid.x_grid = "0:2e-5:0.02, 0.02:5e-4:0.2, 0.2:5e-3:1.0"
    params.timestepping.update(final_time=5.0, output_dt=0.1)
    params.timestepping.implicit.update(dt=1e-6, rel_tol=1e-8, abs_tol=1e-12)
    params.timestepping.explicit.dt = 0.05
    result = flow.run(params)
    print(f"k = {result.k[-1]:.3g}: sigma = {result.scalars['sigma'][-1]:.4g}, A = {result.scalars['A'][-1]:.4g}")
