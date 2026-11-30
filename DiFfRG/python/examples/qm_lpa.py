"""Quark-meson model in the local potential approximation, at finite temperature and chemical potential.

The same model as Tutorials/tut2, with the Litim threshold functions; u(rho) = dU/drho on the field space
rho = phi^2 / 2.
"""
import numpy as np

import DiFfRG as dm
from DiFfRG.model.physics import lB, lF

model = dm.Model("QM_LPA", dim=1, functions=["u"])
model.parameters(Nf=2, Nc=3, muq=0.0, m2Phi=0.0, lambdaPhi=72, hPhi=7.2)


@model.initial_condition
def initial_condition(x, sol):
    p = sol.params
    return {"u": p.m2Phi + p.lambdaPhi / 2 * x[0]}


@model.flux
def flux(x, sol):
    p, k, rho = sol.params, sol.k, x[0]
    m2_pion = sol.functions.u
    m2_sigma = sol.functions.u + 2 * rho * sol.derivatives.u[0]
    m2_quark = p.hPhi**2 * rho / p.Nf
    pion = (p.Nf**2 - 1) * lB(0, m2_pion / k**2, k, p.T, 4)
    sigma = lB(0, m2_sigma / k**2, k, p.T, 4)
    quark = -4 * p.Nc * p.Nf * lF(0, m2_quark / k**2, k, p.T, p.muq, 4)
    return {"u": [k**4 / (4 * np.pi**2) * (pion + sigma + quark)]}


if __name__ == "__main__":
    flow = model.build(discretization="CG", stepper="IDA")
    params = flow.parameters()
    params.physical.update(Lambda=0.6, T=0.01)
    params.discretization.update(fe_order=3, grid={"x_grid": "0:5e-5:5e-3, 5e-3:1e-3:1e-2"})
    params.timestepping.final_time = 5.0
    result = flow.run(params)
    final = result.functions["u"].final()
    print(f"t = {final.t:.3f}: u(rho=0) = {final.values[np.argmin(final.x[:, 0])]:.6g}")
