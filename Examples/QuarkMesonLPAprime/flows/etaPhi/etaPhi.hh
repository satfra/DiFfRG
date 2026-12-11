#pragma once

#include "DiFfRG/physics/integration.hh"
#include "DiFfRG/physics/interpolation.hh"
#include "DiFfRG/physics/physics.hh"
#include "kernel.hh"

namespace DiFfRG
{

  class etaPhi_integrator
  {
  public:
    etaPhi_integrator(DiFfRG::QuadratureProvider &quadrature_provider, const DiFfRG::ConfigTree &config);

    using Regulator = DiFfRG::PolynomialExpRegulator<>;

    Integrator_fT_p2_1ang<4, double, etaPhi_kernel<Regulator>, DiFfRG::TBB_exec> integrator;

    Integrator_fT_p2_1ang<4, autodiff::real, etaPhi_kernel<Regulator>, DiFfRG::TBB_exec> integrator_AD;

    Integrator_fT_p2_1ang<4, autodiff::Real<2, double>, etaPhi_kernel<Regulator>, DiFfRG::TBB_exec> integrator_AD2;

    void get(double &dest, const double &k, const double &p, const double &p0f, const double &Nf, const double &Nc,
             const double &T, const double &muq, const double &etaQ, const double &etaPhi, const double &hPhi,
             const double &d1V, const double &d2V, const double &d3V, const double &rhoPhi);

    template <typename IT, typename... T> void get(IT &dest, const device::tuple<T...> &args)
    {
      device::apply([&](const auto... t) { get(dest, t...); }, args);
    }

    void get(autodiff::real &dest, const double &k, const double &p, const double &p0f, const double &Nf,
             const double &Nc, const double &T, const double &muq, const autodiff::real &etaQ,
             const autodiff::real &etaPhi, const autodiff::real &hPhi, const autodiff::real &d1V,
             const autodiff::real &d2V, const autodiff::real &d3V, const double &rhoPhi);

    void get(autodiff::Real<2, double> &dest, const double &k, const double &p, const double &p0f, const double &Nf,
             const double &Nc, const double &T, const double &muq, const autodiff::Real<2, double> &etaQ,
             const autodiff::Real<2, double> &etaPhi, const autodiff::Real<2, double> &hPhi,
             const autodiff::Real<2, double> &d1V, const autodiff::Real<2, double> &d2V,
             const autodiff::Real<2, double> &d3V, const double &rhoPhi);

  private:
    DiFfRG::QuadratureProvider &quadrature_provider;
  };
} // namespace DiFfRG
using DiFfRG::etaPhi_integrator;