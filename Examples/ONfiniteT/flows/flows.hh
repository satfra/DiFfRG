#pragma once

#include "./V/V.hh"
#include "./V_pion/V_pion.hh"
#include "./V_sigma/V_sigma.hh"
#include "DiFfRG/common/utils.hh"
#include "DiFfRG/physics/integration.hh"

class ONFiniteTFlows
{
public:
  ONFiniteTFlows(const DiFfRG::ConfigTree &config);

  void set_k(const double k);

  void set_T(const double T);

  void set_typical_E(const double E);

  void set_light_E(const double E);

  void set_x_extent(const double x_extent);

  DiFfRG::QuadratureProvider quadrature_provider;

  V_integrator V;

  V_pion_integrator V_pion;

  V_sigma_integrator V_sigma;
};