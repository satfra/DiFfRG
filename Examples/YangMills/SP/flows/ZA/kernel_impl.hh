#pragma once

#include "kernel.hh"

namespace DiFfRG
{
  template <typename _Regulator>
  KOKKOS_INLINE_FUNCTION double ZA_kernel<_Regulator>::kernel(
      const double &l1, const double &cos1, const double &p, const double &k,
      const DiFfRG::kernel_handle_t<SplineInterpolator1D<double, FocusedLogCoordinates1D<double>>, double> &ZA3,
      const DiFfRG::kernel_handle_t<SplineInterpolator1D<double, FocusedLogCoordinates1D<double>>, double> &ZAcbc,
      const DiFfRG::kernel_handle_t<SplineInterpolator1D<double, FocusedLogCoordinates1D<double>>, double> &ZA4,
      const DiFfRG::kernel_handle_t<SplineInterpolator1D<double, FocusedLogCoordinates1D<double>>, double> &dtZc,
      const DiFfRG::kernel_handle_t<SplineInterpolator1D<double, FocusedLogCoordinates1D<double>>, double> &Zc,
      const DiFfRG::kernel_handle_t<SplineInterpolator1D<double, FocusedLogCoordinates1D<double>>, double> &dtZA,
      const DiFfRG::kernel_handle_t<SplineInterpolator1D<double, FocusedLogCoordinates1D<double>>, double> &ZA)
  {
    using namespace DiFfRG;
    using namespace DiFfRG::compute;
    const auto _interp1 = dtZA(pow(1. + powr<6>(k), 0.16666666666666666667));
    const auto _interp2 = RB(powr<2>(k), powr<2>(l1));
    const auto _interp3 = RBdot(powr<2>(k), powr<2>(l1));
    const auto _interp4 = ZA(pow(1. + powr<6>(k), 0.16666666666666666667));
    const auto _interp5 = ZA(1.02 * pow(1. + powr<6>(k), 0.16666666666666666667));
    const auto _interp6 = ZA(l1);
    const auto _interp7 = RB(powr<2>(k), powr<2>(l1) - 2. * cos1 * l1 * p + powr<2>(p));
    const auto _interp8 = ZA(sqrt(powr<2>(l1) - 2. * cos1 * l1 * p + powr<2>(p)));
    const auto _interp9 = ZA3(0.816496580927726 * sqrt(powr<2>(l1) - cos1 * l1 * p + powr<2>(p)));
    const auto _interp10 = ZA4(0.7071067811865475 * sqrt(powr<2>(l1) + powr<2>(p)));
    const auto _interp11 = ZAcbc(0.816496580927726 * sqrt(powr<2>(l1) - cos1 * l1 * p + powr<2>(p)));
    const auto _interp12 = dtZc(k);
    const auto _interp13 = Zc(k);
    const auto _interp14 = Zc(1.02 * k);
    const auto _interp15 = Zc(l1);
    const auto _interp16 = Zc(sqrt(powr<2>(l1) - 2. * cos1 * l1 * p + powr<2>(p)));
    const auto _den1 = powr<-1>(1. + powr<6>(k));
    const auto _den2 = powr<-1>(1. + powr<6>(k));
    const auto _den3 = powr<-2>(_interp13 * _interp2 + _interp15 * powr<2>(l1));
    const auto _den4 = powr<-2>(_interp2 * _interp4 + _interp6 * powr<2>(l1));
    const auto _den5 = powr<-1>(powr<2>(l1) - 2. * cos1 * l1 * p + powr<2>(p));
    const auto _den6 = powr<-1>(_interp13 * _interp7 + _interp16 * (powr<2>(l1) - 2. * cos1 * l1 * p + powr<2>(p)));
    const auto _den7 = powr<-1>(_interp4 * _interp7 + _interp8 * (powr<2>(l1) - 2. * cos1 * l1 * p + powr<2>(p)));
    const auto _cse1 = -6. * powr<2>(cos1);
    const auto _cse2 = 6. + _cse1;
    const auto _cse3 = 3. * powr<2>(cos1);
    const auto _cse4 = -3. + _cse3;
    const auto _cse5 = powr<-2>(p);
    return fma(-1.,
               _cse5 * _den4 * _interp10 * (7. - powr<2>(cos1)) *
                   (_interp3 * _interp4 + _interp2 * (_interp1 + 50. * _den1 * (-_interp4 + _interp5) * powr<6>(k))),
               fma(2.,
                   _cse5 * _den3 * _den6 * powr<2>(_interp11) *
                       (_interp12 * _interp2 + (-50. * _interp13 + 50. * _interp14) * _interp2 + _interp13 * _interp3) *
                       (-1. + powr<2>(cos1)) * powr<2>(l1),
                   fma(-4.,
                       _cse5 * _den2 * _den4 * _den5 * _den7 * powr<2>(_interp9) *
                           (_interp2 * (-50. * _interp4 + 50. * _interp5) * powr<6>(k) +
                            _interp3 * _interp4 * (1. + powr<6>(k)) + _interp1 * _interp2 * (1. + 1. * powr<6>(k))) *
                           (_cse4 * powr<-2>(_cse5) +
                            powr<-1>(_cse5) * (-8. + 7. * powr<2>(cos1) + powr<4>(cos1)) * powr<2>(l1) +
                            _cse4 * powr<4>(l1) + _cse2 * cos1 * powr<3>(l1) * p + _cse2 * cos1 * l1 * powr<3>(p)),
                       0.)));
  }
} // namespace DiFfRG
