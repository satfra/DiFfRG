#pragma once

#include "DiFfRG/physics/interpolation.hh"
#include "DiFfRG/physics/physics.hh"
#include "numtracer/sun/sun_data.hpp"
#ifndef NT_TRACE_COMPLEX
#define NT_TRACE_COMPLEX DiFfRG::complex<double>
#endif
#include "kernels.hh"
#include "numtrace_verdict.hh"

namespace DiFfRG
{
  template <typename REG> class ZSig_kernel
  {
  public:
    using Regulator = REG;

    static constexpr bool has_pre = true;

#if NT_ZSIG_VERDICT == 2 // Pure: the Complex -> Re projection is exact
    template <typename T11, typename T12, typename T13, typename T14, typename T15>
    static KOKKOS_INLINE_FUNCTION auto kernel(const double &l1, const double &cos1, const double &f0, const double &p0,
                                              const double &p, const double &k, const double &T, const double &hPhi,
                                              const double &etaPi0, const double &rhoPhi, const T11 &d1V,
                                              const T12 &d2V, const T13 &d3V, const T14 &ZPi, const T15 &ZSig);
    static constexpr std::array<bool, 15> pre_reads{true, false, true, false, false, true, true, true,
                                                    true, true,  true, true,  false, true, true};
    template <typename T11, typename T12, typename T13, typename T14, typename T15>
    static KOKKOS_INLINE_FUNCTION auto pre(const double &l1, const double &cos1, const double &f0, const double &p0,
                                           const double &p, const double &k, const double &T, const double &hPhi,
                                           const double &etaPi0, const double &rhoPhi, const T11 &d1V, const T12 &d2V,
                                           const T13 &d3V, const T14 &ZPi, const T15 &ZSig);
    template <typename TP_, typename T11, typename T12, typename T13, typename T14, typename T15>
    static KOKKOS_INLINE_FUNCTION auto
    post(const TP_ &P_, const double &l1, const double &cos1, const double &f0, const double &p0, const double &p,
         const double &k, const double &T, const double &hPhi, const double &etaPi0, const double &rhoPhi,
         const T11 &d1V, const T12 &d2V, const T13 &d3V, const T14 &ZPi, const T15 &ZSig);
#elif NT_ZSIG_VERDICT == 1 // RePart: real value via complex trace(s), re/im split
    template <typename T11, typename T12, typename T13, typename T14, typename T15>
    static KOKKOS_INLINE_FUNCTION auto kernel(const double &l1, const double &cos1, const double &f0, const double &p0,
                                              const double &p, const double &k, const double &T, const double &hPhi,
                                              const double &etaPi0, const double &rhoPhi, const T11 &d1V,
                                              const T12 &d2V, const T13 &d3V, const T14 &ZPi, const T15 &ZSig);
    static constexpr std::array<bool, 15> pre_reads{true, false, true, false, false, true, true, true,
                                                    true, true,  true, true,  false, true, true};
    template <typename T11, typename T12, typename T13, typename T14, typename T15>
    static KOKKOS_INLINE_FUNCTION auto pre(const double &l1, const double &cos1, const double &f0, const double &p0,
                                           const double &p, const double &k, const double &T, const double &hPhi,
                                           const double &etaPi0, const double &rhoPhi, const T11 &d1V, const T12 &d2V,
                                           const T13 &d3V, const T14 &ZPi, const T15 &ZSig);
    template <typename TP_, typename T11, typename T12, typename T13, typename T14, typename T15>
    static KOKKOS_INLINE_FUNCTION auto
    post(const TP_ &P_, const double &l1, const double &cos1, const double &f0, const double &p0, const double &p,
         const double &k, const double &T, const double &hPhi, const double &etaPi0, const double &rhoPhi,
         const T11 &d1V, const T12 &d2V, const T13 &d3V, const T14 &ZPi, const T15 &ZSig);
#else                      // the imaginary part survives: genuinely complex
    template <typename T11, typename T12, typename T13, typename T14, typename T15>
    static KOKKOS_INLINE_FUNCTION auto kernel(const double &l1, const double &cos1, const double &f0, const double &p0,
                                              const double &p, const double &k, const double &T, const double &hPhi,
                                              const double &etaPi0, const double &rhoPhi, const T11 &d1V,
                                              const T12 &d2V, const T13 &d3V, const T14 &ZPi, const T15 &ZSig);
    static constexpr std::array<bool, 15> pre_reads{true, false, true, false, false, true, true, true,
                                                    true, true,  true, true,  false, true, true};
    template <typename T11, typename T12, typename T13, typename T14, typename T15>
    static KOKKOS_INLINE_FUNCTION auto pre(const double &l1, const double &cos1, const double &f0, const double &p0,
                                           const double &p, const double &k, const double &T, const double &hPhi,
                                           const double &etaPi0, const double &rhoPhi, const T11 &d1V, const T12 &d2V,
                                           const T13 &d3V, const T14 &ZPi, const T15 &ZSig);
    template <typename TP_, typename T11, typename T12, typename T13, typename T14, typename T15>
    static KOKKOS_INLINE_FUNCTION auto
    post(const TP_ &P_, const double &l1, const double &cos1, const double &f0, const double &p0, const double &p,
         const double &k, const double &T, const double &hPhi, const double &etaPi0, const double &rhoPhi,
         const T11 &d1V, const T12 &d2V, const T13 &d3V, const T14 &ZPi, const T15 &ZSig);
#endif

    template <typename T8, typename T9, typename T10, typename T11, typename T12>
    static KOKKOS_INLINE_FUNCTION auto constant(const double &p0, const double &p, const double &k, const double &T,
                                                const double &hPhi, const double &etaPi0, const double &rhoPhi,
                                                const T8 &d1V, const T9 &d2V, const T10 &d3V, const T11 &ZPi,
                                                const T12 &ZSig)
    {
      using namespace DiFfRG;
      using namespace DiFfRG::compute;
      using namespace numtracer;
      const auto _interp1 = ZSig(p0, p);
      return _interp1 * etaPi0;
    }

  private:
    static KOKKOS_INLINE_FUNCTION auto RB(const auto &k2, const auto &p2) { return REG::RB(k2, p2); }
    static KOKKOS_INLINE_FUNCTION auto RF(const auto &k2, const auto &p2) { return REG::RF(k2, p2); }
    static KOKKOS_INLINE_FUNCTION auto RBdot(const auto &k2, const auto &p2) { return REG::RBdot(k2, p2); }
    static KOKKOS_INLINE_FUNCTION auto RFdot(const auto &k2, const auto &p2) { return REG::RFdot(k2, p2); }
    static KOKKOS_INLINE_FUNCTION auto dq2RB(const auto &k2, const auto &p2) { return REG::dq2RB(k2, p2); }
    static KOKKOS_INLINE_FUNCTION auto dq2RF(const auto &k2, const auto &p2) { return REG::dq2RF(k2, p2); }

    static KOKKOS_INLINE_FUNCTION double ntRe(double x) { return x; }
    static KOKKOS_INLINE_FUNCTION double ntIm(double) { return 0.0; }
    template <class T> static KOKKOS_INLINE_FUNCTION auto ntRe(const T &z) -> decltype(z.real()) { return z.real(); }
    template <class T>
    static KOKKOS_INLINE_FUNCTION auto ntRe(const T &z) -> decltype(real(z))
      requires(!requires { z.real(); })
    {
      return real(z);
    }
    template <class T> static KOKKOS_INLINE_FUNCTION auto ntIm(const T &z) -> decltype(z.imag()) { return z.imag(); }
    template <class T>
    static KOKKOS_INLINE_FUNCTION auto ntIm(const T &z) -> decltype(imag(z))
      requires(!requires { z.imag(); })
    {
      return imag(z);
    }
  };
} // namespace DiFfRG
using DiFfRG::ZSig_kernel;