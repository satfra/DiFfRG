#define CATCH_CONFIG_MAIN
#include <catch2/catch_all.hpp>

#include <DiFfRG/common/init.hh>
#include <DiFfRG/common/math.hh>
#include <DiFfRG/discretization/coordinates/coordinates.hh>
#include <DiFfRG/physics/integration/lattice/integrator_lat.hh>
#include <DiFfRG/physics/integration/map_completion.hh>
#include <DiFfRG/physics/regulators.hh>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <vector>

using namespace DiFfRG;

/**
 * Timings of IntegratorLat in the regimes of a lattice fRG, on a 4D isotropic lattice (a = 1):
 *   get        one sum of an LPA-type kernel, at several ka
 *   points     the same kernel at 400 values of m^2 through map_points()
 *   map        a two-point-type kernel at external momenta p along axis 1, few and many points
 * Not run by ctest: start it with the tag, `benchmark_integrator_lat "[.benchmark]"`.
 */
namespace
{
  using BenchRegulator = ExponentialRegulator<>;

  KOKKOS_FORCEINLINE_FUNCTION double hat2(const double q) { return 4. * powr<2>(Kokkos::sin(0.5 * q)); }

  /// Rdot / (q^2 + R + m^2) in the lattice momentum, even in every q_mu and symmetric under all permutations.
  struct LPAKernel {
    using Regulator = BenchRegulator;
    static constexpr std::array<bool, 4> lattice_even{{true, true, true, true}};
    static constexpr std::array<int, 4> lattice_permutation_blocks{{0, 0, 0, 0}};
    static constexpr std::array<bool, 4> lattice_regulated{{true, true, true, true}};

    static KOKKOS_FORCEINLINE_FUNCTION double kernel(const double q0, const double q1, const double q2, const double q3,
                                                     const double k, const double m2)
    {
      const double q2hat = hat2(q0) + hat2(q1) + hat2(q2) + hat2(q3);
      const double k2 = k * k;
      return Regulator::RBdot(k2, q2hat) / (q2hat + Regulator::RB(k2, q2hat) + m2);
    }
    static KOKKOS_FORCEINLINE_FUNCTION double constant(const double, const double) { return 0.; }
  };

  /// Rdot G(q)^2 [G(q + p e_1) + G(q - p e_1)]: even in every q_mu, symmetric in q0, q2, q3.
  struct TwoPointKernel {
    using Regulator = BenchRegulator;
    static constexpr std::array<bool, 4> lattice_even{{true, true, true, true}};
    static constexpr std::array<int, 4> lattice_permutation_blocks{{0, 1, 0, 0}};
    static constexpr std::array<bool, 4> lattice_regulated{{true, true, true, true}};

    static KOKKOS_FORCEINLINE_FUNCTION double G(const double q2hat, const double k2, const double m2)
    {
      return 1. / (q2hat + Regulator::RB(k2, q2hat) + m2);
    }
    static KOKKOS_FORCEINLINE_FUNCTION double kernel(const double q0, const double q1, const double q2, const double q3,
                                                     const double p, const double k, const double m2)
    {
      const double k2 = k * k;
      const double rest = hat2(q0) + hat2(q2) + hat2(q3);
      const double q2hat = rest + hat2(q1);
      const double g = G(q2hat, k2, m2);
      return Regulator::RBdot(k2, q2hat) * g * g * (G(rest + hat2(q1 + p), k2, m2) + G(rest + hat2(q1 - p), k2, m2));
    }
    static KOKKOS_FORCEINLINE_FUNCTION double constant(const double, const double, const double) { return 0.; }
  };

  /// Median wall time of f() in microseconds, over at least 5 calls and 0.3 s, after two warm-up calls.
  template <typename F> double median_us(const F &f)
  {
    f();
    f();
    std::vector<double> t;
    double total = 0.;
    while (t.size() < 5 || (total < 0.3e6 && t.size() < 200)) {
      const auto start = std::chrono::steady_clock::now();
      f();
      Kokkos::fence();
      const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
      t.push_back(us);
      total += us;
    }
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
  }

  void row(const char *regime, const char *exec, const uint N, const double ka, const size_t points, const double us)
  {
    std::printf("%-8s %-5s N=%-3u ka=%-5.2f points=%-5zu %12.1f us\n", regime, exec, N, ka, points, us);
    std::fflush(stdout);
  }

  template <typename Exec> void run_all(const char *exec_name, const std::vector<uint> &sizes)
  {
    const double m2 = 0.1;
    for (const uint N : sizes) {
      for (const double ka : {2., 1., 0.5, 0.25}) {
        IntegratorLat<4, double, LPAKernel, Exec> integrator({{N, N}}, {{1., 1.}});
        integrator.set_k(ka);
        double r = 0.;
        row("get", exec_name, N, ka, 1, median_us([&] { integrator.get(r, ka, m2); }));
      }

      for (const double ka : {1., 0.25}) {
        IntegratorLat<4, double, LPAKernel, Exec> integrator({{N, N}}, {{1., 1.}});
        integrator.set_k(ka);
        const size_t n = 400;
        std::vector<double> m2s(n), dest(n);
        for (size_t i = 0; i < n; ++i)
          m2s[i] = 0.01 + 0.5 * double(i) / n;
        row("points", exec_name, N, ka, n,
            median_us([&] { integrator.map_points(PointSpan<double>(dest), ka, PointSpan<const double>(m2s)); }));
      }

      for (const size_t n : {size_t(100), size_t(1500)}) {
        if (n > 100 && N > 16) continue;
        for (const double ka : {1., 0.25}) {
          IntegratorLat<4, double, TwoPointKernel, Exec> integrator({{N, N}}, {{1., 1.}});
          integrator.set_k(ka);
          const LinearCoordinates1D<double> coordinates(n, 0., M_PI);
          std::vector<double> dest(n);
          row("map", exec_name, N, ka, n, median_us([&] {
                integrator.map_dist(dest.data(), coordinates, ka, m2);
                flush_maps();
              }));
        }
      }
    }
  }
} // namespace

TEST_CASE("Benchmark lattice integrators", "[.benchmark][lattice]")
{
  DiFfRG::Init();
  run_all<GPU_exec>("GPU", {16, 32});
  run_all<TBB_exec>("TBB", {16, 32});
}
