#define CATCH_CONFIG_MAIN
#include <catch2/catch_all.hpp>

#include <DiFfRG/common/init.hh>
#include <DiFfRG/discretization/coordinates/coordinates.hh>
#include <DiFfRG/physics/integration/finiteT/quadrature_integrator_fT.hh>
#include <DiFfRG/physics/integration/lattice/integrator_lat.hh>
#include <DiFfRG/physics/integration/quadrature_integrator.hh>

#include <array>
#include <atomic>
#include <cstring>
#include <deque>
#include <thread>
#include <type_traits>
#include <vector>

using namespace DiFfRG;

namespace
{
  /// Even in both variables, so that it is also a lattice kernel.
  struct Kernel {
    static KOKKOS_FORCEINLINE_FUNCTION double kernel(const double x, const double y, const double a)
    {
      return Kokkos::exp(-a * x * x) / (1. + y * y + a);
    }
    static KOKKOS_FORCEINLINE_FUNCTION double constant(const double a) { return a; }
  };

  /// Kernel in hoisted form, with a pre() table that depends on the argument.
  struct HoistedKernel : Kernel {
    static constexpr bool has_pre = true;
    // x, y, a
    static constexpr std::array<bool, 3> pre_reads{true, false, true};

    static KOKKOS_FORCEINLINE_FUNCTION auto pre(const double x, const double, const double a)
    {
      return device::make_tuple(Kokkos::exp(-a * x * x));
    }
    template <typename P>
    static KOKKOS_FORCEINLINE_FUNCTION double post(const P &pre, const double, const double y, const double a)
    {
      return device::get<0>(pre) / (1. + y * y + a);
    }
  };

  /// Kernel with a split frequency axis (see kernel_has_matsubara_split): the summand as a part of finite extent in q0
  /// and a tail.
  struct SplitKernel {
    static constexpr bool matsubara_split = true;

    static KOKKOS_FORCEINLINE_FUNCTION double kernel(const double x, const double q0, const double a)
    {
      return kernel_finite_extent(x, q0, a) + kernel_tail(x, q0, a);
    }
    static KOKKOS_FORCEINLINE_FUNCTION double kernel_finite_extent(const double x, const double q0, const double a)
    {
      return Kokkos::exp(-a * x * x - q0 * q0);
    }
    static KOKKOS_FORCEINLINE_FUNCTION double kernel_tail(const double x, const double q0, const double a)
    {
      return 1. / ((1. + x * x + a) * (1. + q0 * q0));
    }
    static KOKKOS_FORCEINLINE_FUNCTION double constant(const double a) { return a; }
  };

  bool same_bits(const double a, const double b) { return std::memcmp(&a, &b, sizeof(double)) == 0; }

  /// Thread t calls integrators[t]->get() at every argument, all threads at once; the results that differ from @p ref.
  template <typename I>
  size_t concurrent_mismatches(const std::vector<const I *> &integrators, const std::vector<double> &args,
                               const std::vector<double> &ref)
  {
    std::atomic<size_t> mismatches = 0;
    std::vector<std::thread> threads;
    for (size_t t = 0; t < integrators.size(); ++t)
      threads.emplace_back([&, t] {
        for (int rep = 0; rep < 20; ++rep)
          for (size_t k = 0; k < args.size(); ++k) {
            const size_t i = (k + t) % args.size();
            double result;
            integrators[t]->get(result, args[i]);
            if (!same_bits(result, ref[i])) ++mismatches;
          }
      });
    for (auto &thread : threads)
      thread.join();
    return mismatches;
  }

  /// get() from several threads on one instance, and on copies made (or assigned) after a first get(), against serial
  /// results.
  template <typename I> void check_concurrent_get(I &integrator)
  {
    constexpr size_t n_threads = 8;
    std::vector<double> args(32), ref(args.size());
    for (size_t i = 0; i < args.size(); ++i) {
      args[i] = 0.1 + 0.05 * i;
      integrator.get(ref[i], args[i]);
    }

    CHECK(concurrent_mismatches(std::vector<const I *>(n_threads, &integrator), args, ref) == 0);

    std::deque<I> copies;
    std::vector<const I *> own;
    for (size_t t = 0; t < n_threads; ++t)
      own.push_back(&copies.emplace_back(integrator));
    CHECK(concurrent_mismatches(own, args, ref) == 0);

    if constexpr (std::is_copy_assignable_v<I>) {
      for (auto &c : copies)
        c = integrator;
      CHECK(concurrent_mismatches(own, args, ref) == 0);
    }

    // An original and its copy in turn, at different arguments: each needs its own buffers and pre() table.
    double result;
    integrator.get(result, args[0]);
    const I copy = integrator;
    size_t mismatches = 0;
    for (size_t i = 1; i < args.size(); ++i) {
      integrator.get(result, args[i]);
      mismatches += !same_bits(result, ref[i]);
      copy.get(result, args[0]);
      mismatches += !same_bits(result, ref[0]);
    }
    CHECK(mismatches == 0);
  }

  /// map() of an original and its copy in turn, at different coordinates of equal size, against the original's
  /// results: each needs its own cache of the positions.
  template <typename I> void check_interleaved_map(I &integrator)
  {
    const size_t n = 16;
    const LinearCoordinates1D<double> first(n, 0.1, 0.5), second(n, 0.6, 1.);
    std::vector<double> ref_first(n), ref_second(n), result(n);
    integrator.map(ref_second.data(), second);
    integrator.map(ref_first.data(), first);

    I copy = integrator;
    size_t mismatches = 0;
    for (int rep = 0; rep < 2; ++rep) {
      integrator.map(result.data(), second);
      for (size_t i = 0; i < n; ++i)
        mismatches += !same_bits(result[i], ref_second[i]);
      copy.map(result.data(), first);
      for (size_t i = 0; i < n; ++i)
        mismatches += !same_bits(result[i], ref_first[i]);
    }
    CHECK(mismatches == 0);
  }

  /// set_T() on a copy of a finite-T integrator with a split frequency axis, and on the original: neither may change
  /// the other's frequency nodes.
  template <typename ExecutionSpace> void check_set_T_on_copy(QuadratureProvider &provider)
  {
    using Integrator = QuadratureIntegrator_fT<2, double, SplitKernel, ExecutionSpace>;
    Integrator integrator(provider, {{8}}, {{0.}}, {{2.}}, {{QuadratureType::legendre}}, 0.3, 1.);
    const double a = 0.5;
    double ref, result;
    integrator.get(ref, a);

    Integrator copy = integrator;
    copy.set_T(1.);
    // Not more nodes than before: node storage shared with the original would be overwritten in place, not replaced.
    REQUIRE(copy.get_matsubara_size() <= integrator.get_matsubara_size());
    integrator.get(result, a);
    CHECK(same_bits(result, ref));

    const Integrator other = integrator;
    integrator.set_T(1.);
    other.get(result, a);
    CHECK(same_bits(result, ref));
  }
} // namespace

TEST_CASE("Concurrent get() on one integrator and on its copies", "[integration][threads]")
{
  DiFfRG::Init();
  QuadratureProvider provider;

  const auto check = [&](auto execution_space) {
    using ExecutionSpace = decltype(execution_space);
    QuadratureIntegrator<2, double, HoistedKernel, ExecutionSpace> quadrature(
        provider, {{8, 4}}, {{0., -1.}}, {{2., 1.}}, {{QuadratureType::legendre, QuadratureType::legendre}});
    check_concurrent_get(quadrature);

    QuadratureIntegrator_fT<2, double, HoistedKernel, ExecutionSpace> finite_T(provider, {{8}}, {{0.}}, {{2.}},
                                                                               {{QuadratureType::legendre}}, 0.3, 1.);
    check_concurrent_get(finite_T);

    IntegratorLat<2, double, Kernel, ExecutionSpace> lattice({{4, 4}}, {{1., 1.}});
    check_concurrent_get(lattice);
  };

  SECTION("Kokkos host") { check(KokkosHost_exec()); }
  SECTION("TBB") { check(TBB_exec()); }
  SECTION("GPU") { check(GPU_exec()); }
}

TEST_CASE("map() on an integrator and on its copy at different coordinates", "[integration][copies]")
{
  DiFfRG::Init();
  QuadratureProvider provider;

  const auto check = [&](auto execution_space) {
    using ExecutionSpace = decltype(execution_space);
    QuadratureIntegrator<2, double, Kernel, ExecutionSpace> quadrature(
        provider, {{8, 4}}, {{0., -1.}}, {{2., 1.}}, {{QuadratureType::legendre, QuadratureType::legendre}});
    check_interleaved_map(quadrature);

    QuadratureIntegrator_fT<2, double, Kernel, ExecutionSpace> finite_T(provider, {{8}}, {{0.}}, {{2.}},
                                                                        {{QuadratureType::legendre}}, 0.3, 1.);
    check_interleaved_map(finite_T);

    IntegratorLat<2, double, Kernel, ExecutionSpace> lattice({{4, 4}}, {{1., 1.}});
    check_interleaved_map(lattice);
  };

  SECTION("Kokkos host") { check(KokkosHost_exec()); }
  SECTION("TBB") { check(TBB_exec()); }
  SECTION("GPU") { check(GPU_exec()); }
}

TEST_CASE("set_T() on a copy of a finite-T integrator with a split frequency axis", "[integration][copies]")
{
  DiFfRG::Init();
  QuadratureProvider provider;

  SECTION("Kokkos host") { check_set_T_on_copy<KokkosHost_exec>(provider); }
  SECTION("TBB") { check_set_T_on_copy<TBB_exec>(provider); }
  SECTION("GPU") { check_set_T_on_copy<GPU_exec>(provider); }
}
