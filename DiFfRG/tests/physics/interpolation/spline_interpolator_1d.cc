#define CATCH_CONFIG_MAIN
#include <catch2/catch_all.hpp>

#include <DiFfRG/common/init.hh>
#include <DiFfRG/common/math.hh>
#include <DiFfRG/common/types.hh>
#include <DiFfRG/physics/interpolation.hh>

using namespace DiFfRG;

// The GPU result is checked against a reference computed with the host's math library; on an AMD GPU
// (ROCm's device math) the two were seen to differ by 127 eps.
template <typename ctype> constexpr ctype gpu_precision = std::numeric_limits<ctype>::epsilon() * 1e3;

TEST_CASE("Test template constraints for SplineInterpolator1D", "[interpolator]")
{
  STATIC_REQUIRE(is_interpolator<SplineInterpolator1D<double, LinCoordinates>>);
  STATIC_REQUIRE(is_interpolator<SplineInterpolator1D<complex<double>, LinCoordinates>>);
  STATIC_REQUIRE(is_interpolator<SplineInterpolator1D<autodiff::real, LinCoordinates>>);
  STATIC_REQUIRE(is_interpolator<SplineInterpolator1D<cxreal, LinCoordinates>>);

  STATIC_REQUIRE(is_interpolator<SplineInterpolator1D<double, FocusedLogCoordinates>>);
  STATIC_REQUIRE(is_interpolator<SplineInterpolator1D<complex<double>, FocusedLogCoordinates>>);
  STATIC_REQUIRE(is_interpolator<SplineInterpolator1D<autodiff::real, FocusedLogCoordinates>>);
  STATIC_REQUIRE(is_interpolator<SplineInterpolator1D<cxreal, FocusedLogCoordinates>>);

  STATIC_REQUIRE(!is_interpolator<int>);
  STATIC_REQUIRE(!is_interpolator<std::array<double, 3>>);
}

TEMPLATE_TEST_CASE("Test 1D spline interpolation on focused logarithmic coordinates",
                   "[float][double][complex][autodiff]", double, complex<double>, autodiff::real, cxreal)
{
  using T = TestType;
  DiFfRG::Init();

  using ctype = typename get_type::ctype<T>;

  const ctype p_start = GENERATE(take(2, random(1e-6, 1e-2)));
  const ctype p_stop = GENERATE(take(2, random(1, 100))) + p_start;
  const int p_size = GENERATE(take(2, random(10, 100)));
  const ctype p_center = p_start + GENERATE(take(2, random(0.1, 0.9))) * (p_stop - p_start);
  const ctype p_focus = GENERATE(take(3, random(0., 5.)));

  std::vector<T> in_data(p_size);
  for (int j = 0; j < p_size; ++j)
    in_data[j] = j;
  FocusedLogCoordinates1D<ctype> coords(p_size, p_start, p_stop, p_center, p_focus);
  SplineInterpolator1D<T, FocusedLogCoordinates1D<ctype>> interpolator(coords);
  interpolator.update(in_data.data());

  const int n_el = GENERATE(take(2, random(2, 200)));
  const ctype p_pt = (p_start + GENERATE(take(10, random(0., 1.))) * (p_stop - p_start));

  const auto res_host = interpolator(p_pt) * ctype(n_el);

  auto p_idx = coords.backward(p_pt);
  p_idx = std::max((ctype)0, std::min(p_idx, ctype(p_size)));
  const auto res_local = (in_data[std::floor(p_idx)] +
                          (p_idx - std::floor(p_idx)) * (in_data[std::ceil(p_idx)] - in_data[std::floor(p_idx)])) *
                         ctype(n_el);
  constexpr ctype expected_precision = std::numeric_limits<ctype>::epsilon() * 1e2;
  if (!is_close(res_host, res_local, expected_precision))
    std::cout << "host: " << res_host << " local: " << res_local << std::endl;
  CHECK(is_close(res_host, res_local, expected_precision));

  // the same coordinate must also work from device code, where backward() is the hot path
  SplineInterpolator1D<T, FocusedLogCoordinates1D<ctype>> gpu_interpolator(coords);
  gpu_interpolator.update(in_data.data());
  T res_gpu;
  Kokkos::parallel_reduce(
      "Get one point", Kokkos::RangePolicy(0, n_el),
      KOKKOS_LAMBDA(const uint, T &update) { update += gpu_interpolator(p_pt); }, res_gpu);
  if (!is_close(res_gpu, res_local, gpu_precision<ctype>))
    std::cout << "gpu: " << res_gpu << " local: " << res_local << std::endl;
  CHECK(is_close(res_gpu, res_local, gpu_precision<ctype>));
}

TEMPLATE_TEST_CASE("Test 1D spline interpolation", "[float][double][complex][autodiff]", double, complex<double>,
                   autodiff::real, cxreal)
{
  using T = TestType;
  DiFfRG::Init();

  using ctype = typename get_type::ctype<T>;

  const ctype p_start = GENERATE(take(3, random(1e-6, 1e-1)));
  const ctype p_stop = GENERATE(take(3, random(1, 100))) + p_start;
  const int p_size = GENERATE(take(3, random(10, 100)));
  const ctype p_bias = GENERATE(take(3, random(1., 10.)));

  std::vector<T> in_data(p_size);
  for (int j = 0; j < p_size; ++j)
    in_data[j] = j;
  LogarithmicCoordinates1D<ctype> coords(p_size, p_start, p_stop, p_bias);
  SplineInterpolator1D<T, LogarithmicCoordinates1D<ctype>> interpolator(coords);
  interpolator.update(in_data.data());

  const int n_el = GENERATE(take(3, random(2, 200)));
  const ctype p_pt = (p_start + GENERATE(take(10, random(0., 1.))) * (p_stop - p_start));

  const auto res_host = interpolator(p_pt) * ctype(n_el);

  auto p_idx = coords.backward(p_pt);
  p_idx = std::max((ctype)0, std::min(p_idx, ctype(p_size)));
  const auto res_local = (in_data[std::floor(p_idx)] +
                          (p_idx - std::floor(p_idx)) * (in_data[std::ceil(p_idx)] - in_data[std::floor(p_idx)])) *
                         ctype(n_el);
  constexpr ctype expected_precision = std::numeric_limits<ctype>::epsilon() * 1e2;
  if (!is_close(res_host, res_local, expected_precision))
    std::cout << "host: " << res_host << " local: " << res_local << std::endl;
  CHECK(is_close(res_host, res_local, expected_precision));
}

TEMPLATE_TEST_CASE("Test GPU 1D spline interpolation", "[float][double][complex][autodiff]", double, complex<double>,
                   autodiff::real, cxreal)
{
  using T = TestType;
  DiFfRG::Init();

  using ctype = typename get_type::ctype<T>;

  const ctype p_start = GENERATE(take(3, random(1e-6, 1e-1)));
  const ctype p_stop = GENERATE(take(3, random(1, 100))) + p_start;
  const int p_size = GENERATE(take(3, random(10, 100)));
  const ctype p_bias = GENERATE(take(3, random(1., 10.)));

  std::vector<T> in_data(p_size);
  for (int j = 0; j < p_size; ++j)
    in_data[j] = j;
  LogarithmicCoordinates1D<ctype> coords(p_size, p_start, p_stop, p_bias);
  SplineInterpolator1D<T, LogarithmicCoordinates1D<ctype>> interpolator(coords);
  interpolator.update(in_data.data());

  const int n_el = GENERATE(take(3, random(2, 200)));
  const ctype p_pt = (p_start + GENERATE(take(10, random(0., 1.))) * (p_stop - p_start));

  // Moving back and forth should not affect the data!
  const auto res_host = interpolator(p_pt) * ctype(n_el);

  auto p_idx = coords.backward(p_pt);
  p_idx = std::max((ctype)0, std::min(p_idx, ctype(p_size)));
  const auto res_local = (in_data[std::floor(p_idx)] +
                          (p_idx - std::floor(p_idx)) * (in_data[std::ceil(p_idx)] - in_data[std::floor(p_idx)])) *
                         ctype(n_el);

  T res_gpu;
  Kokkos::parallel_reduce(
      "Get one point", Kokkos::RangePolicy(0, n_el),
      KOKKOS_LAMBDA(const uint, T &update) { update += interpolator(p_pt); }, res_gpu);

  constexpr ctype expected_precision = std::numeric_limits<ctype>::epsilon() * 1e2;
  if (!is_close(res_host, res_local, expected_precision))
    std::cout << "host: " << res_host << " local: " << res_local << std::endl;
  if (!is_close(res_gpu, res_local, gpu_precision<ctype>))
    std::cout << "gpu: " << res_gpu << " local: " << res_local << std::endl;
  CHECK(is_close(res_host, res_local, expected_precision));
  CHECK(is_close(res_gpu, res_local, gpu_precision<ctype>));
}


TEST_CASE("Clamped 1D spline reproduces a cubic", "[interpolator]")
{
  DiFfRG::Init();

  // On a unit-spaced grid with the exact end slopes, the clamped cubic spline is the cubic itself.
  const auto f = [](double x) { return x * x * x - 2. * x * x; };
  const size_t n = 11;
  std::vector<double> in_data(n);
  for (size_t j = 0; j < n; ++j)
    in_data[j] = f(double(j));
  LinearCoordinates1D<double> coords(n, 0., double(n - 1));
  SplineInterpolator1D<double, LinearCoordinates1D<double>> interpolator(coords);
  interpolator.update(in_data.data(), 0., 3. * 100. - 4. * 10.);

  for (const double x : {0.1, 0.25, 3.25, 4.5, 6.7, 9.9})
    CHECK(is_close(interpolator(x), f(x), 1e-10));
}

TEST_CASE("Upper tail of a 1D spline continues a + b / x^2", "[interpolator]")
{
  DiFfRG::Init();

  // Z(p) = 1 + m2 / p^2 on a focused logarithmic grid: the n = 2 tail is exact above the grid.
  const double m2 = -4734.;
  const auto f = [&](double x) { return 1. + m2 / (x * x); };
  FocusedLogCoordinates1D<double> coords(64, 0.005, 250., 1., 2.);
  std::vector<double> in_data(coords.size());
  for (size_t j = 0; j < coords.size(); ++j)
    in_data[j] = f(coords.forward(j));
  SplineInterpolator1D<double, FocusedLogCoordinates1D<double>> interpolator(coords);
  interpolator.update(in_data.data());
  const double z_max = interpolator(250.), z_in = interpolator(100.);
  CHECK(is_close(interpolator(1000.), z_max, 1e-14)); // constant extrapolation by default

  interpolator.set_upper_tail(2);
  const auto h64 = interpolator.handle<double>();
  const auto h32 = interpolator.handle<float>();
  for (const double x : {251., 400., 779., 1000., 1e4}) {
    CHECK(is_close(interpolator(x), f(x), 1e-12));
    CHECK(is_close(h64(x), f(x), 1e-12));
    CHECK(is_close(double(h32(float(x))), f(x), 1e-5));
    double res_gpu = 0.;
    Kokkos::parallel_reduce(
        "tail", Kokkos::RangePolicy(0, 1), KOKKOS_LAMBDA(const uint, double &u) { u += interpolator(x); }, res_gpu);
    CHECK(is_close(res_gpu, f(x), 1e-12));
  }
  // inside the grid nothing changes, and new data moves the tail along
  CHECK(interpolator(100.) == z_in);
  for (auto &v : in_data)
    v *= 2.;
  interpolator.update(in_data.data());
  CHECK(is_close(h64(779.), 2. * f(779.), 1e-12));

  interpolator.set_upper_tail(0);
  CHECK(is_close(interpolator(1000.), 2. * z_max, 1e-14));
}

template <typename F> double evaluate_on_device(const F &f, const double x)
{
  double result = 0.;
  Kokkos::parallel_reduce(
      "evaluate", Kokkos::RangePolicy(0, 1), KOKKOS_LAMBDA(const uint, double &u) { u += f(x); }, result);
  return result;
}

TEST_CASE("Upper tail of a 1D spline reaches copies and handles taken before it is set", "[interpolator]")
{
  DiFfRG::Init();

  const double m2 = -4734.;
  const auto f = [&](double x) { return 1. + m2 / (x * x); };
  FocusedLogCoordinates1D<double> coords(64, 0.005, 250., 1., 2.);
  std::vector<double> in_data(coords.size());
  for (size_t j = 0; j < coords.size(); ++j)
    in_data[j] = f(coords.forward(j));
  SplineInterpolator1D<double, FocusedLogCoordinates1D<double>> interpolator(coords);
  interpolator.update(in_data.data());
  const double z_max = interpolator(250.);

  const auto copy = interpolator;
  const auto h64 = interpolator.handle<double>();
  const auto h32 = interpolator.handle<float>();

  interpolator.set_upper_tail(2);
  CHECK(is_close(copy(1000.), f(1000.), 1e-12));
  CHECK(is_close(h64(1000.), f(1000.), 1e-12));
  CHECK(is_close(double(h32(1000.f)), f(1000.), 1e-5));
  CHECK(is_close(evaluate_on_device(copy, 1000.), f(1000.), 1e-12));
  CHECK(is_close(evaluate_on_device(h64, 1000.), f(1000.), 1e-12));

  interpolator.set_upper_tail(0);
  CHECK(is_close(copy(1000.), z_max, 1e-14));
  CHECK(is_close(h64(1000.), z_max, 1e-14));
  CHECK(is_close(evaluate_on_device(copy, 1000.), z_max, 1e-14));
}
