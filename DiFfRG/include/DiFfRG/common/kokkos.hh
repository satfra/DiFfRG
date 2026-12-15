#pragma once

#include <DiFfRG/common/tuples.hh>
#include <Kokkos_Core.hpp>
#include <algorithm>
#include <array>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#ifdef KOKKOS_ENABLE_CUDA
#include <cuda/std/array>
#include <cuda/std/tuple>
#include <cuda/std/utility>
#include <cuda_runtime_api.h>
#elif defined(KOKKOS_ENABLE_HIP)
#include <array>
#include <hip/hip_runtime.h>
#include <tuple>
#include <utility>
#else
#include <array>
#include <tuple>
#include <utility>
#endif

/**
 * @file kokkos.hh
 * @brief Execution and memory spaces, and Kokkos helpers.
 *
 * Integrators and interpolators take the place where they run as a template parameter. Use
 * - `GPU_exec` / `GPU_memory`: the GPU if DiFfRG was built with one, otherwise the same as the host spaces,
 * - `TBB_exec`: the CPU, through the TBB thread pool (the usual CPU choice),
 * - `KokkosHost_exec`: Kokkos' own host backend, which is serial in a standard build,
 * - `CPU_memory`: host memory; identical to `KokkosHost_memory` and `TBB_memory`.
 *
 * @code
 * using Integrator = DiFfRG::QuadratureIntegrator<4, double, Kernel, DiFfRG::GPU_exec>;
 * @endcode
 */

namespace DiFfRG
{
  /**
   * @brief The CPU execution space: TBB, the one host thread pool DiFfRG runs on.
   *
   * Not a Kokkos backend but a tag that routes an integrator through tbb::parallel_for instead, so
   * that its work is stolen by the same arena the assemblers' parallel loops use. This is what every
   * production flow's CPU integrators are instantiated with, and it is optimal in conjunction with
   * the discretizations, whose cell loops it nests inside.
   *
   * Its sibling KokkosHost_exec is the *Kokkos* host backend, which is Kokkos::Serial unless the
   * build sets KOKKOS_THREADS=ON. Keeping it serial is deliberate: a second pool of spinning
   * workers on the same cores only contends with this one.
   */
  struct TBB_ExecutionSpace {
    using memory_space = Kokkos::DefaultHostExecutionSpace::memory_space;
    void fence() const {}
  };

  /// The execution and memory spaces DiFfRG uses, collected in one place; see the aliases below.
  class ExecutionSpaces
  {
  public:
    using GPU_exec_space = Kokkos::DefaultExecutionSpace;
    using GPU_memory_space = GPU_exec_space::memory_space;

    using KokkosHost_exec_space = Kokkos::DefaultHostExecutionSpace;
    using KokkosHost_memory_space = KokkosHost_exec_space::memory_space;

    using TBB_exec_space = TBB_ExecutionSpace;
    using TBB_memory_space = TBB_exec_space::memory_space;
  };

  /// Memory of GPU_exec: device memory, or host memory in a build without GPU.
  using GPU_memory = ExecutionSpaces::GPU_memory_space;
  /// Memory of KokkosHost_exec, i.e. host memory.
  using KokkosHost_memory = ExecutionSpaces::KokkosHost_memory_space;
  /// Memory of TBB_exec, i.e. host memory.
  using TBB_memory = ExecutionSpaces::TBB_memory_space;

  /// Host memory.
  using CPU_memory = Kokkos::DefaultHostExecutionSpace::memory_space;

  /**
   * @brief Host memory the device can DMA to/from without staging, i.e. page-locked.
   *
   * A device-to-*pageable*-host `cudaMemcpyAsync` is synchronous in practice, because the driver
   * must bounce it through its own pinned buffer; copying into this space instead is what makes an
   * asynchronous result copy actually asynchronous (likewise for `hipMemcpyAsync`). Falls back to
   * ordinary host memory without a GPU backend, where the distinction does not exist.
   */
#if defined(KOKKOS_ENABLE_CUDA)
  using PinnedHost_memory = Kokkos::CudaHostPinnedSpace;
#elif defined(KOKKOS_ENABLE_HIP)
  using PinnedHost_memory = Kokkos::HIPHostPinnedSpace;
#else
  using PinnedHost_memory = CPU_memory;
#endif

  /// Kokkos' default execution space: the GPU if there is one, otherwise the host.
  using GPU_exec = ExecutionSpaces::GPU_exec_space;
  /// Kokkos' host execution space; serial unless the build enables a threaded Kokkos host backend.
  using KokkosHost_exec = ExecutionSpaces::KokkosHost_exec_space;
  /// The CPU through the TBB thread pool, see TBB_ExecutionSpace.
  using TBB_exec = ExecutionSpaces::TBB_exec_space;

  // Ensure that CPU memory space is the same as the Kokkos host and TBB memory spaces.
  // We assume that this is true, and when switching to a different memory space, it is always unique.
  static_assert(std::is_same_v<CPU_memory, KokkosHost_memory>,
                "CPU memory space must be the same as the Kokkos host memory space");
  static_assert(std::is_same_v<CPU_memory, TBB_memory>, "CPU memory space must be the same as TBB memory space");

  /**
   * @brief Throw if the device has recorded an error, most importantly a kernel that never launched.
   *
   * A launch that fails -- typically cudaErrorMemoryAllocation, because the per-thread stack of a large kernel times
   * the threads the device can hold resident exceeds free device memory -- is only *recorded*; the kernel simply does
   * not run. Kokkos reads that record only in builds with KOKKOS_ENABLE_DEBUG_BOUNDS_CHECK, so in a release build
   * nothing reads it, the integrator hands back the buffer it was given, and the flow keeps running on stale values:
   * one sector silently does not move, with no error, no warning and no NaN.
   *
   * Call this after the fence that ends a launch sequence and *before* the results are handed on. One call per
   * get()/map() is free next to the integral itself.
   *
   * @param where what was being completed, named in the message.
   *
   * @note A launch-configuration failure is a synchronous error: it is returned to the host thread that issued the
   * launch and is not sticky, so this has to run on that same thread. The integrators satisfy that by construction --
   * a map is recorded and flushed on one thread. Errors that corrupt the context (an illegal access during execution)
   * are visible from every thread, so those are caught either way.
   */
  inline void check_device_errors([[maybe_unused]] const char *where)
  {
#if defined(KOKKOS_ENABLE_CUDA)
    const cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess)
      throw std::runtime_error(std::string("CUDA error before or during ") + where + ": " + cudaGetErrorName(error) +
                               " (" + cudaGetErrorString(error) +
                               "). A kernel failed to launch or to run, so whatever it should have written is "
                               "unchanged from before the call.");
#elif defined(KOKKOS_ENABLE_HIP)
    const hipError_t error = hipGetLastError();
    if (error != hipSuccess)
      throw std::runtime_error(std::string("HIP error before or during ") + where + ": " + hipGetErrorName(error) +
                               " (" + hipGetErrorString(error) +
                               "). A kernel failed to launch or to run, so whatever it should have written is "
                               "unchanged from before the call.");
#endif
  }

  namespace device
  {
#ifdef KOKKOS_ENABLE_CUDA
    template <typename... T> using tuple = cuda::std::tuple<T...>;
    template <typename T, std::size_t N> using array = cuda::std::array<T, N>;
    using cuda::std::apply;
    using cuda::std::forward;
    using cuda::std::forward_as_tuple;
    using cuda::std::get;
    using cuda::std::index_sequence;
    using cuda::std::integer_sequence;
    using cuda::std::make_integer_sequence;
    using cuda::std::make_tuple;
    using cuda::std::tie;
    using cuda::std::tuple_cat;
    using cuda::std::tuple_element;
#else
    template <typename... T> using tuple = std::tuple<T...>;
    template <typename T, std::size_t N> using array = std::array<T, N>;
    using std::apply;
    using std::forward;
    using std::forward_as_tuple;
    using std::get;
    using std::index_sequence;
    using std::integer_sequence;
    using std::make_integer_sequence;
    using std::make_tuple;
    using std::tie;
    using std::tuple_cat;
    using std::tuple_element;
#endif
  } // namespace device

  namespace internal
  {
    template <int dim, typename T> struct GetKokkosNDStarType {
      using type = typename GetKokkosNDStarType<dim - 1, T>::type *;
    };
    template <typename T> struct GetKokkosNDStarType<1, T> {
      using type = T *;
    };
  } // namespace internal

  // ------------------------------------------------
  // Getting View types
  // ------------------------------------------------

  /// A `dim`-dimensional Kokkos::View of `T` in memory space `ExecutionSpace` (e.g. GPU_memory, CPU_memory).
  template <int dim, typename T, typename ExecutionSpace>
  using KokkosNDView =
      Kokkos::View<typename internal::GetKokkosNDStarType<dim, T>::type, // Get the star syntax for
                                                                         // dimensionality recursively with
                   ExecutionSpace                                        // Choice between GPU and CPU
                   >;
  /// As KokkosNDView, with the promise that the data is not aliased.
  template <int dim, typename T, typename ExecutionSpace>
  using KokkosNDViewRestrict =
      Kokkos::View<typename internal::GetKokkosNDStarType<dim, T>::type, // Get the star syntax for dimensionality
                                                                         // recursively with a helper
                   ExecutionSpace,                                       // Choice between GPU and CPU
                   Kokkos::MemoryTraits<Kokkos::Restrict>                // No-alias hint for compiler optimization
                   >;

  /// As KokkosNDView, but wrapping existing memory instead of allocating.
  template <int dim, typename T, typename ExecutionSpace>
  using KokkosNDViewUnmanaged =
      Kokkos::View<typename internal::GetKokkosNDStarType<dim, T>::type, // Get the star syntax for dimensionality
                                                                         // recursively with a helper
                   ExecutionSpace,                                       // Choice between GPU and CPU
                   Kokkos::MemoryTraits<Kokkos::Unmanaged>               // No allocation: Attach to existing memory
                   >;

  /// Allocate a KokkosNDView with the given extents.
  template <int dim, typename T, typename ExecutionSpace>
  auto make_kokkos_nd_view(const std::string &label, const device::array<size_t, dim> &extents)
  {
    return device::apply([&](const auto &...args) { return KokkosNDView<dim, T, ExecutionSpace>(label, args...); },
                         extents);
  }

  /// Allocate a KokkosNDViewRestrict with the given extents.
  template <int dim, typename T, typename ExecutionSpace>
  auto make_kokkos_nd_view_restrict(const std::string &label, const device::array<size_t, dim> &extents)
  {
    return device::apply(
        [&](const auto &...args) { return KokkosNDViewRestrict<dim, T, ExecutionSpace>(label, args...); }, extents);
  }

  // ------------------------------------------------
  // Getting ranges to iterate over
  // ------------------------------------------------
  // Pin launch bounds. Without __launch_bounds__ ptxas cannot see the block size and pins registers
  // differently; measured ~3-14% slower across larger kernels on sm_89, results identical
  // Override with -DDIFFRG_LAUNCH_BOUNDS=N.
#ifndef DIFFRG_LAUNCH_BOUNDS
#define DIFFRG_LAUNCH_BOUNDS 128
#endif
  // The second LaunchBounds parameter. On AMD GPUs Kokkos turns it into a minimum of waves per SIMD, i.e. a cap of
  // 256/N VGPRs. Without it large vertex kernels take all 256 and run one wave per SIMD, which hides
  // no memory latency. On NVIDIA it made no difference (A100, H100), on AMD there was a minor improvement.
  // Override with -DDIFFRG_LAUNCH_MIN_BLOCKS=N; 0 is none.
#ifndef DIFFRG_LAUNCH_MIN_BLOCKS
#ifdef KOKKOS_ENABLE_HIP
#define DIFFRG_LAUNCH_MIN_BLOCKS 2
#else
#define DIFFRG_LAUNCH_MIN_BLOCKS 0
#endif
#endif
  namespace internal
  {
#if DIFFRG_LAUNCH_BOUNDS == 0 // A/B control: no launch bounds at all
    template <int dim, typename ExecutionSpace> struct KokkosNDRangeHelper {
      using type = Kokkos::MDRangePolicy<Kokkos::Rank<dim>, ExecutionSpace>;
    };
    template <typename ExecutionSpace> struct KokkosNDRangeHelper<1, ExecutionSpace> {
      using type = Kokkos::RangePolicy<ExecutionSpace>;
    };
#else
    template <int dim, typename ExecutionSpace> struct KokkosNDRangeHelper {
      using type = Kokkos::MDRangePolicy<Kokkos::Rank<dim>, ExecutionSpace,
                                         Kokkos::LaunchBounds<DIFFRG_LAUNCH_BOUNDS, DIFFRG_LAUNCH_MIN_BLOCKS>>;
    };
    template <typename ExecutionSpace> struct KokkosNDRangeHelper<1, ExecutionSpace> {
      using type =
          Kokkos::RangePolicy<ExecutionSpace, Kokkos::LaunchBounds<DIFFRG_LAUNCH_BOUNDS, DIFFRG_LAUNCH_MIN_BLOCKS>>;
    };
#endif
  } // namespace internal
  template <int dim, typename ExecutionSpace>
  using KokkosNDRange = internal::KokkosNDRangeHelper<dim, ExecutionSpace>::type;

  // Use a tile whose every dimension DIVIDES its extent, instead of Kokkos' heuristic.
  //
  // Kokkos picks a tile by halving its recommended tile until the product fits under
  // min(512, LaunchBounds::maxTperB) -- so every tile dimension it can produce is the recommendation
  // divided by a power of two. When an extent is not a multiple of that, the boundary tile launches
  // masked-off lanes that occupy warp slots and do no work.
  //
  // That is not hypothetical here. Every QCD_Nf2 model uses angular order 6, and the shipped
  // LB=128 gives tile {16,2,4,1,1} on the rank-5 flows: extent 6 against tile 4 is ceil(6/4)=2 tiles
  // covering 8 slots, i.e. 4/3 of the threads launched for 1 unit of work. Since dim0 x dim1 = 32 is
  // exactly one warp, the masked lanes form whole dead warps. Measured masked fractions at LB=128
  // (numtracer/gpubench/tools/tilewaste.py): vacuum no_mesons 1.255x, with_mesons 1.306x,
  // with_mesons_3D 1.299x, finite_T no_mesons 1.314x -- and YangMills 1.000x, because its angular
  // orders are 8, which the power-of-two tile does divide.
  //
  // This is what the A100 LaunchBounds sweep actually measured. LB=96 and LB=64 both collapse the
  // tile to {16,2,2,1,1}, which divides 6 -- and LB=64 came out 8.0% faster than LB=128 at
  // *byte-identical* registers (255), spill (1864 B) and occupancy (12.5%), which no occupancy story
  // explains. Per-flow it splits perfectly: the three rank-5 flows (the only ones with masked lanes)
  // gained 21.7-24.2% against 25.0% predicted from the masked fraction alone, while every rank-4
  // flow -- with nothing to recover -- got 0-21.6% *slower* from the smaller block.
  //
  // Set -DDIFFRG_DIVISIBLE_TILE=0 to restore Kokkos' heuristic (the A/B control).
#ifndef DIFFRG_DIVISIBLE_TILE
#define DIFFRG_DIVISIBLE_TILE 1
#endif

  namespace internal
  {
    /**
     * @brief A tile whose every dimension divides its extent, so no lane is launched masked.
     *
     * @param extents      iteration-space extents
     * @param kokkos_tile  the tile Kokkos would have chosen; used as the seed and as the tie-breaker,
     *                     so this function inherits Kokkos' architecture-specific recommendation
     *                     rather than duplicating it (which would silently drift on a Kokkos bump)
     * @param budget       maximum tile product, i.e. the block size ceiling
     *
     * Among all tiles that divide their extents and fit the budget, take the largest product -- a
     * bigger block means fewer blocks and less of the register file lost to per-warp allocation
     * granularity -- breaking ties toward Kokkos' shape, which encodes the coalescing preference on
     * dim 0. Returns `kokkos_tile` unchanged when it already divides everything.
     */
    template <int dim>
    device::array<size_t, dim> compute_divisible_tile(const device::array<size_t, dim> &extents,
                                                      const device::array<size_t, dim> &kokkos_tile, size_t budget)
    {
      bool already_divides = true;
      for (int i = 0; i < dim; ++i)
        if (kokkos_tile[i] == 0 || extents[i] % kokkos_tile[i] != 0) already_divides = false;
      if (already_divides) return kokkos_tile;

      // Candidate tile values per dimension: the divisors of the extent that fit the budget. Extents
      // here are quadrature orders and grid sizes (order 10-100), so these lists are short and the
      // search below visits a few thousand nodes at worst -- negligible against a millisecond kernel.
      std::array<std::vector<size_t>, dim> candidates;
      for (int i = 0; i < dim; ++i) {
        const size_t cap = std::min<size_t>(extents[i], budget);
        for (size_t d = 1; d <= cap; ++d)
          if (extents[i] % d == 0) candidates[i].push_back(d);
        if (candidates[i].empty()) candidates[i].push_back(1); // extent 0: degenerate, launch nothing
      }

      // Ranking, in order:
      //  (1) whole warps -- a block that is not a multiple of 32 pads its last warp with dead lanes,
      //      which is the very defect being fixed, only at warp instead of tile granularity;
      //  (2) largest block -- fewer blocks, and the register file is handed out per warp;
      //  (3) closest to Kokkos' shape, measured as sum |log2(tile/kokkos)| so the metric is
      //      scale-free: 16->64 costs 2 and 4->2 costs 1, which stops the search from collapsing the
      //      angular dimensions to 1 just to inflate dim 0;
      //  (4) tile weight as far forward as possible, since dim 0 is the contiguous one under
      //      LayoutLeft and a wider dim-0 tile coalesces the cache write better.
      constexpr size_t warp = 32;
      const auto log_distance = [&](const device::array<size_t, dim> &tile) {
        double d = 0.;
        for (int i = 0; i < dim; ++i)
          d += std::abs(std::log2(static_cast<double>(tile[i]) / static_cast<double>(kokkos_tile[i])));
        return d;
      };
      const auto lexicographically_greater = [](const device::array<size_t, dim> &a,
                                                const device::array<size_t, dim> &b) {
        for (int i = 0; i < dim; ++i)
          if (a[i] != b[i]) return a[i] > b[i];
        return false;
      };

      device::array<size_t, dim> best{}, current{};
      size_t best_product = 0;
      double best_distance = 0.;
      bool best_whole_warps = false, have_best = false;

      const auto visit = [&](auto &&self, int i, size_t product) -> void {
        if (i == dim) {
          const bool whole_warps = (product % warp == 0);
          const double distance = log_distance(current);
          bool better;
          if (!have_best)
            better = true;
          else if (whole_warps != best_whole_warps)
            better = whole_warps;
          else if (product != best_product)
            better = product > best_product;
          else if (std::abs(distance - best_distance) > 1e-9)
            better = distance < best_distance;
          else
            better = lexicographically_greater(current, best);
          if (better) {
            best = current;
            best_product = product;
            best_distance = distance;
            best_whole_warps = whole_warps;
            have_best = true;
          }
          return;
        }
        for (const size_t d : candidates[i]) {
          if (product * d > budget) break; // candidates are ascending, so nothing further fits either
          current[i] = d;
          self(self, i + 1, product * d);
        }
      };
      visit(visit, 0, 1);

      return have_best ? best : kokkos_tile;
    }
  } // namespace internal

  template <int dim, typename ExecutionSpace>
  auto make_kokkos_nd_range(ExecutionSpace &space, const device::array<size_t, dim> start,
                            const device::array<size_t, dim> end)
  {
    if constexpr (dim == 1) {
      return KokkosNDRange<dim, ExecutionSpace>(space, start[0], end[0]);
    } else {
      Kokkos::Array<size_t, dim> start_view;
      Kokkos::Array<size_t, dim> end_view;
      for (size_t i = 0; i < dim; ++i) {
        start_view[i] = start[i];
        end_view[i] = end[i];
      }
      return KokkosNDRange<dim, ExecutionSpace>(space, start_view, end_view);
    }
  }

  template <int dim, typename ExecutionSpace>
  auto make_kokkos_nd_range(ExecutionSpace &space, const device::array<size_t, dim> start,
                            const device::array<size_t, dim> end, const device::array<size_t, dim> tile)
  {
    if constexpr (dim == 1) {
      return KokkosNDRange<dim, ExecutionSpace>(space, start[0], end[0]);
    } else {
      Kokkos::Array<size_t, dim> start_view;
      Kokkos::Array<size_t, dim> end_view;
      Kokkos::Array<size_t, dim> tile_view;
      for (size_t i = 0; i < dim; ++i) {
        start_view[i] = start[i];
        end_view[i] = end[i];
        tile_view[i] = tile[i];
      }
      return KokkosNDRange<dim, ExecutionSpace>(space, start_view, end_view, tile_view);
    }
  }

  /**
   * @brief Like `make_kokkos_nd_range`, but re-tiled so no lane is launched masked.
   *
   * Builds the policy once with Kokkos' own tiling to read back what it chose (`m_tile`), then
   * rebuilds with a divisibility-corrected tile of at most the same product. Because the product
   * never grows, this cannot trip Kokkos' "tile dimensions exceed LaunchBounds" abort
   * (KokkosExp_MDRangePolicy.hpp:449-462).
   *
   * Only for `parallel_for` over a write-per-thread range. Do NOT use it on the `parallel_reduce`
   * paths: there the tile shape sets the reduction tree, so re-tiling would not be bit-identical.
   */
  template <int dim, typename ExecutionSpace>
  auto make_kokkos_nd_range_divisible(ExecutionSpace &space, const device::array<size_t, dim> start,
                                      const device::array<size_t, dim> end)
  {
    auto policy = make_kokkos_nd_range<dim, ExecutionSpace>(space, start, end);
#if DIFFRG_DIVISIBLE_TILE
    if constexpr (dim > 1) {
      device::array<size_t, dim> extents, kokkos_tile;
      size_t budget = 1;
      bool changed = false;
      for (int i = 0; i < dim; ++i) {
        extents[i] = end[i] - start[i];
        kokkos_tile[i] = static_cast<size_t>(policy.m_tile[i]);
        budget *= kokkos_tile[i];
      }
      const auto tile = internal::compute_divisible_tile<dim>(extents, kokkos_tile, budget);
      for (int i = 0; i < dim; ++i)
        changed |= (tile[i] != kokkos_tile[i]);
      if (changed) return make_kokkos_nd_range<dim, ExecutionSpace>(space, start, end, tile);
    }
#endif
    return policy;
  }

  template <int dim, typename TeamType>
  KOKKOS_FORCEINLINE_FUNCTION auto make_kokkos_nd_thread_range(const TeamType &team,
                                                               const device::array<size_t, dim> end)
  {
    if constexpr (dim == 1) {
      return Kokkos::TeamThreadRange(team, end[0]);
    } else {
      return device::apply([&](const auto &...args) { return Kokkos::TeamThreadMDRange(team, args...); }, end);
    }
  }

  // ------------------------------------------------
  // Wrap Kokkos lambdas
  // ------------------------------------------------

  namespace internal
  {
    /**
     * @brief Calls a lambda taking one `device::array<size_t, dim>` with `dim` separate loop indices.
     *
     * CUDA cannot expand variadic lambda arguments in device code, so the indices are packed into an array.
     *
     * @tparam dim Number of indices
     * @tparam FUN The lambda to which we forward the indices
     */
    template <int dim, typename FUN> struct KokkosNDLambdaWrapper {
      KOKKOS_FUNCTION
      KokkosNDLambdaWrapper(const FUN &_fun) : fun(_fun) {};

      template <typename... Args>
        requires(sizeof...(Args) == dim)
      KOKKOS_FORCEINLINE_FUNCTION void operator()(Args &&...args) const
      {
        fun({{std::forward<Args>(args)...}});
      }

      FUN fun;
    };

    /**
     * @brief As KokkosNDLambdaWrapper, for reductions: the last argument is the reduction value.
     *
     * The lambda is called as `fun(device::array<size_t, dim>{indices...}, value)`.
     *
     * @tparam dim Number of indices
     * @tparam FUN The lambda to which we forward the indices
     */
    template <int dim, typename FUN> struct KokkosNDLambdaWrapperReduction {
      KOKKOS_FUNCTION
      KokkosNDLambdaWrapperReduction(const FUN &_fun) : fun(_fun) {};

      template <typename... Args>
        requires(sizeof...(Args) == dim + 1)
      KOKKOS_FORCEINLINE_FUNCTION void operator()(Args &&...args) const
      {
        impl(device::make_integer_sequence<size_t, dim>{}, device::forward<Args>(args)...);
      }

      FUN fun;

    private:
      template <size_t... Is, typename... Args>
      KOKKOS_FORCEINLINE_FUNCTION void impl(device::integer_sequence<size_t, Is...>, Args &&...args) const
      {
        auto tuple = device::tie(args...);
        fun(device::array<size_t, dim>{{static_cast<size_t>(device::get<Is>(tuple))...}}, device::get<dim>(tuple));
      }
    };
  } // namespace internal
} // namespace DiFfRG

#include <autodiff/forward/real.hpp>

namespace Kokkos
{ // reduction identity must be defined in Kokkos namespace
  template <size_t N, class T> struct reduction_identity<autodiff::Real<N, T>> {
    KOKKOS_FORCEINLINE_FUNCTION static autodiff::Real<N, T> sum() { return autodiff::Real<N, T>(); }
  };
} // namespace Kokkos
