#pragma once

// DiFfRG
#include <DiFfRG/common/config_tree.hh>
#include <DiFfRG/common/kokkos.hh>
#include <DiFfRG/common/multi_value.hh>
#include <DiFfRG/common/per_instance.hh>
#include <DiFfRG/common/quadrature/quadrature_provider.hh>
#include <DiFfRG/common/tbb.hh>
#include <DiFfRG/physics/integration/abstract_integrator.hh>
#include <DiFfRG/physics/integration/map_distribution.hh>
#include <DiFfRG/physics/integration/optimize.hh>
#include <DiFfRG/physics/integration/point_arg.hh>
#include <DiFfRG/physics/integration/quadrature_integrator.hh>

// std
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace DiFfRG
{
  namespace internal
  {
    // ---- Lattice kernel traits, see IntegratorLat -------------------------------------------------

    template <class K, int d> constexpr std::array<bool, d> lattice_even()
    {
      if constexpr (requires { K::lattice_even; }) {
        static_assert(K::lattice_even.size() == d, "lattice_even needs one entry per lattice axis");
        return K::lattice_even;
      } else {
        std::array<bool, d> even{};
        for (int i = 1; i < d; ++i)
          even[i] = true;
        return even;
      }
    }

    template <class K, int d> constexpr std::array<bool, d> lattice_antiperiodic()
    {
      if constexpr (requires { K::lattice_antiperiodic; }) {
        static_assert(K::lattice_antiperiodic.size() == d, "lattice_antiperiodic needs one entry per lattice axis");
        return K::lattice_antiperiodic;
      } else
        return {};
    }

    template <class K, int d> constexpr std::array<int, d> lattice_permutation_blocks()
    {
      if constexpr (requires { K::lattice_permutation_blocks; }) {
        static_assert(K::lattice_permutation_blocks.size() == d,
                      "lattice_permutation_blocks needs one entry per lattice axis");
        return K::lattice_permutation_blocks;
      } else {
        std::array<int, d> blocks{};
        for (int i = 0; i < d; ++i)
          blocks[i] = i;
        return blocks;
      }
    }

    /// Whether `K` restricts its lattice sums to the regulator window, see IntegratorLat.
    template <class K> inline constexpr bool lattice_has_window = requires { K::lattice_regulated; };

    template <class K, int d> constexpr std::array<bool, d> lattice_regulated()
    {
      if constexpr (lattice_has_window<K>) {
        static_assert(K::lattice_regulated.size() == d, "lattice_regulated needs one entry per lattice axis");
        return K::lattice_regulated;
      } else
        return {};
    }

    /// Axes that may be permuted into each other must be summed alike.
    template <class K, int d> constexpr bool lattice_blocks_consistent()
    {
      constexpr auto even = lattice_even<K, d>();
      constexpr auto anti = lattice_antiperiodic<K, d>();
      constexpr auto reg = lattice_regulated<K, d>();
      constexpr auto blocks = lattice_permutation_blocks<K, d>();
      for (int i = 0; i < d; ++i)
        for (int j = i + 1; j < d; ++j)
          if (blocks[i] == blocks[j] && (even[i] != even[j] || anti[i] != anti[j] || reg[i] != reg[j])) return false;
      return true;
    }

    // ---- The site table ---------------------------------------------------------------------------

    /// One summed lattice site: the signed momentum index of every axis and the number of sites it stands for.
    template <int d> struct LatticeSite {
      std::int16_t n[d];
      std::uint16_t multiplicity;
    };

    /// The momentum and weight of a site: q_i = dq_i (n_i + offset_i), weight = measure * multiplicity.
    template <int d, typename ctype> struct LatticeAxes {
      /// 2 pi / (N_i a_i)
      device::array<ctype, d> dq;
      /// 0, or 1/2 on an antiperiodic axis
      device::array<ctype, d> offset;
      /// 1 / prod_i (N_i a_i)
      ctype measure;
    };

    /// The sites a sum visits, captured by value by every launch: the first `count` entries of `sites`.
    template <int d, typename ctype, typename MemorySpace> struct LatticeSum {
      Kokkos::View<const LatticeSite<d> *, MemorySpace> sites;
      size_t count;
      LatticeAxes<d, ctype> axes;

      /// Momentum of site @p i into @p q; returns its weight.
      KOKKOS_FORCEINLINE_FUNCTION ctype point(const size_t i, device::array<ctype, d> &q) const
      {
        const LatticeSite<d> site = sites(i);
        for (int j = 0; j < d; ++j)
          q[j] = axes.dq[j] * (ctype(site.n[j]) + axes.offset[j]);
        return axes.measure * ctype(site.multiplicity);
      }
    };

    /// One lattice axis as the site table sees it.
    struct LatticeAxisSpec {
      uint N;
      double a;
      bool even, antiperiodic, regulated;
      int block;
    };

    /// The summed sites. With a window: those with invariant <= bound, sorted by (invariant, momentum indices).
    template <int d, typename MemorySpace> struct LatticeTable {
      Kokkos::View<LatticeSite<d> *, MemorySpace> sites;
      /// With a window, ascending, one per site: the sum of (2/a sin(a q/2))^2 over the regulated axes. Else empty.
      std::vector<double> invariant;
      double bound;

      /// Number of leading sites with invariant <= @p x; all of them without a window.
      size_t count_up_to(const double x) const
      {
        if (invariant.empty()) return sites.size();
        return size_t(std::upper_bound(invariant.begin(), invariant.end(), x) - invariant.begin());
      }
    };

    /**
     * @brief Build the site table: every axis folded to its halved range where even, every permutation block reduced
     * to sorted index tuples. With a @p window, only sites with invariant <= @p bound, sorted.
     *
     * A block whose axes differ in N or a is split into blocks of equal axes.
     */
    template <int d, typename MemorySpace>
    std::shared_ptr<const LatticeTable<d, MemorySpace>> build_lattice_table(const std::array<LatticeAxisSpec, d> &axes,
                                                                            const bool window, const double bound)
    {
      struct AxisPoint {
        int n;
        uint halving;
        double invariant;
      };
      // The points of one axis: n = 0..N/2 (antiperiodic: 0..N/2-1) where even, else the whole zone.
      const auto axis_points = [bound](const LatticeAxisSpec &axis) {
        const int half = int(axis.N / 2);
        const double offset = axis.antiperiodic ? 0.5 : 0.;
        const int first = axis.even ? 0 : -half;
        const int last = axis.even && !axis.antiperiodic ? half : half - 1;
        std::vector<AxisPoint> points;
        for (int n = first; n <= last; ++n) {
          const uint halving = !axis.even || (!axis.antiperiodic && (n == 0 || n == half)) ? 1 : 2;
          const double q = 2. * M_PI * (n + offset) / (axis.N * axis.a);
          const double q_hat = 2. / axis.a * std::sin(0.5 * axis.a * q);
          const double invariant = axis.regulated ? q_hat * q_hat : 0.;
          // One regulated axis alone already bounds the invariant from below.
          if (invariant <= bound) points.push_back({n, halving, invariant});
        }
        return points;
      };

      // The axes of each block, split where N or a differ.
      std::vector<std::vector<int>> groups;
      for (int i = 0; i < d; ++i) {
        auto same = std::find_if(groups.begin(), groups.end(), [&](const auto &g) {
          const auto &o = axes[g[0]];
          return o.block == axes[i].block && o.N == axes[i].N && o.a == axes[i].a;
        });
        if (same == groups.end())
          groups.push_back({i});
        else
          same->push_back(i);
      }

      // Per group: its sorted index tuples, each with multiplicity (permutations x halving) and invariant.
      struct GroupEntry {
        std::array<int, d> n;
        uint multiplicity;
        double invariant;
      };
      std::vector<std::vector<GroupEntry>> group_entries;
      for (const auto &group : groups) {
        const auto points = axis_points(axes[group[0]]);
        const size_t b = group.size();
        std::vector<GroupEntry> entries;
        if (!points.empty()) {
          std::vector<size_t> idx(b, 0);
          while (true) {
            GroupEntry e{{}, 1, 0.};
            uint permutations = 1, run = 1;
            for (size_t j = 0; j < b; ++j) {
              const auto &p = points[idx[j]];
              e.n[j] = p.n;
              e.multiplicity *= p.halving;
              e.invariant += p.invariant;
              // b! / prod(run lengths!), built up one factor at a time
              run = j > 0 && idx[j] == idx[j - 1] ? run + 1 : 1;
              permutations = permutations * uint(j + 1) / run;
            }
            e.multiplicity *= permutations;
            if (e.invariant <= bound) entries.push_back(e);
            // next non-decreasing tuple
            int j = int(b) - 1;
            while (j >= 0 && idx[j] == points.size() - 1)
              --j;
            if (j < 0) break;
            ++idx[j];
            for (size_t l = j + 1; l < b; ++l)
              idx[l] = idx[j];
          }
        }
        group_entries.push_back(std::move(entries));
      }

      // The product over groups.
      std::vector<LatticeSite<d>> sites;
      std::vector<double> invariants;
      const bool empty =
          std::any_of(group_entries.begin(), group_entries.end(), [](const auto &e) { return e.empty(); });
      if (!empty) {
        std::vector<size_t> idx(groups.size(), 0);
        while (true) {
          LatticeSite<d> site{};
          uint multiplicity = 1;
          double invariant = 0.;
          for (size_t g = 0; g < groups.size(); ++g) {
            const auto &e = group_entries[g][idx[g]];
            for (size_t j = 0; j < groups[g].size(); ++j)
              site.n[groups[g][j]] = std::int16_t(e.n[j]);
            multiplicity *= e.multiplicity;
            invariant += e.invariant;
          }
          if (invariant <= bound) {
            site.multiplicity = std::uint16_t(multiplicity);
            sites.push_back(site);
            if (window) invariants.push_back(invariant);
          }
          int g = int(groups.size()) - 1;
          while (g >= 0 && idx[g] == group_entries[g].size() - 1)
            idx[g--] = 0;
          if (g < 0) break;
          ++idx[g];
        }
      }

      auto table = std::make_shared<LatticeTable<d, MemorySpace>>();
      table->bound = bound;
      table->sites = Kokkos::View<LatticeSite<d> *, MemorySpace>(
          Kokkos::view_alloc(Kokkos::WithoutInitializing, "IntegratorLat_sites"), sites.size());
      auto host = Kokkos::create_mirror_view(table->sites);
      if (window) {
        // A total order, so that the table is the same on every rank.
        std::vector<size_t> order(sites.size());
        std::iota(order.begin(), order.end(), size_t(0));
        std::sort(order.begin(), order.end(), [&](const size_t x, const size_t y) {
          if (invariants[x] != invariants[y]) return invariants[x] < invariants[y];
          return std::lexicographical_compare(sites[x].n, sites[x].n + d, sites[y].n, sites[y].n + d);
        });
        table->invariant.resize(sites.size());
        for (size_t i = 0; i < sites.size(); ++i) {
          host(i) = sites[order[i]];
          table->invariant[i] = invariants[order[i]];
        }
      } else
        std::copy(sites.begin(), sites.end(), host.data());
      Kokkos::deep_copy(table->sites, host);
      return table;
    }

    /// The kernel arguments of map() at point i: the position of the point, then the extra arguments.
    template <typename Coordinates, typename Args> struct LatticeMapArgs {
      Coordinates coordinates;
      Args args;

      template <typename F> KOKKOS_FORCEINLINE_FUNCTION void apply(const size_t i, const F &f) const
      {
        const auto pos = coordinates.forward(coordinates.from_linear_index(i));
        // Nested packs rather than one tuple_cat: args holds every interpolator by value, and a concatenated tuple
        // would be a per-thread copy of all of them.
        device::apply([&](const auto &...ps) { device::apply([&](const auto &...as) { f(ps..., as...); }, args); },
                      pos);
      }
    };

    /// The kernel arguments of map_points() at point i.
    template <typename DeviceArgs> struct LatticePointArgs {
      DeviceArgs args;

      template <typename F> KOKKOS_FORCEINLINE_FUNCTION void apply(const size_t i, const F &f) const
      {
        device::apply([&](const auto &...a) { f(a(i)...); }, args);
      }
    };
  } // namespace internal

  /**
   * @brief Sums a kernel over the momenta of a lattice in \f$d = 1,\ldots,4\f$ dimensions.
   *
   * \f[
   *   I = \texttt{constant}(\ldots) + \frac{1}{\prod_i N_i a_i} \sum_{n} K(q_0, \ldots, q_{d-1}, \ldots)\,,
   *   \qquad q_i = \frac{2\pi (n_i + \theta_i)}{N_i a_i}\,,
   * \f]
   * where \f$n_i = -N_i/2, \ldots, N_i/2 - 1\f$ runs over the first Brillouin zone, and \f$\theta_i = 0\f$ on a
   * periodic axis, \f$1/2\f$ on an antiperiodic one. Axis 0 is the temporal one, with \f$N_0 = N_t\f$ points and
   * spacing
   * \f$a_0 = a_t\f$; every further axis is spatial, with \f$N_s\f$ and \f$a_s\f$. \f$N_t\f$ and \f$N_s\f$ must be even.
   *
   * **Kernel traits.** The kernel declares how its sum may be reduced, as static constexpr members:
   * - `std::array<bool, d> lattice_even`: the axes in which the kernel is even. Such an axis is summed over
   *   \f$n = 0, \ldots, N/2\f$ with weights \f$1, 2, \ldots, 2, 1\f$ (antiperiodic: \f$n = 0, \ldots, N/2 - 1\f$,
   * weight 2), the same sum for half the cost. Default: every spatial axis, not \f$q_0\f$.
   * - `std::array<bool, d> lattice_antiperiodic`: the axes with antiperiodic boundary conditions, e.g. all of them for
   *   a fermion loop. Default: none.
   * - `std::array<int, d> lattice_permutation_blocks`: axes with equal entries can be interchanged without changing
   *   the kernel, e.g. `{0, 1, 1, 1}` for a kernel depending on \f$q_0\f$ and the spatial momentum symmetrically,
   *   `{0, 1, 2, 2}` for one with an external momentum along axis 1. Each block is summed over sorted index tuples,
   *   weighted with the number of their permutations: exact, and 6 times cheaper for three spatial axes. Axes of a
   *   block must agree in the three traits above; where they differ in N or a, the block is split. Default: no
   *   permutations.
   * - `std::array<bool, d> lattice_regulated` turns on the **regulator window**: with
   *   \f$\hat q^2 = \sum_{i\ \text{regulated}} (2/a_i)^2 \sin^2(a_i q_i/2)\f$, only sites with
   *   \f$\hat q^2 \leq x_\text{extent} k^2\f$ are summed, where k is set by set_k() and \f$x_\text{extent}\f$ is found
   *   with optimize_x_extent() for `KERNEL::Regulator` to the tolerance `/integration/lattice/x_extent_tolerance`
   *   (default \f$10^{-10}\f$). By declaring it the kernel asserts that every term carries a regulator, or its
   *   derivative, of a momentum whose square is at least \f$\hat q^2\f$: \f$\hat q^2\f$ itself, or the continuum
   *   \f$q^2\f$ (SLAC fermions). Not for naive fermions, whose regulator in \f$\sin^2(a q)/a^2\f$ is large at the
   *   doublers. Sites leave the window one by one as k decreases, so the result jumps by up to the tolerance times
   *   the sum. Until set_k() is called the whole lattice is summed.
   *
   * The sites are tabulated once per lattice (on first use, and again after set_a() or when k grows beyond the
   * largest k seen) and sorted by \f$\hat q^2\f$; a sum visits a prefix of the table.
   *
   * Kernel interface:
   * - get(): `KERNEL::kernel(q0, ..., q_{d-1}, args...)` and `KERNEL::constant(args...)`
   * - map(): `KERNEL::kernel(q0, ..., q_{d-1}, pos..., args...)` and `KERNEL::constant(pos..., args...)`
   * - map_points(): as get(), with every argument shared or given per point.
   *
   * A kernel returning MultiValue maps into one destination per component. map() is distributed over MPI ranks like
   * that of QuadratureIntegrator; map_points() is rank-local. Several threads may call the blocking get(NT &, ...)
   * on one instance at once (the calls take turns), but not map() or map_points().
   *
   * Example:
   * @code
   * struct MyKernel {
   *   static constexpr std::array<bool, 2> lattice_even{{true, true}};
   *   static KOKKOS_FORCEINLINE_FUNCTION double kernel(const double q0, const double q1, const double m2)
   *   {
   *     return 1. / (q0 * q0 + q1 * q1 + m2);
   *   }
   *   static KOKKOS_FORCEINLINE_FUNCTION double constant(const double) { return 0.; }
   * };
   *
   * // N_t = 16, N_s = 32, a_t = a_s = 0.1
   * DiFfRG::IntegratorLat2D<double, MyKernel, DiFfRG::GPU_exec> integrator({16, 32}, {0.1, 0.1});
   * double result;
   * integrator.get(result, m2);
   * @endcode
   *
   * @tparam d number of lattice dimensions, 1 to 4
   * @tparam NT numerical type of the result
   * @tparam KERNEL kernel to be summed, providing static `kernel` and `constant`, and the traits above
   * @tparam ExecutionSpace GPU_exec, KokkosHost_exec or TBB_exec
   */
  template <int d, typename NT, typename KERNEL, typename ExecutionSpace>
    requires(d >= 1 && d <= 4)
  class IntegratorLat : public AbstractIntegrator
  {
    static_assert(internal::lattice_blocks_consistent<KERNEL, d>(),
                  "Axes in one lattice_permutation_block must agree in lattice_even, lattice_antiperiodic and "
                  "lattice_regulated.");

  public:
    using ctype = typename get_type::ctype<NT>;
    using execution_space = ExecutionSpace;
    using memory_space = typename ExecutionSpace::memory_space;

    /// (N_t) and (a_t) for d == 1, (N_t, N_s) and (a_t, a_s) otherwise.
    static constexpr size_t n_extents = d == 1 ? 1 : 2;

    /// Whether the kernel declares lattice_regulated, i.e. sums are restricted to the regulator window.
    static constexpr bool has_window = internal::lattice_has_window<KERNEL>;

    /// Tolerance of the regulator window, unless `/integration/lattice/x_extent_tolerance` says otherwise.
    static constexpr double default_x_extent_tolerance = 1e-10;

    /**
     * @param grid_size number of lattice points, \f$(N_t)\f$ for d = 1, \f$(N_t, N_s)\f$ otherwise; each even
     * @param a lattice spacings, \f$(a_t)\f$ for d = 1, \f$(a_t, a_s)\f$ otherwise
     */
    IntegratorLat(const std::array<uint, n_extents> grid_size, const std::array<ctype, n_extents> a)
        : IntegratorLat(ExecutionSpace(), grid_size, a, default_x_extent_tolerance, 0)
    {
    }

    /**
     * @brief Construct from the parameter file, as generated flows do.
     *
     * Reads `/integration/lattice/N_t`, `N_s`, `a_t`, `a_s` (all required; d = 1 reads only `N_t` and `a_t`), and for a
     * kernel with a regulator window `/integration/lattice/x_extent_tolerance` (optional).
     */
    IntegratorLat(QuadratureProvider &quadrature_provider, const ConfigTree &config)
        : IntegratorLat(quadrature_provider.template next_execution_space<ExecutionSpace>(), config_sizes(config),
                        config_spacings(config),
                        has_window
                            ? config.get_double("/integration/lattice/x_extent_tolerance", default_x_extent_tolerance)
                            : default_x_extent_tolerance,
                        config.get_int("/output/verbosity", 0))
    {
    }

    /// Set the lattice spacings, \f$(a_t)\f$ for d = 1, \f$(a_t, a_s)\f$ otherwise.
    void set_a(const std::array<ctype, n_extents> a)
    {
      check_spacings(a);
      std::lock_guard<std::mutex> lock(m_table_mutex.value);
      m_a = a;
      m_axes = make_axes();
      m_table.reset();
    }

    /// Set the RG scale, which places the regulator window (see the class documentation); no effect without one.
    void set_k(const double k) { m_k = k; }

    /// Number of lattice points, \f$(N_t)\f$ for d = 1, \f$(N_t, N_s)\f$ otherwise.
    const std::array<uint, n_extents> &grid_size() const { return m_grid_size; }

    /// The window is \f$\hat q^2 \leq x_\text{extent} k^2\f$; 0 without a window.
    double x_extent() const { return m_x_extent; }

    /// Sites visited per sum at the current k. The scheduler's cost score.
    size_t quadrature_volume() const { return lattice_sum().count; }

    /// Compute the sum for the arguments `t...` and write it to `dest`. Blocks until the result is there.
    template <typename... T>
      requires internal::accepts_args<NT, KERNEL, ctype, d, T...>
    void get(NT &dest, const T &...t) const
    {
      std::lock_guard<std::mutex> lock(m_get_mutex.value);
      if (!m_result_view.value.is_allocated()) {
        m_result_view.value = Kokkos::View<NT, memory_space>("IntegratorLat_result");
        m_result_host.value = Kokkos::create_mirror_view(m_result_view.value);
      }
      reduce(m_space, m_result_view.value, t...);
      Kokkos::deep_copy(m_space, m_result_host.value, m_result_view.value);
      m_space.fence();
      check_device_errors("IntegratorLat::get");
      dest = m_result_host.value();
    }

    /// Single-precision summation handing back a double result.
    template <typename OT, typename... T>
      requires(internal::is_widened_result<OT, NT> && internal::accepts_args<NT, KERNEL, ctype, d, T...>)
    void get(OT &dest, const T &...t) const
    {
      NT result;
      get(result, t...);
      dest = OT(result);
    }

    /// The reduction behind get(), into a rank-0 view, without waiting. Public only because nvcc rejects extended
    /// device lambdas inside non-public member functions.
    template <typename ResultView, typename... T>
    void reduce(const ExecutionSpace &space, const ResultView &result, const T &...t) const
    {
      constexpr bool handles = internal::takes_handles<NT, KERNEL, ctype, d, T...>;
      internal::check_kernel_precision<handles, ctype, T...>();
      const auto args = device::make_tuple(internal::to_launch_arg<handles, ctype>(t)...);
      const auto sum = lattice_sum();

      // At least one thread, which adds the constant on the device: a kernel argument may be a device-side handle.
      Kokkos::parallel_reduce(
          "IntegratorLat_" + std::to_string(d) + "D",
          Kokkos::RangePolicy<ExecutionSpace>(space, 0, std::max<size_t>(sum.count, 1)),
          KOKKOS_LAMBDA(const size_t i, NT &update) {
            if (i < sum.count) {
              device::array<ctype, d> q;
              const ctype weight = sum.point(i, q);
              device::apply(
                  [&](const auto &...qs) {
                    device::apply([&](const auto &...as) { update += weight * KERNEL::kernel(qs..., as...); }, args);
                  },
                  q);
            }
            if (i == 0) device::apply([&](const auto &...as) { update += KERNEL::constant(as...); }, args);
          },
          result);
    }

    /**
     * @brief Sum at every point of `coordinates` into the device view `integral_view`, without waiting.
     *
     * The kernel receives the lattice momenta, then the point's position, then `args`.
     */
    template <typename view_type, typename Coordinates, typename... Args>
    void map(ExecutionSpace &space, const view_type integral_view, const Coordinates &coordinates, const Args &...args)
    {
      launch_map(space, integral_view, lattice_sum(), coordinates, args...);
    }

    /**
     * @brief Compute the sum at every point of `coordinates`, writing point i to `dest[i]`.
     *
     * @p dest is a pointer, or a std::array of pointers for a kernel returning MultiValue. Distributed over MPI ranks;
     * every rank must call it, in the same order. See QuadratureIntegrator::map().
     */
    template <typename Dest, typename Coordinates, typename... Args>
      requires internal::is_map_result<internal::map_dest_result_t<Dest>, NT>
    auto map(const Dest &dest, const Coordinates &coordinates, const Args &...args)
    {
      internal::scheduled_map<ExecutionSpace>(integrator_id(), quadrature_volume(), dest, coordinates,
                                              [&](const auto &d_, const auto &c) { this->map_dist(d_, c, args...); });
      return m_space;
    }

    /// map() into MultiValue destinations given as a braced list: `map({&a[0], &b[0]}, coordinates, args...)`.
    template <typename OT, size_t N, typename Coordinates, typename... Args>
      requires internal::is_map_result<MultiValue<OT, N>, NT>
    auto map(OT *const (&dest)[N], const Coordinates &coordinates, const Args &...args)
    {
      return map(std::to_array(dest), coordinates, args...);
    }

    /// map() without the MapScheduler: computes the whole of `coordinates` on this rank.
    template <typename Dest, typename Coordinates, typename... Args>
      requires internal::is_map_result<internal::map_dest_result_t<Dest>, NT>
    auto map_dist(const Dest &dest, const Coordinates &coordinates, const Args &...args)
    {
      using R = internal::map_dest_result_t<Dest>;
      // The sites are captured now: a host map inside a DeferredMaps scope runs at flush time.
      internal::staged_map(m_space, m_staging.value.template get<R>(), dest, coordinates.size(),
                           [this, sum = lattice_sum(), coordinates, args...](const auto &view) {
                             this->launch_map(this->m_space, view, sum, coordinates, args...);
                           });
      return m_space;
    }

    /**
     * @brief Evaluate the sum at dest.size() points in a single launch: dest[i] is the sum with every per-point
     * argument taken at index i.
     *
     * Each argument is either one value shared by all points, or one value per point (a PointSpan, a std::vector,
     * or a PointArg holding either). Rank-local, see QuadratureIntegrator::map_points().
     */
    template <typename OT, typename... A>
      requires(internal::is_map_result<OT, NT> &&
               internal::accepts_args<NT, KERNEL, ctype, d, internal::point_arg_value_t<A>...>)
    void map_points(const PointSpan<OT> dest, const A &...args)
    {
      run_map_points(dest, PointArg<internal::point_arg_value_t<A>>(args)...);
    }

    /// map_points() for a kernel returning MultiValue<T, N>: component j of every sum lands in `dest[j]`.
    template <typename OT, size_t N, typename... A>
      requires(internal::is_map_result<MultiValue<OT, N>, NT> &&
               internal::accepts_args<NT, KERNEL, ctype, d, internal::point_arg_value_t<A>...>)
    void map_points(const std::array<PointSpan<OT>, N> &dest, const A &...args)
    {
      run_map_points(dest, PointArg<internal::point_arg_value_t<A>>(args)...);
    }

    /**
     * @brief One team per point i < n: result(i) = constant + the sum over @p sum, with the kernel arguments of point
     * i from `point_args.apply(i, f)`. Public only because nvcc rejects extended device lambdas inside non-public
     * member functions.
     */
    template <typename ResultView, typename PointArgs>
    void launch_points(ExecutionSpace &space, const ResultView &result, const size_t n,
                       const internal::LatticeSum<d, ctype, memory_space> &sum, const PointArgs &point_args) const
    {
      using OT = typename ResultView::value_type;
      using TeamType = typename Kokkos::TeamPolicy<ExecutionSpace>::member_type;
      constexpr int vector_width = 32;
      const size_t n_outer = (sum.count + vector_width - 1) / vector_width;

      Kokkos::parallel_for(
          "IntegratorLat_points_" + std::to_string(d) + "D",
          Kokkos::TeamPolicy<ExecutionSpace>(space, n, Kokkos::AUTO, vector_width),
          KOKKOS_LAMBDA(const TeamType &team) {
            const size_t i = team.league_rank();
            point_args.apply(i, [&](const auto &...a) {
              NT integral{};
              Kokkos::parallel_reduce(
                  Kokkos::TeamThreadRange(team, n_outer),
                  [&](const size_t outer, NT &team_update) {
                    NT vec_sum{};
                    Kokkos::parallel_reduce(
                        Kokkos::ThreadVectorRange(team, vector_width),
                        [&](const size_t inner, NT &vec_update) {
                          const size_t s = outer * vector_width + inner;
                          if (s >= sum.count) return;
                          device::array<ctype, d> q;
                          const ctype weight = sum.point(s, q);
                          device::apply([&](const auto &...qs) { vec_update += weight * KERNEL::kernel(qs..., a...); },
                                        q);
                        },
                        vec_sum);
                    team_update += vec_sum;
                  },
                  integral);
              Kokkos::single(Kokkos::PerTeam(team),
                             [&]() { result(i) = static_cast<OT>(integral + KERNEL::constant(a...)); });
            });
          });
    }

  protected:
    using Sum = internal::LatticeSum<d, ctype, memory_space>;
    using Table = internal::LatticeTable<d, memory_space>;

    IntegratorLat(const ExecutionSpace &space, const std::array<uint, n_extents> grid_size,
                  const std::array<ctype, n_extents> a, const double x_extent_tolerance, const int verbosity)
        : m_grid_size(grid_size), m_a(a), m_space(space)
    {
      for (const uint N : grid_size)
        if (N < 2 || N % 2 != 0 || N > 2 * uint(std::numeric_limits<std::int16_t>::max()))
          throw std::runtime_error("IntegratorLat: lattice sizes must be even and between 2 and 65534, got " +
                                   std::to_string(N));
      check_spacings(a);
      m_axes = make_axes();
      if constexpr (has_window) {
        static_assert(provides_regulator<KERNEL>, "A kernel with lattice_regulated must name its Regulator.");
        constexpr auto regulated = internal::lattice_regulated<KERNEL, d>();
        constexpr int n_regulated = int(std::count(regulated.begin(), regulated.end(), true));
        static_assert(n_regulated > 0, "lattice_regulated must mark at least one axis.");
        m_x_extent = optimize_x_extent<typename KERNEL::Regulator, n_regulated>(x_extent_tolerance, verbosity);
      }
    }

    /// The sites of a sum at the current k, building the table if needed.
    Sum lattice_sum() const
    {
      const double bound = has_window ? m_x_extent * m_k * m_k : std::numeric_limits<double>::infinity();
      std::lock_guard<std::mutex> lock(m_table_mutex.value);
      if (!m_table || bound > m_table->bound)
        m_table = internal::build_lattice_table<d, memory_space>(specs(), has_window, bound);
      return Sum{m_table->sites, m_table->count_up_to(bound), m_axes};
    }

    template <typename view_type, typename Coordinates, typename... Args>
    void launch_map(ExecutionSpace &space, const view_type integral_view, const Sum &sum,
                    const Coordinates &coordinates, const Args &...args) const
    {
      constexpr bool handles = internal::map_takes_handles<NT, KERNEL, ctype, d, Coordinates, Args...>;
      internal::check_kernel_precision<handles, ctype, Args...>();
      const auto m_args = device::make_tuple(internal::to_kernel_arg<handles, ctype>(args)...);
      launch_points(space, integral_view, integral_view.size(), sum,
                    internal::LatticeMapArgs<Coordinates, decltype(m_args)>{coordinates, m_args});
    }

    template <typename Dest, typename... T> void run_map_points(const Dest &dest, const PointArg<T> &...args)
    {
      const size_t n = internal::point_count(dest);
      if (n == 0) return;
      constexpr bool handles = internal::takes_handles<NT, KERNEL, ctype, d, T...>;
      internal::check_kernel_precision<handles, ctype, T...>();
      const auto device_args = m_map_points.value.template stage<ctype, handles>(m_space, n, args...);
      const auto sum = lattice_sum();
      m_map_points.value.run(m_space, dest, [&](const auto &result) {
        launch_points(m_space, result, n, sum, internal::LatticePointArgs<decltype(device_args)>{device_args});
      });
    }

    /// Extent and spacing of axis i: axis 0 takes the temporal ones, every further axis the spatial ones.
    uint axis_N(const int i) const { return m_grid_size[std::min<size_t>(i, n_extents - 1)]; }
    ctype axis_a(const int i) const { return m_a[std::min<size_t>(i, n_extents - 1)]; }

    static void check_spacings(const std::array<ctype, n_extents> &a)
    {
      for (const ctype x : a)
        if (!(x > 0) || !std::isfinite(double(x)))
          throw std::runtime_error("IntegratorLat: lattice spacings must be positive and finite, got " +
                                   std::to_string(double(x)));
    }

    internal::LatticeAxes<d, ctype> make_axes() const
    {
      constexpr auto anti = internal::lattice_antiperiodic<KERNEL, d>();
      internal::LatticeAxes<d, ctype> axes;
      axes.measure = 1;
      for (int i = 0; i < d; ++i) {
        axes.dq[i] = ctype(2 * M_PI) / (ctype(axis_N(i)) * axis_a(i));
        axes.offset[i] = anti[i] ? ctype(0.5) : ctype(0);
        axes.measure /= ctype(axis_N(i)) * axis_a(i);
      }
      return axes;
    }

    std::array<internal::LatticeAxisSpec, d> specs() const
    {
      constexpr auto even = internal::lattice_even<KERNEL, d>();
      constexpr auto anti = internal::lattice_antiperiodic<KERNEL, d>();
      constexpr auto reg = internal::lattice_regulated<KERNEL, d>();
      constexpr auto blocks = internal::lattice_permutation_blocks<KERNEL, d>();
      std::array<internal::LatticeAxisSpec, d> specs;
      for (int i = 0; i < d; ++i)
        specs[i] = {axis_N(i), double(axis_a(i)), even[i], anti[i], reg[i], blocks[i]};
      return specs;
    }

    static std::array<uint, n_extents> config_sizes(const ConfigTree &config)
    {
      if constexpr (d == 1)
        return {config.get_uint("/integration/lattice/N_t")};
      else
        return {config.get_uint("/integration/lattice/N_t"), config.get_uint("/integration/lattice/N_s")};
    }

    static std::array<ctype, n_extents> config_spacings(const ConfigTree &config)
    {
      if constexpr (d == 1)
        return {ctype(config.get_double("/integration/lattice/a_t"))};
      else
        return {ctype(config.get_double("/integration/lattice/a_t")),
                ctype(config.get_double("/integration/lattice/a_s"))};
    }

    std::array<uint, n_extents> m_grid_size;
    std::array<ctype, n_extents> m_a;
    internal::LatticeAxes<d, ctype> m_axes;
    double m_x_extent = 0.;
    double m_k = std::numeric_limits<double>::infinity();

    /// Built on first use; immutable, so copies may share it, and replaced rather than changed.
    mutable std::shared_ptr<const Table> m_table;
    mutable PerInstance<std::mutex> m_table_mutex;

    /// Mutable because the const get() issues work on it: which stream a launch goes to is not part
    /// of the integrator's logical state.
    mutable ExecutionSpace m_space;
    // The result buffers of map() and map_points(), and the lock and the result buffers of get(NT &, ...), created on
    // first use; copies do not share them.
    mutable PerInstance<internal::MapStagingSet<NT, ExecutionSpace>> m_staging;
    PerInstance<internal::MapPointsBuffers<NT, ExecutionSpace>> m_map_points;
    mutable PerInstance<std::mutex> m_get_mutex;
    mutable PerInstance<Kokkos::View<NT, memory_space>> m_result_view;
    mutable PerInstance<typename Kokkos::View<NT, memory_space>::host_mirror_type> m_result_host;
  };

  /**
   * @brief The TBB variant: reductions through TBBReduction, so the result does not depend on the
   * thread count, and map() and map_points() as one sum per point.
   */
  template <int d, typename NT, typename KERNEL>
    requires(d >= 1 && d <= 4)
  class IntegratorLat<d, NT, KERNEL, TBB_exec> : public IntegratorLat<d, NT, KERNEL, KokkosHost_exec>
  {
    using Base = IntegratorLat<d, NT, KERNEL, KokkosHost_exec>;
    using typename Base::Sum;

  public:
    using ctype = typename get_type::ctype<NT>;
    using execution_space = TBB_exec;

    IntegratorLat(const std::array<uint, Base::n_extents> grid_size, const std::array<ctype, Base::n_extents> a)
        : Base(grid_size, a)
    {
    }

    IntegratorLat(QuadratureProvider &quadrature_provider, const ConfigTree &config) : Base(quadrature_provider, config)
    {
    }

    template <typename... T>
      requires internal::accepts_args<NT, KERNEL, ctype, d, T...>
    void get(NT &dest, const T &...t) const
    {
      sum_host(this->lattice_sum(), dest, t...);
    }

    template <typename OT, typename... T>
      requires(internal::is_widened_result<OT, NT> && internal::accepts_args<NT, KERNEL, ctype, d, T...>)
    void get(OT &dest, const T &...t) const
    {
      NT result;
      get(result, t...);
      dest = OT(result);
    }

    /// map() without MPI distribution: computes all of @p coordinates on this rank and waits for the result.
    template <typename Dest, typename Coordinates, typename... Args>
      requires internal::is_map_result<internal::map_dest_result_t<Dest>, NT>
    void map(execution_space &, const Dest &dest, const Coordinates &coordinates, const Args &...args)
    {
      map_host(this->lattice_sum(), dest, coordinates, args...);
    }

    template <typename Dest, typename Coordinates, typename... Args>
      requires internal::is_map_result<internal::map_dest_result_t<Dest>, NT>
    auto map(const Dest &dest, const Coordinates &coordinates, const Args &...args)
    {
      internal::scheduled_map<execution_space>(this->integrator_id(), Base::quadrature_volume(), dest, coordinates,
                                               [&](const auto &d_, const auto &c) { this->map_dist(d_, c, args...); });
      return execution_space();
    }

    template <typename OT, size_t N, typename Coordinates, typename... Args>
      requires internal::is_map_result<MultiValue<OT, N>, NT>
    auto map(OT *const (&dest)[N], const Coordinates &coordinates, const Args &...args)
    {
      return map(std::to_array(dest), coordinates, args...);
    }

    /// map() without the MapScheduler: computes the whole of `coordinates` on this rank.
    template <typename Dest, typename Coordinates, typename... Args>
      requires internal::is_map_result<internal::map_dest_result_t<Dest>, NT>
    auto map_dist(const Dest &dest, const Coordinates &coordinates, const Args &...args)
    {
      // tbb::parallel_for writes straight into `dest`, so there is nothing to stage. The sites are captured now: the
      // job may run at flush time.
      internal::run_or_queue_host([this, sum = this->lattice_sum(), dest, coordinates, args...]() {
        this->map_host(sum, dest, coordinates, args...);
      });
      if (!MapCompletion::deferral_enabled()) MapCompletion::flush();
      return execution_space();
    }

    template <typename OT, typename... A>
      requires(internal::is_map_result<OT, NT> &&
               internal::accepts_args<NT, KERNEL, ctype, d, internal::point_arg_value_t<A>...>)
    void map_points(const PointSpan<OT> dest, const A &...args)
    {
      internal::map_points_by_get(*this, dest, PointArg<internal::point_arg_value_t<A>>(args)...);
    }

    template <typename OT, size_t N, typename... A>
      requires(internal::is_map_result<MultiValue<OT, N>, NT> &&
               internal::accepts_args<NT, KERNEL, ctype, d, internal::point_arg_value_t<A>...>)
    void map_points(const std::array<PointSpan<OT>, N> &dest, const A &...args)
    {
      internal::map_points_by_get(*this, dest, PointArg<internal::point_arg_value_t<A>>(args)...);
    }

  private:
    /// get() over the given sites.
    template <typename... T> void sum_host(const Sum &sum, NT &dest, const T &...t) const
    {
      constexpr bool handles = internal::takes_handles<NT, KERNEL, ctype, d, T...>;
      internal::check_kernel_precision<handles, ctype, T...>();
      if constexpr (!(std::is_same_v<T, internal::launch_arg_t<handles, T, ctype>> && ...))
        sum_host(sum, dest, internal::to_launch_arg<handles, ctype>(t)...);
      else {
        const auto args = device::tie(t...);
        auto functor = [&](const device::array<size_t, 1> &idx) {
          device::array<ctype, d> q;
          const ctype weight = sum.point(idx[0], q);
          return device::apply(
              [&](const auto &...qs) {
                return device::apply([&](const auto &...as) { return NT(weight * KERNEL::kernel(qs..., as...)); },
                                     args);
              },
              q);
        };
        dest = NT(KERNEL::constant(t...)) + TBBReduction<1, NT>(device::array<size_t, 1>{{sum.count}}, functor);
      }
    }

    template <typename Dest, typename Coordinates, typename... Args>
    void map_host(const Sum &sum, const Dest &dest, const Coordinates &coordinates, const Args &...args) const
    {
      // Handles once here rather than per point.
      constexpr bool handles = internal::map_takes_handles<NT, KERNEL, ctype, d, Coordinates, Args...>;
      internal::check_kernel_precision<handles, ctype, Args...>();
      const auto m_args = [&] {
        if constexpr (handles)
          return device::make_tuple(DiFfRG::to_kernel_handle<ctype>(args)...);
        else
          return device::tie(args...);
      }();

      tbb::parallel_for(tbb::blocked_range<size_t>(0, coordinates.size()), [&](const tbb::blocked_range<size_t> &r) {
        for (size_t idx = r.begin(); idx != r.end(); ++idx) {
          const auto pos = coordinates.forward(coordinates.from_linear_index(idx));
          NT result;
          device::apply(
              [&](const auto &...pargs) {
                device::apply([&](const auto &...iargs) { sum_host(sum, result, pargs..., iargs...); }, m_args);
              },
              pos);
          internal::store_result(dest, idx, internal::map_dest_result_t<Dest>(result));
        }
      });
    }
  };

  /// @name Lattice integrators of fixed dimension
  /// @{
  template <typename NT, typename KERNEL, typename ExecutionSpace>
  using IntegratorLat1D = IntegratorLat<1, NT, KERNEL, ExecutionSpace>;
  template <typename NT, typename KERNEL, typename ExecutionSpace>
  using IntegratorLat2D = IntegratorLat<2, NT, KERNEL, ExecutionSpace>;
  template <typename NT, typename KERNEL, typename ExecutionSpace>
  using IntegratorLat3D = IntegratorLat<3, NT, KERNEL, ExecutionSpace>;
  template <typename NT, typename KERNEL, typename ExecutionSpace>
  using IntegratorLat4D = IntegratorLat<4, NT, KERNEL, ExecutionSpace>;
  /// @}
} // namespace DiFfRG
