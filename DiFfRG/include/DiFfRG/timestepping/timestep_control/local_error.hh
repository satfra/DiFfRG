#pragma once

// DiFfRG
#include <DiFfRG/common/linear_algebra.hh>
#include <DiFfRG/common/mpi.hh>

// standard library
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <type_traits>

namespace DiFfRG
{
  namespace internal
  {
    /// Thrown by a step whose estimated local error is too large; the step controller retries it with a smaller step.
    struct StepRejected : public std::runtime_error {
      using std::runtime_error::runtime_error;
    };

    /**
     * @brief Weighted RMS norm of a local error estimate \f$e\f$ between the states \f$a\f$ and \f$b\f$,
     * \f[ \sqrt{\frac1N \sum_i \Big(\frac{e_i}{\text{atol}_i + \text{rtol} \max(|a_i|, |b_i|)}\Big)^2}\,, \f]
     * with \f$\text{atol}_i\f$ = @p local_atol if given (per-dof tolerances, same layout), else @p atol. A step is
     * accurate enough if this is at most 1. For distributed vectors (same layout) the sum runs over all ranks, and
     * every rank gets the same result.
     */
    template <typename VectorType>
    double weighted_rms(const VectorType &e, const VectorType &a, const VectorType &b, const double atol,
                        const double rtol, const VectorType *local_atol = nullptr)
    {
      const auto add_terms = [rtol](const auto &e_, const auto &a_, const auto &b_, const auto &atol_at,
                                    const std::size_t n) {
        double sum = 0.;
        for (std::size_t i = 0; i < n; ++i) {
          const double w = atol_at(i) + rtol * std::max(std::abs(a_[i]), std::abs(b_[i]));
          sum += (e_[i] / w) * (e_[i] / w);
        }
        return sum;
      };
      double sum = 0.;
      if constexpr (is_distributed_la<VectorType>) {
#ifdef DEAL_II_WITH_PETSC
        // The owned entries, read from PETSc's local arrays; a block vector has none (VECNEST).
        static_assert(std::is_same_v<VectorType, dealii::PETScWrappers::MPI::Vector>,
                      "weighted_rms: only non-block PETSc vectors are supported");
        const auto check = [](const PetscErrorCode code) {
          if (code != 0) throw std::runtime_error("weighted_rms: PETSc could not access a vector's local array.");
        };
        const PetscScalar *pe, *pa, *pb, *pt = nullptr;
        check(VecGetArrayRead(static_cast<const Vec &>(e), &pe));
        check(VecGetArrayRead(static_cast<const Vec &>(a), &pa));
        check(VecGetArrayRead(static_cast<const Vec &>(b), &pb));
        if (local_atol) check(VecGetArrayRead(static_cast<const Vec &>(*local_atol), &pt));
        sum = add_terms(
            pe, pa, pb, [&](const std::size_t i) { return pt ? double(pt[i]) : atol; }, e.locally_owned_size());
        if (local_atol) check(VecRestoreArrayRead(static_cast<const Vec &>(*local_atol), &pt));
        check(VecRestoreArrayRead(static_cast<const Vec &>(b), &pb));
        check(VecRestoreArrayRead(static_cast<const Vec &>(a), &pa));
        check(VecRestoreArrayRead(static_cast<const Vec &>(e), &pe));
        sum = MPI::sum_reduce(e.get_mpi_communicator(), sum);
#endif
      } else
        sum = add_terms(
            e, a, b, [&](const std::size_t i) { return local_atol ? double((*local_atol)[i]) : atol; }, e.size());
      return e.size() > 0 ? std::sqrt(sum / e.size()) : 0.;
    }
  } // namespace internal
} // namespace DiFfRG
