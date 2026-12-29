#pragma once

// Native SYCL port of Chili_outlier_filter::run. The arithmetic follows the
// original Kokkos kernel operation-for-operation; diagnostic counters use
// atomics instead of the original racy plain increments.

#include "sycl_context.h"

#include <cstddef>
#include <cstdint>

namespace pepper::sycl_engine {

#if PEPPER_HAS_NATIVE_SYCL

struct Chili_outlier_filter_counters {
  int n_initial_state_nan_energy {0};
  int n_final_state_nan_energy {0};
  int n_initial_state_invariant_mass_violation {0};
};

// Chili_outlier_filter::run native port.
inline void chili_outlier_filter(const double* e, std::size_t e0, std::size_t e1,
                                 const double* px, std::size_t x0, std::size_t x1,
                                 const double* py, std::size_t y0, std::size_t y1,
                                 const double* pz, std::size_t z0, std::size_t z1,
                                 double* w, double* ps_w,
                                 int n_ptcl, double e_cms,
                                 bool diagnostics_enabled,
                                 Chili_outlier_filter_counters* counters,
                                 std::size_t batch_size)
{
  if (batch_size == 0)
    return;
  fence();  // no-op on in-order queue; host sync otherwise
  queue().parallel_for(sycl::range<1>(batch_size), [=](sycl::id<1> idx) {
    const std::size_t i = idx[0];
    // The first two entries are initial-state particles. Load their energies
    // up front so the subsequent final-state NaN scan starts at p=2.
    const double e0v {e[i * e0 + static_cast<std::size_t>(0) * e1]};
    const double e1v {e[i * e0 + static_cast<std::size_t>(1) * e1]};
    if (sycl::isnan(e0v) || sycl::isnan(e1v)) {
      w[i] = 0.0;
      ps_w[i] = 0.0;
      if (diagnostics_enabled && counters != nullptr) {
        sycl::atomic_ref<int, sycl::memory_order_relaxed,
                         sycl::memory_scope_device> c(counters->n_initial_state_nan_energy);
        c.fetch_add(1);
      }
      return;
    }
    for (int p {2}; p < n_ptcl; ++p) {
      const double pe {e[i * e0 + static_cast<std::size_t>(p) * e1]};
      if (sycl::isnan(pe)) {
        w[i] = 0.0;
        ps_w[i] = 0.0;
        if (diagnostics_enabled && counters != nullptr) {
          sycl::atomic_ref<int, sycl::memory_order_relaxed,
                           sycl::memory_scope_device> c(counters->n_final_state_nan_energy);
          c.fetch_add(1);
        }
        return;
      }
    }
    const double px0 {px[i * x0 + 0 * x1]};
    const double px1 {px[i * x0 + 1 * x1]};
    const double py0 {py[i * y0 + 0 * y1]};
    const double py1 {py[i * y0 + 1 * y1]};
    const double pz0 {pz[i * z0 + 0 * z1]};
    const double pz1 {pz[i * z0 + 1 * z1]};
    const double m2 = e0v * e1v - px0 * px1 - py0 * py1 - pz0 * pz1;
    if ((m2 > e_cms * e_cms) || (-e0v > e_cms / 2.0 || -e1v > e_cms / 2.0)) {
      w[i] = 0.0;
      ps_w[i] = 0.0;
      if (diagnostics_enabled && counters != nullptr) {
        sycl::atomic_ref<int, sycl::memory_order_relaxed,
                         sycl::memory_scope_device> c(counters->n_initial_state_invariant_mass_violation);
        c.fetch_add(1);
      }
      return;
    }
  });
  fence();
}

#endif // PEPPER_HAS_NATIVE_SYCL

} // namespace pepper::sycl_engine
