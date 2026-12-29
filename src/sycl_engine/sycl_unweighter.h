#pragma once

// Native SYCL replacement for Pepper's Unweighter::unweight kernel
// (unweight_kernel.h). The arithmetic is identical to the Kokkos original
// (same operation order); the only intentional difference is that the
// diagnostic overweight counters are updated with device-scope atomics
// (the Kokkos original used non-atomic scalar RMW, but the counters do not
// influence the physics weights).

#include "sycl_context.h"
#include "sycl_launch_geometry.h"

#include <cstddef>

namespace pepper::sycl_engine {

#if PEPPER_HAS_NATIVE_SYCL

// w/ps_bias/r_unw are flat device arrays of length batch_size.
// n_overweight / max_overweight are scalar device locations (may be nullptr,
// in which case overweight accounting is skipped).
inline void unweight(double* w, const double* ps_bias, const double* r_unw,
                     double w_max, int* n_overweight, double* max_overweight,
                     std::size_t batch_size)
{
  if (batch_size == 0)
    return;
  // Order any prior Kokkos work before this native launch.
  fence();  // no-op on in-order queue; host sync otherwise
  queue().parallel_for(
      wg64_nd_range(batch_size),
      [=](sycl::nd_item<1> item) {
        const std::size_t i = item.get_global_linear_id();
        if (i >= batch_size)
          return;
        if (w[i] == 0.0) {
          return;
        }
        double rel_w {w[i] * ps_bias[i] / w_max};
        const double sign {rel_w < 0.0 ? -1.0 : 1.0};
        rel_w = rel_w < 0.0 ? -rel_w : rel_w;
        if (rel_w > 1.0) {
          if (n_overweight != nullptr) {
            sycl::atomic_ref<int, sycl::memory_order_relaxed,
                             sycl::memory_scope_device>
                ctr(*n_overweight);
            ctr.fetch_add(1);
          }
          if (max_overweight != nullptr) {
            sycl::atomic_ref<double, sycl::memory_order_relaxed,
                             sycl::memory_scope_device>
                mx(*max_overweight);
            double old {mx.load()};
            while (old < rel_w) {
              if (mx.compare_exchange_strong(old, rel_w))
                break;
            }
          }
        }
        if (r_unw[i] < rel_w) {
          w[i] = sign * (rel_w > 1.0 ? rel_w : 1.0) * w_max / ps_bias[i];
        } else {
          w[i] = 0.0;
        }
      });
  // Order this native launch before subsequent Kokkos kernels.
  fence();
}

#endif // PEPPER_HAS_NATIVE_SYCL

} // namespace pepper::sycl_engine
