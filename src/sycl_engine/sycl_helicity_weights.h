#pragma once

#include "sycl_context.h"
#include "sycl_launch_geometry.h"

#include <cstddef>

// Native SYCL implementation of update_helicity_weights_kernel (process_kernel.h).
// Bitwise-identical arithmetic: same expression, same evaluation order.
// Launched on the shared in-order pepper::sycl_engine::queue().
namespace pepper::sycl_engine {

#if PEPPER_HAS_NATIVE_SYCL
constexpr int HELICITY_BLOCK_SIZE_NATIVE = 32;

inline void update_helicity_weights(double* w, double* me2,
                                    const int* active_hel_conf_idx,
                                    const double* hel_selection_weights,
                                    const int* n_active_helicities,
                                    const int batch_size)
{
  auto& q = queue();
  q.parallel_for(wg64_nd_range(static_cast<std::size_t>(batch_size)),
                 [=](sycl::nd_item<1> item) {
    const std::size_t i = item.get_global_linear_id();
    if (i >= static_cast<std::size_t>(batch_size))
      return;
    if (w[i] == 0.0)
      return;
    const int block = i / HELICITY_BLOCK_SIZE_NATIVE;
    const int hel = active_hel_conf_idx[block];
    const double sel_wgt = hel_selection_weights[hel];
    me2[i] /= sel_wgt * static_cast<double>(*n_active_helicities);
  });
}
#endif // PEPPER_HAS_NATIVE_SYCL

} // namespace pepper::sycl_engine
