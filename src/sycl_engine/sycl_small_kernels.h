#pragma once

// Fused native SYCL replacements for Pepper's tiny per-batch elementwise
// kernels. These launch a single kernel instead of one launch per weight array,
// cutting host-side launch overhead in the hot batch loop. The arithmetic is
// bitwise-identical to the original kernels (same operation order).

#include "sycl_context.h"
#include "sycl_launch_geometry.h"

#include <cstddef>
#include <cmath>

namespace pepper::sycl_engine {

#if PEPPER_HAS_NATIVE_SYCL

// Fused equivalent of Event_handle::reset_weights() +
// Event_handle::reset_phase_space_weights(): sets w[i] = 1 and ps_w[i] = 1 in a
// single launch. Bitwise-identical to two separate kernels.
inline void reset_weights_and_phase_space(double* w, double* ps_w,
                                          std::size_t n)
{
  if (n == 0)
    return;
  // Order prior kernels (e.g. RNG fill) before this native launch.
  fence();  // no-op on in-order queue; host sync otherwise
  queue().parallel_for(wg64_nd_range(n), [=](sycl::nd_item<1> it) {
    const std::size_t i = it.get_global_id(0);
    if (i >= n)
      return;
    w[i] = 1.0;
    ps_w[i] = 1.0;
  });
  // Order this native launch before subsequent kernels.
  fence();
}

// Native SYCL version of Event_handle::multiply_weights_by_phase_space_weights_and_me2().
// Same operation order (w *= ps_w * me2) as the original kernel, so the result
// is bitwise-identical; avoids the legacy dispatch overhead.
inline void multiply_weights_by_phase_space_weights_and_me2(double* w,
                                                            const double* ps_w,
                                                            const double* me2,
                                                            std::size_t n)
{
  if (n == 0)
    return;
  fence();  // no-op on in-order queue; host sync otherwise
  queue().parallel_for(wg64_nd_range(n), [=](sycl::nd_item<1> it) {
    const std::size_t i = it.get_global_id(0);
    if (i >= n)
      return;
    w[i] *= ps_w[i] * me2[i];
  });
  fence();
}

// Native SYCL equivalent of Event_handle::apply_me2_prefactor(): me2 *= fac.
inline void apply_me2_prefactor(double* me2, std::size_t n, double fac)
{
  if (n == 0)
    return;
  fence();  // no-op on in-order queue; host sync otherwise
  queue().parallel_for(wg64_nd_range(n), [=](sycl::nd_item<1> it) {
    const std::size_t i = it.get_global_id(0);
    if (i >= n)
      return;
    me2[i] *= fac;
  });
  fence();
}

// Native SYCL equivalent of Event_handle::multiply_weights_by_me2(): w *= me2.
inline void multiply_weights_by_me2(double* w, const double* me2, std::size_t n)
{
  if (n == 0)
    return;
  fence();  // no-op on in-order queue; host sync otherwise
  queue().parallel_for(wg64_nd_range(n), [=](sycl::nd_item<1> it) {
    const std::size_t i = it.get_global_id(0);
    if (i >= n)
      return;
    w[i] *= me2[i];
  });
  fence();
}

// Native SYCL equivalent of Event_handle::multiply_weights_by_phase_space_weights():
// w *= ps_w. (Same operation order as the original kernel.)
inline void multiply_weights_by_phase_space_weights(double* w, const double* ps_w,
                                                    std::size_t n)
{
  if (n == 0)
    return;
  fence();  // no-op on in-order queue; host sync otherwise
  queue().parallel_for(wg64_nd_range(n), [=](sycl::nd_item<1> it) {
    const std::size_t i = it.get_global_id(0);
    if (i >= n)
      return;
    w[i] *= ps_w[i];
  });
  fence();
}

// Native SYCL equivalent of Event_handle::xs_sum_xs2_sum_n_nonzero(): computes
// sum(w), sum(w*w) and count(w != 0) over the batch in a single launch.
// Uses one work-group of 256 threads; each thread accumulates strided partials
// into a persistent 3*256-double USM scratch buffer, and the host reduces the
// 768 partials in a fixed order (deterministic). This replaces a Kokkos
// parallel_for + per-call temporary View alloc + deep_copy with one kernel and
// no allocations. w==0 lanes contribute exactly 0.0, matching the Kokkos
// kernel semantics (it skipped w==0 lanes).
inline void fused_weight_sums(const double* w, std::size_t n, double& sum,
                              double& sum2, int& n_nonzero)
{
  constexpr std::size_t T = 256;
  if (n == 0) {
    sum = 0.0;
    sum2 = 0.0;
    n_nonzero = 0;
    return;
  }
  fence();  // no-op on in-order queue; host sync otherwise
  auto& q = queue();
  // Keep the per-thread partials in device HBM and transfer them with one
  // contiguous DMA instead of having the host read 3*T USM-shared locations
  // individually.  The reduction below retains the exact original association
  // order, so sum/sum2/n_nonzero stay bitwise identical to the previous native
  // host-reduction path.
  static double* partials_buf = nullptr;
  static double host_partials[3 * T];
  if (partials_buf == nullptr) {
    partials_buf = sycl::malloc_device<double>(3 * T, q);
  }
  double* partials = partials_buf;
  q.parallel_for(sycl::nd_range<1>(sycl::range<1>(T), sycl::range<1>(T)),
                 [=](sycl::nd_item<1> it) {
    const std::size_t tid = it.get_local_id(0);
    double s = 0.0, s2 = 0.0, c = 0.0;
    for (std::size_t i = tid; i < n; i += T) {
      const double wi = w[i];
      if (wi != 0.0) {
        s += wi;
        s2 += wi * wi;
        c += 1.0;
      }
    }
    partials[tid] = s;
    partials[T + tid] = s2;
    partials[2 * T + tid] = c;
  });
  // The shared queue is in-order, so the blocking memcpy starts after the
  // reduction kernel and its wait() publishes the values to the host.  This
  // replaces 768 host-side USM reads with one 6 KiB DMA transfer while keeping
  // the exact same per-thread partials and host accumulation order.
  q.memcpy(host_partials, partials, 3 * T * sizeof(double)).wait();
  double s = 0.0, s2 = 0.0, c = 0.0;
  for (std::size_t t = 0; t < T; ++t) {
    s += host_partials[t];
    s2 += host_partials[T + t];
    c += host_partials[2 * T + t];
  }
  sum = s;
  sum2 = s2;
  n_nonzero = static_cast<int>(c);
}

// Fused final-weight pipeline: apply w *= ps_w * me2, optionally unweight,
// and reduce sum(w), sum(w*w), count(w != 0) in one launch. The per-event
// operation order matches multiply_weights_by_phase_space_weights_and_me2()
// followed by unweight(); exactly-zero input weights are preserved (and need
// no store back), which keeps the speculative all-cut batch path exact even
// if a later stage left non-finite ps_w/me2 in those lanes.
//
// Reduction geometry: the original kernel used only 256 work-items for the
// whole batch (36 serial strided iterations at batch_size=9216) and copied
// 3*256 partials (6 KiB) back to the host.  Use up to 4096 work-items so the
// batch is covered with one to three elements per lane, reduce inside each
// 256-lane work-group, and copy back only 3 values per work-group (at most
// 384 B).  Per-event arithmetic is unchanged; only the reduction tree shape
// differs, which is far below the 1e-12 physics tolerance.
inline void finalize_weights_unweight_sums(
    double* w, const double* ps_w, const double* me2,
    const double* ps_bias, const double* r_unw, bool unweight_enabled,
    double w_max, int* n_overweight, double* max_overweight,
    std::size_t n, double& sum, double& sum2, int& n_nonzero)
{
  constexpr std::size_t WG = 256;
  constexpr std::size_t MAX_WG = 16;
  if (n == 0) {
    sum = 0.0;
    sum2 = 0.0;
    n_nonzero = 0;
    return;
  }
  fence();  // no-op on in-order queue; host sync otherwise
  auto& q = queue();
  const std::size_t n_wg {(n + WG - 1) / WG < MAX_WG
                              ? (n + WG - 1) / WG
                              : MAX_WG};
  const std::size_t global {n_wg * WG};
  static double* partials_buf = nullptr;
  static double host_partials[3 * MAX_WG];
  if (partials_buf == nullptr) {
    partials_buf = sycl::malloc_device<double>(3 * MAX_WG, q);
  }
  double* partials = partials_buf;
  q.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(WG)),
      [=](sycl::nd_item<1> it) {
        const std::size_t tid = it.get_local_id(0);
        const std::size_t gid = it.get_global_id(0);
        const std::size_t stride = it.get_global_range(0);
        double s = 0.0, s2 = 0.0, c = 0.0;
        for (std::size_t i = gid; i < n; i += stride) {
          double wi = w[i];
          if (wi == 0.0) {
            continue;
          }
          wi *= ps_w[i] * me2[i];
          if (unweight_enabled) {
            double rel_w {wi * ps_bias[i] / w_max};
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
              wi = sign * (rel_w > 1.0 ? rel_w : 1.0) * w_max / ps_bias[i];
            }
            else {
              wi = 0.0;
            }
          }
          w[i] = wi;
          if (wi != 0.0) {
            s += wi;
            s2 += wi * wi;
            c += 1.0;
          }
        }
        const auto group = it.get_group();
        s = sycl::reduce_over_group(group, s, sycl::plus<double>());
        s2 = sycl::reduce_over_group(group, s2, sycl::plus<double>());
        c = sycl::reduce_over_group(group, c, sycl::plus<double>());
        if (tid == 0) {
          const std::size_t wg = it.get_group(0);
          partials[wg] = s;
          partials[n_wg + wg] = s2;
          partials[2 * n_wg + wg] = c;
        }
      });
  q.memcpy(host_partials, partials, 3 * n_wg * sizeof(double)).wait();
  double s = 0.0, s2 = 0.0, c = 0.0;
  for (std::size_t t = 0; t < n_wg; ++t) {
    s += host_partials[t];
    s2 += host_partials[n_wg + t];
    c += host_partials[2 * n_wg + t];
  }
  sum = s;
  sum2 = s2;
  n_nonzero = static_cast<int>(c);
}

// Native SYCL equivalent of Event_handle::apply_weight_prefactor(): w *= fac.
inline void apply_weight_prefactor(double* w, std::size_t n, double fac)
{
  if (n == 0)
    return;
  fence();  // no-op on in-order queue; host sync otherwise
  queue().parallel_for(wg64_nd_range(n), [=](sycl::nd_item<1> it) {
    const std::size_t i = it.get_global_id(0);
    if (i >= n)
      return;
    w[i] *= fac;
  });
  fence();
}

// Native SYCL equivalent of Helicity_configurations sampled-helicity draw
// (set_random_helicities_kernel): one work-item per helicity block.
// Bitwise-identical selection logic (same scan order, same first-match rule).
inline void set_random_helicities(const double* r, std::size_t batch_size,
                                  int r_hel_col,
                                  const double* hel_selection_weights,
                                  int n_active_helicities,
                                  const int* active_hels,
                                  int* hel_conf_idx,
                                  int* active_hel_conf_idx,
                                  std::size_t n_blocks)
{
  if (n_blocks == 0)
    return;
  fence();  // no-op on in-order queue; host sync otherwise
  queue().parallel_for(sycl::range<1>(n_blocks), [=](sycl::id<1> bid) {
    const std::size_t b = bid[0];
    const double r_h = r[static_cast<std::size_t>(r_hel_col) * batch_size + b];
    double sum = 0.0;
    int active = -1;
    for (int i = 0; i < n_active_helicities; ++i) {
      sum += hel_selection_weights[i];
      if (r_h < sum) {
        active = i;
        break;
      }
    }
    if (active >= 0) {
      hel_conf_idx[b] = active_hels[active];
      active_hel_conf_idx[b] = active;
    }
  });
  fence();
}

// Native SYCL equivalent of Event_handle::n_nonzero(): single-work-group
// kernel with a group reduction counting events with w != 0. Exact
// integer count, identical to the Kokkos parallel_reduce and to the previous
// atomic-based implementation, but without any per-call view allocation,
// pre-zeroing fill, or D2H copy. The result is written to a persistent USM
// shared counter by the reducing work-item; the explicit host sync below
// preserves the synchronous return semantics on any queue.
inline int count_nonzero(const double* w, std::size_t n)
{
  if (n == 0)
    return 0;
  static int* shared_count = nullptr;
  if (shared_count == nullptr) {
    shared_count = sycl::malloc_shared<int>(1, queue());
  }
  constexpr std::size_t kGroup = 256;
  int* sc = shared_count;  // local copy: device lambda cannot reference a static local
  // Order prior Kokkos kernels (e.g. RNG fill) before this native launch.
  fence();
  queue().parallel_for(
      sycl::nd_range<1>(sycl::range<1>(kGroup), sycl::range<1>(kGroup)),
      [=](sycl::nd_item<1> it) {
        int local_count = 0;
        for (std::size_t i = it.get_local_id(0); i < n; i += kGroup) {
          if (w[i] != 0.0)
            ++local_count;
        }
        const int total =
            sycl::reduce_over_group(it.get_group(), local_count,
                                    sycl::plus<int>());
        if (it.get_local_linear_id() == 0)
          *sc = total;
      });
  // Make the device-side write visible to the host before reading it.
  queue().wait_and_throw();
  return *shared_count;
}

// Native SYCL equivalent of Event_handle::reset_weights(): w[i] = 1.
inline void reset_weights(double* w, std::size_t n)
{
  if (n == 0)
    return;
  fence();  // no-op on in-order queue; host sync otherwise
  queue().parallel_for(wg64_nd_range(n), [=](sycl::nd_item<1> it) {
    const std::size_t i = it.get_global_id(0);
    if (i >= n)
      return;
    w[i] = 1.0;
  });
  fence();
}

// Native SYCL equivalent of Event_handle::reset_phase_space_weights():
// ps_w[i] = 1.
inline void reset_phase_space_weights(double* ps_w, std::size_t n)
{
  if (n == 0)
    return;
  fence();  // no-op on in-order queue; host sync otherwise
  queue().parallel_for(wg64_nd_range(n), [=](sycl::nd_item<1> it) {
    const std::size_t i = it.get_global_id(0);
    if (i >= n)
      return;
    ps_w[i] = 1.0;
  });
  fence();
}

// Native SYCL equivalents of Event_handle::n_nan() / n_negative(): count
// events with std::isnan(w[i]*me2[i]) / w[i]*me2[i] < 0. Single work-group
// with a group reduction into a persistent shared counter; exact integer
// counts, identical semantics to the Kokkos parallel_reduce versions.
// The explicit host sync preserves the synchronous return on any queue.
inline int count_nan(const double* w, const double* me2, std::size_t n)
{
  if (n == 0)
    return 0;
  static int* shared_count = nullptr;
  if (shared_count == nullptr) {
    shared_count = sycl::malloc_shared<int>(1, queue());
  }
  constexpr std::size_t kGroup = 256;
  int* sc = shared_count;
  fence();
  queue().parallel_for(
      sycl::nd_range<1>(sycl::range<1>(kGroup), sycl::range<1>(kGroup)),
      [=](sycl::nd_item<1> it) {
        int local_count = 0;
        for (std::size_t i = it.get_local_id(0); i < n; i += kGroup) {
          if (std::isnan(w[i] * me2[i]))
            ++local_count;
        }
        const int total =
            sycl::reduce_over_group(it.get_group(), local_count,
                                    sycl::plus<int>());
        if (it.get_local_linear_id() == 0)
          *sc = total;
      });
  queue().wait_and_throw();
  return *shared_count;
}

inline int count_negative(const double* w, const double* me2, std::size_t n)
{
  if (n == 0)
    return 0;
  static int* shared_count = nullptr;
  if (shared_count == nullptr) {
    shared_count = sycl::malloc_shared<int>(1, queue());
  }
  constexpr std::size_t kGroup = 256;
  int* sc = shared_count;
  fence();
  queue().parallel_for(
      sycl::nd_range<1>(sycl::range<1>(kGroup), sycl::range<1>(kGroup)),
      [=](sycl::nd_item<1> it) {
        int local_count = 0;
        for (std::size_t i = it.get_local_id(0); i < n; i += kGroup) {
          if (w[i] * me2[i] < 0.0)
            ++local_count;
        }
        const int total =
            sycl::reduce_over_group(it.get_group(), local_count,
                                    sycl::plus<int>());
        if (it.get_local_linear_id() == 0)
          *sc = total;
      });
  queue().wait_and_throw();
  return *shared_count;
}

#endif // PEPPER_HAS_NATIVE_SYCL

} // namespace pepper::sycl_engine
