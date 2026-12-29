#pragma once

#include "sycl_context.h"
#include "sycl_launch_geometry.h"

#include <cstddef>

// Native SYCL implementation of Vegas::map_random_numbers.
// Bitwise-identical arithmetic to map_random_numbers_kernel in vegas_kernel.h:
// same expressions, same evaluation order, same clamping behaviour.
// Launched on the shared in-order pepper::sycl_engine::queue().
namespace pepper::sycl_engine {

#if PEPPER_HAS_NATIVE_SYCL
inline void map_random_numbers_native(double* r, const double* p_xi,
                                      const int batch_size, const int m_nd,
                                      const int m_dim, int* bin_idx)
{
  auto& q = queue();
  q.parallel_for(wg64_nd_range(static_cast<std::size_t>(batch_size)),
                 [=](sycl::nd_item<1> item) {
    const std::size_t i = item.get_global_linear_id();
    if (i >= static_cast<std::size_t>(batch_size))
      return;
    for (int j = 0; j < m_dim; ++j) {
      const double xx = r[static_cast<std::size_t>(j) * batch_size + i] *
                        static_cast<double>(m_nd);
      int ia = static_cast<int>(xx);
      if (ia >= m_nd)
        ia = m_nd - 1;
      if (bin_idx)
        bin_idx[static_cast<std::size_t>(j) * batch_size + i] = ia;
      if (ia == 0) {
        // p_xi is LayoutLeft: element (j, 0) lives at j + 0*m_dim == j
        r[static_cast<std::size_t>(j) * batch_size + i] =
            xx * p_xi[static_cast<std::size_t>(j)];
      } else {
        const double a = p_xi[static_cast<std::size_t>(j) +
                              static_cast<std::size_t>(ia - 1) * m_dim];
        const double b = p_xi[static_cast<std::size_t>(j) +
                              static_cast<std::size_t>(ia) * m_dim];
        double r_new = a;
        r_new += (xx - static_cast<double>(ia)) * (b - a);
        r[static_cast<std::size_t>(j) * batch_size + i] = r_new;
      }
    }
  });
}
#endif // PEPPER_HAS_NATIVE_SYCL

#if PEPPER_HAS_NATIVE_SYCL
inline void add_training_data_native(const double* w, const double* ps_bias,
                                     const double* r, double* p_d, double* p_hit,
                                     const double* p_xi, const int batch_size,
                                     const int m_nd, const int m_dim,
                                     const int* bin_idx)
{
  auto& q = queue();
  q.parallel_for(wg64_nd_range(static_cast<std::size_t>(batch_size)),
                 [=](sycl::nd_item<1> item) {
    const std::size_t i = item.get_global_linear_id();
    if (i >= static_cast<std::size_t>(batch_size))
      return;
    const double v2 = static_cast<double>(w[i] * ps_bias[i]) *
                      static_cast<double>(w[i] * ps_bias[i]);
    for (int j = 0; j < m_dim; ++j) {
      const double rj = r[static_cast<std::size_t>(j) * batch_size + i];
      const auto xi = [&](int k) {
        return p_xi[static_cast<std::size_t>(j) +
                    static_cast<std::size_t>(k) * m_dim];
      };
      int k = -1;
      if (bin_idx) {
        const int kb = bin_idx[static_cast<std::size_t>(j) * batch_size + i];
        bool fallback;
        if (kb == 0) {
          fallback = (p_xi[static_cast<std::size_t>(j)] == 0.0) ||
                     (rj == p_xi[static_cast<std::size_t>(j)]) || (rj == 0.0);
        } else {
          fallback = (xi(kb) == xi(kb - 1)) || (rj == xi(kb)) ||
                     (rj == xi(kb - 1));
        }
        if (!fallback)
          k = kb;
      }
      if (k < 0) {  // cached bin unusable: fall back to stock binary search
        std::size_t l(0), rr(static_cast<std::size_t>(m_nd - 1)),
            c((l + rr) / 2);
        double a = xi(static_cast<int>(c));
        while (rr - l > 1) {
          if (rj < a) rr = c; else l = c;
          c = (l + rr) / 2;
          a = xi(static_cast<int>(c));
        }
        if (rj < xi(static_cast<int>(l))) rr = l;
        k = static_cast<int>(rr);
      }
      sycl::atomic_ref<double, sycl::memory_order_relaxed,
                       sycl::memory_scope_device>
          ad(p_d[static_cast<std::size_t>(j) + static_cast<std::size_t>(k) * m_dim]);
      ad += v2;
      sycl::atomic_ref<double, sycl::memory_order_relaxed,
                       sycl::memory_scope_device>
          ah(p_hit[static_cast<std::size_t>(j) + static_cast<std::size_t>(k) * m_dim]);
      ah += 1.0;
    }
  });
}
#endif // PEPPER_HAS_NATIVE_SYCL

// Native SYCL implementation of Vegas::fill_weights.
// Bitwise-identical arithmetic to fill_weights_kernel in vegas_kernel.h:
// same binary-search sequence, same evaluation order. p_xi is LayoutLeft,
// so element (j, k) lives at j + k*m_dim. Launched on the shared in-order
// pepper::sycl_engine::queue().
#if PEPPER_HAS_NATIVE_SYCL
inline void fill_weights_native(double* ps_w, const double* r,
                                const double* p_xi, const int batch_size,
                                const int m_nd, const int m_dim,
                                const double m_nc, const int* bin_idx)
{
  auto& q = queue();
  q.parallel_for(wg64_nd_range(static_cast<std::size_t>(batch_size)),
                 [=](sycl::nd_item<1> item) {
    const std::size_t i = item.get_global_linear_id();
    if (i >= static_cast<std::size_t>(batch_size))
      return;
    double w = ps_w[i] * m_nc;
    for (int j = 0; j < m_dim; ++j) {
      const double rj = r[static_cast<std::size_t>(j) * batch_size + i];
      const auto xi = [&](int k) {
        return p_xi[static_cast<std::size_t>(j) +
                    static_cast<std::size_t>(k) * m_dim];
      };
      int k = -1;
      if (bin_idx) {
        const int kb = bin_idx[static_cast<std::size_t>(j) * batch_size + i];
        bool fallback;
        if (kb == 0) {
          fallback = (p_xi[static_cast<std::size_t>(j)] == 0.0) ||
                     (rj == p_xi[static_cast<std::size_t>(j)]) ||
                     (rj == 0.0);
        } else {
          fallback = (xi(kb) == xi(kb - 1)) || (rj == xi(kb)) ||
                     (rj == xi(kb - 1));
        }
        if (!fallback)
          k = kb;
      }
      if (k < 0) {  // cached bin unusable: fall back to stock binary search
        std::size_t l(0), rr(static_cast<std::size_t>(m_nd - 1)),
            c((l + rr) / 2);
        double a = xi(static_cast<int>(c));
        while (rr - l > 1) {
          if (rj < a) rr = c; else l = c;
          c = (l + rr) / 2;
          a = xi(static_cast<int>(c));
        }
        if (rj < xi(static_cast<int>(l))) rr = l;
        k = static_cast<int>(rr);
      }
      if (k == 0) {
        w *= p_xi[static_cast<std::size_t>(j)];
      } else {
        w *= p_xi[static_cast<std::size_t>(j) +
                  static_cast<std::size_t>(k) * m_dim] -
             p_xi[static_cast<std::size_t>(j) +
                  static_cast<std::size_t>(k - 1) * m_dim];
      }
    }
    ps_w[i] = w;
  });
}
#endif // PEPPER_HAS_NATIVE_SYCL

} // namespace pepper::sycl_engine
