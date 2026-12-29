/*
 * This file is part of the portable parton-level event generator Pepper.
 * Please respect the MCnet academic usage guidelines, see GUIDELINES.
 *
 * SPDX-FileCopyrightText: © 2023 Enrico Bothmann <enrico.bothmann@cern.ch>
 * SPDX-FileCopyrightText: © 2023 Max Knobbe
 * SPDX-FileCopyrightText: © 2023 Taylor Childers
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#ifndef VEGAS_KERNEL_H
#define VEGAS_KERNEL_H

#include "event_data.h"
#include "compiler_warning_macros.h"
#include "kernel_macros.h"

// Only pull in SYCL (and its atomic_ref) when SYCL is actually enabled;
// otherwise fall back to the Kokkos atomics this header used before.
// Mirrors the guard in sycl_engine/sycl_context.h.
#if defined(KOKKOS_ENABLE_SYCL) || defined(SYCL_LANGUAGE_VERSION) || defined(PEPPER_SYCL_ONLY)
#define PEPPER_VEGAS_KERNEL_HAS_SYCL 1
#include <sycl/sycl.hpp>
#else
#define PEPPER_VEGAS_KERNEL_HAS_SYCL 0
#include "Kokkos_Core.hpp"
#endif

// Device-scope relaxed atomic add on Vegas accumulation grids.
template <typename T>
inline void pepper_atomic_add(T* addr, T value)
{
#if PEPPER_VEGAS_KERNEL_HAS_SYCL
  sycl::atomic_ref<T, sycl::memory_order_relaxed,
                   sycl::memory_scope_device> ref(*addr);
  ref += value;
#else
  Kokkos::atomic_add(addr, value);
#endif
}

template <typename event_data, typename pxi_type>
inline void
map_random_numbers_kernel(const event_data& evt, const int& i,
                          const pxi_type& p_xi, const int& m_nd,
                          const int& m_dim, int* bin_idx)
{
  const int bs {evt.batch_size};
  for (int j=0;j<m_dim;++j) {

    double xx = evt.r(i,j)*(double)m_nd;
    int ia = (int)xx;
    if (ia>=m_nd) ia=m_nd-1;
    if (bin_idx) bin_idx[j*bs + i] = ia;
    if (ia==0) {
      evt.set_r(i,j,xx*p_xi(j,0));
    }
    else {
      double r_new = p_xi(j,ia-1);
      r_new += (xx-ia)*(p_xi(j,ia)-p_xi(j,ia-1));
      evt.set_r(i,j,r_new);
    }
  }
}
DEFINE_CUDA_KERNEL_NARGS_4(map_random_numbers, const pxi_type&, p_xi, const int&, m_nd, const int&, m_dim, int*, bin_idx)

template <typename event_data, typename pxi_type>
inline void
fill_weights_kernel(const event_data& evt, const int& i, const pxi_type& p_xi,
                    const int& m_nd, const int& m_dim, const double& m_nc,
                    const int* bin_idx)
{
  const int bs {evt.batch_size};
  evt.ps_w(i) *= m_nc;
  for (int j=0;j<m_dim;++j) {
    int k;
    bool flat_fallback = false;
    if (bin_idx) {
      // Cached bin index from map_random_numbers. Identical to the binary
      // search result except when the sampled bin has zero width
      // (p_xi[k] == p_xi[k-1]) or k == 0 with p_xi[0] == 0; fall back to the
      // exact binary search there to stay bitwise identical to stock.
      k = bin_idx[j*bs + i];
      const double ri = evt.r(i,j);
      if (k == 0) {
        flat_fallback = (p_xi(j,0) == 0.0) || (ri == p_xi(j,0)) || (ri == 0.0);
      } else {
        flat_fallback = (p_xi(j,k) == p_xi(j,k-1)) || (ri == p_xi(j,k)) ||
                        (ri == p_xi(j,k-1));
      }
    }
    if (!bin_idx || flat_fallback) {
      size_t l(0), r(m_nd-1), c((l+r)/2);
      double a(p_xi(j,c));
      while (r-l>1) {
        if (evt.r(i,j)<a) r=c;
        else l=c;
        c=(l+r)/2;
        a=p_xi(j,c);
      }
      if (evt.r(i,j)<p_xi(j,l)) r=l;
      k=r;
    }
    if (k==0) {
      evt.ps_w(i) *= p_xi(j, k);
    } else {
      evt.ps_w(i) *= p_xi(j, k) - p_xi(j, k - 1);
    }
  }
}
DEFINE_CUDA_KERNEL_NARGS_5(fill_weights_kernel, const pxi_type&, p_xi,
                           const int&, m_nd, const int&, m_dim, const double&,
                           m_nc, const int*, bin_idx)

template <typename event_data, typename pxi_type, typename pd_type,
          typename phit_type>
inline void
add_training_data_kernel(const event_data& evt, const int& i,
                         const pxi_type& p_xi, const pd_type& p_d,
                         const phit_type& p_hit, const int& m_nd,
                         const int& m_dim, const int* bin_idx)
{
  const int bs {evt.batch_size};
  double w {evt.w(i) * evt.ps_bias(i)};
  double v2=w*w;
  for (int j=0;j<m_dim;j++) {
    int k;
    bool flat_fallback = false;
    if (bin_idx) {
      k = bin_idx[j*bs + i];
      const double ri = evt.r(i,j);
      if (k == 0) {
        flat_fallback = (p_xi(j,0) == 0.0) || (ri == p_xi(j,0)) || (ri == 0.0);
      } else {
        flat_fallback = (p_xi(j,k) == p_xi(j,k-1)) || (ri == p_xi(j,k)) ||
                        (ri == p_xi(j,k-1));
      }
    }
    if (!bin_idx || flat_fallback) {
      size_t l(0), r(m_nd-1), c((l+r)/2);
      double a(p_xi(j,c));
      while (r-l>1) {
        if (evt.r(i,j)<a) r=c;
        else l=c;
        c=(l+r)/2;
        a=p_xi(j,c);
      }
      if (evt.r(i,j)<p_xi(j,l)) r=l;
      k=r;
    }
    pepper_atomic_add(&p_d(j,k), v2);
    pepper_atomic_add(&p_hit(j,k), 1);
  }
}
DEFINE_CUDA_KERNEL_NARGS_6(add_training_data_kernel, const pxi_type&, p_xi, const pd_type&, p_d,
                           const phit_type&, p_hit, const int&, m_nd, const int&, m_dim, const int*, bin_idx);

#endif
