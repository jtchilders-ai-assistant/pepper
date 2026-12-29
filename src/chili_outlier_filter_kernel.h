/*
 * This file is part of the portable parton-level event generator Pepper.
 * Please respect the MCnet academic usage guidelines, see GUIDELINES.
 *
 * SPDX-FileCopyrightText: © 2025 Enrico Bothmann <enrico.bothmann@cern.ch>
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#ifndef PEPPER_CHILI_OUTLIER_FILTER_KERNEL_H
#define PEPPER_CHILI_OUTLIER_FILTER_KERNEL_H

#include "chili_outlier_filter.h"

#include "event_handle.h"
#include "kernel_macros.h"

#include <cmath>
#include <sycl/sycl.hpp>

template <typename T>
inline void pepper_chili_atomic_inc(T* addr)
{
  sycl::atomic_ref<T, sycl::memory_order_relaxed,
                   sycl::memory_scope_device> ref(*addr);
  ref.fetch_add(1);
}

template <typename evt_type, typename replacer_data_type>
inline void
chili_outlier_filter_kernel(const evt_type& evt, const int& i,
                            const double& e_cms,
                            const bool& diagnostics_enabled,
                            const replacer_data_type& in_data)
{
  auto& data = in_data();
  const int n_ptcl {evt.n_ptcl};

  // check if momenta are valid
  for (int p {0}; p < n_ptcl; p++) {
    if (std::isnan(evt.e(i, p))) {
      evt.w(i) = 0.0;
      evt.ps_w(i) = 0.0;
      if (diagnostics_enabled) {
        if (p < 2) {
          // In Chili, we first build the final-state phase space, particle by
          // particle, and we might end up using too much energy. In that case,
          // the energy becomes NaN (why?) In my opinion, this should be caught
          // within the Chili phase space, instead of relying on an additional
          // filter like this.
          pepper_chili_atomic_inc(&data.n_initial_state_nan_energy);
        }
        else {
          // see https://gitlab.com/spice-mc/Chili/-/issues/5
          pepper_chili_atomic_inc(&data.n_final_state_nan_energy);
        }
      }
      return;
    }
  }
  // check if invariant masses of incoming partons is "small" enough
  double m2 = (evt.e(i, 0) * evt.e(i, 1)) - (evt.px(i, 0) * evt.px(i, 1)) -
              (evt.py(i, 0) * evt.py(i, 1)) - (evt.pz(i, 0) * evt.pz(i, 1));
  if ((m2 > e_cms * e_cms) ||
      (-evt.e(i, 0) > e_cms / 2. || -evt.e(i, 1) > e_cms / 2.)) {
    evt.w(i) = 0.0;
    evt.ps_w(i) = 0.0;
    if (diagnostics_enabled) {
      pepper_chili_atomic_inc(&data.n_initial_state_invariant_mass_violation);
    }
    return;
  }
}
DEFINE_CUDA_KERNEL_NARGS_3(nan_replacement_kernel, double, e_cms,
                           detail::Nan_replacer_data&, data,
                           bool, diagnostics_enabled)

#endif
