// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-FileCopyrightText: © 2022 Enrico Bothmann <enrico.bothmann@cern.ch>
// SPDX-FileCopyrightText: © 2023 Taylor Childers
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "pepper/config.h"

#include "colour_summer.h"
#include "colour_summer_kernel.h"
#include "helicity_configurations.h"
#include "sycl_engine/sycl_colour_summer.h"
#include "sycl_engine/sycl_context.h"
#include "event_handle.h"

Colour_summer::Colour_summer(const Flavour_process& flav_proc, int _n_perm,
                             const Settings& s)
    : n_perm {_n_perm},
      cf {flav_proc, n_perm, s}
{
}

void Colour_summer::reset_me2(const Event_handle& evt) const
{
#if PEPPER_HAS_NATIVE_SYCL
  pepper::sycl_engine::zero_me2(evt.device.me2.data(),
                                static_cast<int>(evt.device.me2.extent(0)));
  pepper::sycl_engine::fence();
#else
  Kokkos::deep_copy(evt.device.me2,0.0);
#endif
}

void Colour_summer::update_me2(const Event_handle& evt,
                               const Helicity_settings& hel_settings,
                               double prefactor) const
{
  const auto& cf_data = cf.data();
  const bool cached_summing = hel_settings.cached_summing();
  const auto& _n_perm = n_perm;
  (void)_n_perm;
#if PEPPER_HAS_NATIVE_SYCL
  // Native SYCL path: identical math to update_me2_kernel, launched on the
  // shared in-order sycl_engine queue. A host-side fence is kept so that
  // subsequent Kokkos kernels (on the default Kokkos queue) observe the
  // writes; the colour factors are read directly from the Kokkos view's USM
  // pointer, so no host<->device copies are introduced.
  pepper::sycl_engine::update_me2(
      evt.device.w.data(),
      evt.device.me_real.data(), evt.device.me_real.stride(0),
      evt.device.me_real.stride(1),
      evt.device.me_imag.data(), evt.device.me_imag.stride(0),
      evt.device.me_imag.stride(1),
      evt.device.me2.data(),
      cf_data.data(), n_perm, cached_summing, prefactor,
      static_cast<int>(evt.device.w.extent(0)));
  pepper::sycl_engine::fence();
#else
  RUN_KERNEL(update_me2_kernel, evt, _n_perm, cf_data, cached_summing,
             prefactor);
  Kokkos::fence(__func__);
#endif
}

void Colour_summer::select_leading_colour_configuration(
    const Event_handle& evt, const Helicity_settings& hel_settings) const
{
  const auto& cf_leading_factors_mask = cf.leading_factors_mask_data();
  const bool cached_summing = hel_settings.cached_summing();
  const auto& _n_perm = n_perm;
#if PEPPER_HAS_NATIVE_SYCL
  pepper::sycl_engine::select_leading_colour_configuration(
      evt.device.w.data(),
      evt.device.me_real.data(), evt.device.me_real.stride(0), evt.device.me_real.stride(1),
      evt.device.me_imag.data(), evt.device.me_imag.stride(0), evt.device.me_imag.stride(1),
      evt.device._r.data(), static_cast<std::size_t>(evt.device.batch_size),
      evt.device.n_phase_space_random_numbers,
      evt.device.active_lc_conf_idx.data(),
      cf_leading_factors_mask.data(),
      n_perm, cached_summing,
      static_cast<int>(evt.device.w.extent(0)));
  pepper::sycl_engine::fence();
#else
  RUN_KERNEL(select_leading_colour_configuration_kernel, evt, _n_perm,
             cf_leading_factors_mask, cached_summing);
#endif
}
