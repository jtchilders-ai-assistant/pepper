// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-FileCopyrightText: © 2022 Enrico Bothmann <enrico.bothmann@cern.ch>
// SPDX-FileCopyrightText: © 2023 Taylor Childers
// SPDX-FileCopyrightText: © 2026 Cedric Verstege <cedric.verstege@cern.ch>
// SPDX-FileCopyrightText: © 2026 Max Knobbe
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "pepper/config.h"

#include "colour_summer.h"
#include "colour_summer_kernel.h"
#include "helicity_configurations.h"

#ifdef PEPPER_SIMD_ENABLED
#include "simd_event_data.h"
#endif

Colour_summer::Colour_summer(const Flavour_process& flav_proc, int _n_perm,
                             const Settings& s,
                             const std::string& process_temp,
                             const std::string& process_logs)
    : n_perm {_n_perm},
      cf {flav_proc, n_perm, s, process_temp, process_logs}
{
}

void Colour_summer::reset_me2(const Event_handle& evt) const
{
  Kokkos::deep_copy(evt.device.me2,0.0);
  Kokkos::deep_copy(evt.device.lc_w, 0.0);
}

void Colour_summer::update_me2(const Event_handle& evt,
                               const Helicity_settings& hel_settings,
                               double prefactor) const
{
  const auto& cf_data = cf.data();
  const bool cached_summing = hel_settings.cached_summing();
  const auto& _n_perm = n_perm;
  RUN_KERNEL_SIMD(update_me2_kernel, evt, _n_perm, cf_data, cached_summing,
                  prefactor);
  Kokkos::fence(__func__);
}

void Colour_summer::update_leading_colour_weights(
    const Event_handle& evt, const Helicity_settings& hel_settings) const
{
  const auto& cf_leading_factors_mask = cf.leading_factors_mask_data();
  const bool cached_summing = hel_settings.cached_summing();
  const auto& _n_perm = n_perm;
  RUN_KERNEL(update_leading_colour_weights_kernel, evt, _n_perm,
             cf_leading_factors_mask, cached_summing);
  Kokkos::fence(__func__);
}

void Colour_summer::select_leading_colour_configuration(
    const Event_handle& evt) const
{
  const auto& cf_leading_factors_mask = cf.leading_factors_mask_data();
  const auto& _n_perm = n_perm;
  RUN_KERNEL(select_leading_colour_configuration_kernel, evt, _n_perm,
             cf_leading_factors_mask);
  Kokkos::fence(__func__);
}
