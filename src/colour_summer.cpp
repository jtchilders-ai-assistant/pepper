// This file is part of the portable parton-level event generator Pepper.
// Copyright (C) 2023 The Pepper Collaboration
// Pepper is licenced under version 3 of the GPL, see COPYING for details.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.

#include "colour_summer.h"
#include "colour_summer_kernel.h"
#include "config.h"
#include "helicity_configurations.h"

Colour_summer::Colour_summer(const Flavour_process& flav_proc, int _n_perm,
                             const Settings& s)
    : n_perm {_n_perm},
      cf {flav_proc, n_perm, s}
{
}

void Colour_summer::reset_me2(Event_data& evt) const
{
#if CUDA_FOUND
  thrust::fill(evt.d->me2.begin(), evt.d->me2.end(), 0.0);
#else
  const int batch_size = evt.batch_size();
  for (int evt_idx {0}; evt_idx < batch_size; ++evt_idx) {
    evt.me2(evt_idx) = 0.0;
  }
#endif
}

void Colour_summer::update_me2(Event_data& evt,
                               const Helicity_settings& hel_settings,
                               double prefactor) const
{
  const bool cached_summing = hel_settings.cached_summing();
  RUN_KERNEL(update_me2_kernel, evt, n_perm, cf.data(), cached_summing,
             prefactor);
}

void Colour_summer::select_leading_colour_configuration(
    Event_data& evt, const Helicity_settings& hel_settings) const
{
  const bool cached_summing = hel_settings.cached_summing();
  RUN_KERNEL(select_leading_colour_configuration_kernel, evt, n_perm,
             cf.leading_factors_mask_data(), cached_summing);
}
