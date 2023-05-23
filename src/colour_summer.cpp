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

void Colour_summer::reset_me2(Event_handle& evt) const
{
  Kokkos::deep_copy(evt.device.me2,0.0);
}

void Colour_summer::update_me2(Event_handle& evt,
                               const Helicity_settings& hel_settings,
                               double prefactor) const
{
  const auto& cf_data = cf.data();
  const bool cached_summing = hel_settings.cached_summing();
  const auto& _n_perm = n_perm;
  RUN_TEST2_KERNEL(update_me2_kernel, evt, _n_perm, cf_data, cached_summing, prefactor);
  
}
