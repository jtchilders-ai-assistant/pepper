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
    evt.host.me2(evt_idx) = 0.0;
  }
#endif
}

void Colour_summer::update_me2(Event_data& evt,
                               const Helicity_settings& hel_settings,
                               double prefactor) const
{
  const auto& cf_data = cf.data();
  const bool cached_summing = hel_settings.cached_summing();
  const auto& _n_perm = n_perm;
  RUN_TEST2_KERNEL(update_me2_kernel, evt, _n_perm, cf_data, cached_summing, prefactor);
  
}
