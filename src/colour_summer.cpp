#include "colour_summer.h"
#include "colour_summer_kernel.h"
#include "config.h"
#include "helicity_configurations.h"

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
                               const Helicity_settings& hel_settings) const
{
  const bool cached_summing = hel_settings.cached_summing();
  int coulor_counter {0};
  for (int i1 {0}; i1 < n_perm; ++i1) {
    for (int i2 {i1}; i2 < n_perm; ++i2) {
      const double c {cf[coulor_counter]};
      RUN_KERNEL(update_me2_kernel, evt, i1, i2, c, cached_summing);
      coulor_counter++;
    }
  }
}
