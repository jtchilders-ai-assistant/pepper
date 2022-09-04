#include "colour_summer.h"
#include "config.h"

#if !CUDA_FOUND

void Colour_summer::reset_me2(Event_data& evt) const
{
  const int batch_size = evt.batch_size();
  for (int evt_idx {0}; evt_idx < batch_size; ++evt_idx) {
    evt.me2(evt_idx) = 0.0;
  }
}

#endif
