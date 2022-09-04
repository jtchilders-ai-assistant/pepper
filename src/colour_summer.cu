#include "colour_summer.h"
#include "device_event_data.cuh"
#include <thrust/fill.h>

void Colour_summer::reset_me2(Event_data& evt) const
{
  thrust::fill(evt.d->me2.begin(), evt.d->me2.end(), 0.0);

  // TODO: Later, there will be no need to copy back into host memory,
  // but for now, we need this for our iterative porting.
  evt.pull_me2_from_device();
}
