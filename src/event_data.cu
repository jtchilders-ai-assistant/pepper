#include "config.h"

#if CUDA_FOUND

#include "event_data.h"
#include "rng.h"

void Event_data::fill_r()
{
  rng.fill_d(_r);
}

#endif
