#include "rng.h"
#include "event_data.h"

CUDA_CALLABLE int ri(double r, int min, int max)
{
  const double diff {static_cast<double>(max - min)};
  return (int)((diff + 1.0) * r) + min;
}

#if !CUDA_FOUND

void Rng::fill(Event_data& evt)
{
  fill_d(evt.h.r);
}

#endif

#if !CUDA_FOUND || FORCE_HOST_RNG

Rng::Rng() {}

Rng::~Rng()
{
  Timing::register_duration("Random number generation", fill_d_duration);
}

void Rng::reset() { gen.seed(); }

double Rng::d() { return dis(gen); }

#endif
