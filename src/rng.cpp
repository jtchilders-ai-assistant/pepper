#include "rng.h"
#include "event_data.h"
#include "print.h"

Rng rng = Rng();

CUDA_CALLABLE int ri(double r, int min, int max)
{
  const double diff {static_cast<double>(max - min)};
  return (int)((diff + 1.0) * r) + min;
}

#if !CUDA_FOUND || FORCE_HOST_RNG

Rng::Rng() {}

Rng::~Rng()
{
  VERBOSE("Rng loop duration: ", fill_d_duration.count() * 1e-6, " s");
}

void Rng::reset() { gen.seed(); }

double Rng::d() { return dis(gen); }

#endif
