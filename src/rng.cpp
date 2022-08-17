#include "rng.h"
#include "event_data.h"
#include "print.h"

Rng rng = Rng();

int ri(double r, int min, int max)
{
  const double diff {static_cast<double>(max - min)};
  return (int)((diff + 1.0) * r) + min;
}

#if !CUDA_FOUND || FORCE_HOST_RNG

Rng::Rng() {}

Rng::~Rng() {}

void Rng::reset() { gen.seed(); }

void Rng::fill_d(std::vector<double>& v)
{
  const size_t n = v.size();
  for (size_t i {0}; i < n; ++i) {
    v[i] = d();
  }
}

double Rng::d() { return dis(gen); }

#endif
