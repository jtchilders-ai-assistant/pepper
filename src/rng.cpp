#include "rng.h"
#include "event_data.h"
#include "print.h"

Rng rng = Rng();

int ri(double r, int min, int max)
{
  const double diff {static_cast<double>(max - min)};
  return (int)((diff + 1.0) * r) + min;
}

#if !CUDA_FOUND

Rng::Rng() {}

Rng::~Rng() {}

void Rng::reset() { std::srand(0); }

double Rng::d() const { return std::rand() * 1.0 / RAND_MAX; }

#endif
