#include "rng.h"
#include "config.h"
#include "event_data.h"
#include "print.h"

double rd() { return std::rand() * 1.0 / RAND_MAX; }

int ri(double r, int min, int max)
{
  const double diff {static_cast<double>(max - min)};
  return (int)((diff + 1.0) * r) + min;
}

#if !CUDA_FOUND

void init_random_seed() { std::srand(0); }

#endif
