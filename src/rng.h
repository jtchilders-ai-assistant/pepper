#ifndef RNG_H
#define RNG_H

#include "config.h"
#include <vector>

#if CUDA_FOUND && !FORCE_HOST_RNG
#include <curand.h>
#else
#include <random>
#endif

class Event_data;

struct Rng {
public:
  Rng();
  ~Rng();
  void reset();
  void fill_d(std::vector<double>&);

#if CUDA_FOUND && !FORCE_HOST_RNG

private:
  curandGenerator_t gen;
#else
  double d();

private:
  std::mt19937_64 gen;
  std::uniform_real_distribution<double> dis {0.0, 1.0};
#endif
};

extern Rng rng;

// Transform a random number to an integer between min and max, inclusively.
int ri(double r, int min, int max);

#endif
