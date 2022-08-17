#ifndef RNG_H
#define RNG_H

#include "config.h"

#if CUDA_FOUND
#include <curand.h>
#include <vector>
#else
#include <random>
#endif

class Event_data;

struct Rng {
public:
  Rng();
  ~Rng();
  void reset();

#if CUDA_FOUND
  void fill_d(std::vector<double>&);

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
