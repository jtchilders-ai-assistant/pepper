#ifndef RNG_H
#define RNG_H

#include "config.h"
#include <vector>

#if CUDA_FOUND && !FORCE_HOST_RNG
#include "cuda_utilities.h"
#include <cuda.h>
#include <curand.h>
#include <thrust/device_ptr.h>
#else
#include <random>
#endif

class Event_data;

struct Rng {
public:
  Rng();
  ~Rng();
  void reset();
  template <typename T>
  void fill_d(T& v)
  {
#if CUDA_FOUND && !FORCE_HOST_RNG
    const size_t n = v.size();
    double* devData = thrust::raw_pointer_cast(&v[0]);
    CURAND_CALL(curandGenerateUniformDouble(gen, devData, n));
#else
    const size_t n = v.size();
    for (size_t i {0}; i < n; ++i) {
      v[i] = d();
    }
#endif
  }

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
