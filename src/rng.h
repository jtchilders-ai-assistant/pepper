#ifndef PEPPER_RNG_H
#define PEPPER_RNG_H

#include "config.h"
#include "cuda_utilities.h"
#include "print.h"
#include "timing.h"
#include <vector>

#if CUDA_FOUND && !FORCE_HOST_RNG
#include "cuda_utilities.h"
#include <cuda.h>
#include <curand.h>
#include "compiler_warning_macros.h"
PEPPER_SUPPRESS_COMMON_WARNINGS_PUSH
#include <thrust/device_ptr.h>
PEPPER_SUPPRESS_COMMON_WARNINGS_POP
#else
#include <random>
#endif

class Event_data;

struct Rng {
public:
  Rng();
  ~Rng();
  void reset();
  void fill(Event_data&);
  template <typename T>
  void fill_d(T& v)
  {
    Timer timer;
#if CUDA_FOUND && !FORCE_HOST_RNG
    const size_t n = v.size();
    double* devData = thrust::raw_pointer_cast(&v[0]);
    CURAND_CALL(curandGenerateUniformDouble(gen, devData, n));
    CUDA_CALL(cudaDeviceSynchronize());
#else
    const size_t n = v.size();
    for (size_t i {0}; i < n; ++i) {
      v[i] = d();
    }
#endif
    fill_d_duration += timer.elapsed();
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
  mutable double fill_d_duration {0.0};
};

// Transform a random number to an integer between min and max, inclusively.
CUDA_CALLABLE int ri(double r, int min, int max);

#endif
