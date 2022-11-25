#ifndef BG2_RNG_H
#define BG2_RNG_H

#include "config.h"
#include "cuda_utilities.h"
#include "print.h"
#include <chrono>
#include <vector>

#if CUDA_FOUND && !FORCE_HOST_RNG
#include "cuda_utilities.h"
#include <cuda.h>
#include <curand.h>
#include "compiler_warning_macros.h"
BG2_SUPPRESS_COMMON_WARNINGS_PUSH
#include <thrust/device_ptr.h>
BG2_SUPPRESS_COMMON_WARNINGS_POP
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
    const auto t0 = std::chrono::high_resolution_clock::now();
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
    const auto t1 = std::chrono::high_resolution_clock::now();
    fill_d_duration +=
        std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0);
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
  mutable std::chrono::microseconds fill_d_duration {0};
};

extern Rng rng;

// Transform a random number to an integer between min and max, inclusively.
CUDA_CALLABLE int ri(double r, int min, int max);

#endif
