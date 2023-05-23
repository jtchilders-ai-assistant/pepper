#ifndef PEPPER_RNG_H
#define PEPPER_RNG_H

#include "config.h"
#include "Kokkos_Core.hpp"
#include "cuda_utilities.h"
#include "print.h"
#include "timing.h"
#include <random>
#include <vector>

#if PEPPER_CUDA_FOUND && !FORCE_HOST_RNG
#include "cuda_utilities.h"
#include "Kokkos_Core.hpp"
#include <cuda.h>
#include <curand.h>
#include "compiler_warning_macros.h"
PEPPER_SUPPRESS_COMMON_WARNINGS_PUSH
#include <thrust/device_ptr.h>
PEPPER_SUPPRESS_COMMON_WARNINGS_POP
#endif

class Event_handle;

// Transform a given random number to an integer between min and max,
// inclusively.
KOKKOS_FUNCTION int ri(double r, int min, int max);

struct Rng {
public:
  Rng(int _seed_offset);
  ~Rng();

  // fill random number storage on the host or device
  void fill(Event_handle&);

  // generate random number in [0.0, 1.0) on the host
  double d();

  void reset();

private:

  // helper function for fill()
  template <typename T> void fill_d(T& v)
  {
    Timer timer;
#if PEPPER_CUDA_FOUND && !FORCE_HOST_RNG
    const size_t n = v.size();
    double* devData = thrust::raw_pointer_cast(&v[0]);
    CURAND_CALL(curandGenerateUniformDouble(curand_gen, devData, n));
    CUDA_CALL(cudaDeviceSynchronize());
#else
    const size_t n = v.extent(0);
    for (size_t i {0}; i < n; ++i) {
      v[i] = d();
    }
#endif
    fill_d_duration += timer.elapsed();
  }

  std::mt19937_64 gen;
  std::uniform_real_distribution<double> dis {0.0, 1.0};

#if PEPPER_CUDA_FOUND && !FORCE_HOST_RNG
  curandGenerator_t curand_gen;
#endif

  int seed_offset {0};
  mutable double fill_d_duration {0.0};
};

#endif
