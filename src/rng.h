// This file is part of the portable parton-level event generator Pepper.
// Copyright (C) 2023 The Pepper Collaboration
// Pepper is licenced under version 3 of the GPL, see COPYING for details.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.

#ifndef PEPPER_RNG_H
#define PEPPER_RNG_H

#include "config.h"
#include "cuda_utilities.h"
#include "print.h"
#include "timing.h"
#include <random>
#include <vector>

#if CUDA_FOUND && !FORCE_HOST_RNG
#include "cuda_utilities.h"
#include <cuda.h>
#include <curand.h>
#include "compiler_warning_macros.h"
PEPPER_SUPPRESS_COMMON_WARNINGS_PUSH
#include <thrust/device_ptr.h>
PEPPER_SUPPRESS_COMMON_WARNINGS_POP
#endif

class Event_data;

// Transform a given random number to an integer between min and max,
// inclusively.
CUDA_CALLABLE int ri(double r, int min, int max);

struct Rng {
public:
  Rng(int _seed_offset);
  ~Rng();

  // fill random number storage on the host or device
  void fill(Event_data&);

  // generate random number in [0.0, 1.0) on the host
  double d();

  void reset();

  void reset_timing() const { fill_d_duration = 0.0; }

private:

  // helper function for fill()
  template <typename T> void fill_d(T& v)
  {
    Timer timer;
    const size_t n = v.size();
#if CUDA_FOUND && !FORCE_HOST_RNG
    double* devData = thrust::raw_pointer_cast(&v[0]);
    CURAND_CALL(curandGenerateUniformDouble(curand_gen, devData, n));
    CUDA_CALL(cudaDeviceSynchronize());
#elif CUDA_FOUND && FORCE_HOST_RNG
    // first fill a host vector to avoid an element-wise copying of random
    // numbers to the device
    std::vector<double> v_h(n);
    for (size_t i {0}; i < n; ++i) {
      v_h[i] = d();
    }
    v = v_h;
#else
    for (size_t i {0}; i < n; ++i) {
      v[i] = d();
    }
#endif
    fill_d_duration += timer.elapsed();
  }

  std::mt19937_64 gen;
  std::uniform_real_distribution<double> dis {0.0, 1.0};

#if CUDA_FOUND && !FORCE_HOST_RNG
  curandGenerator_t curand_gen;
#endif

  int seed_offset {0};
  mutable double fill_d_duration {0.0};
};

#endif
